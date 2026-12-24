import {
  TACTILE_VERSION, createExperiment, createTactileSession, importExperiment, serializeExperiment,
  type Experiment, type TactileCommand, type TactileNoOpReason, type TactileTrajectory,
} from '../lab';
import {executeTactileCommand as execute, type TactileCheckpoint} from '../lab/tactile';
import {compactExperiment, type ExperimentRecord} from '../lab/experiment';
import {LEGACY_MECHANICS_VERSION, openingResistance, recordedMechanics, type Mechanics, type MechanicsVersion} from '../lab/mechanics';
import {boredomPolicy, createCuriosity, curiosityConfig, type Prediction} from './curiosity';
import {actionCuePolicy, boredomCuePolicy, confirmStopPolicy, decode, groundedRetryCorrection, groundedRetryPolicy, motorMessages, rejectedTurn,
  rememberTurn, toolExchange, type HistoryTurn, type StopStatus, type ToolExchange} from './interaction';
import {createMemory, memoryPolicy} from './memory';
import {integer, noOpPolicy, ProviderError} from './controllers';
import {explorationMode, observe, parseChoice, type Action, type Choice, type Controller, type Interaction, type Point, type View} from './protocol';

export {clydieController, lmstudioController, ollamaController, randomController} from './controllers';
export {importExperiment, observe, serializeExperiment};
export const defaults = {
  maxCommands: 100, maxDecisions: 100, durationMs: 600000, timeoutMs: 30000, step: .125,
  pixelsPerUnit: 400, trajectoryLimit: 2048, recentLimit: 6, notebookLimit: 6, sensoryLimit: 6,
};
type Settings = typeof defaults;
const MAX_EPISODE_COMMANDS = 32768;

function settings(options: Partial<Settings>): Settings {
  const c = {...defaults, ...options};
  integer('maxCommands', c.maxCommands, 1, MAX_EPISODE_COMMANDS);
  integer('maxDecisions', c.maxDecisions, 1, 2048);
  integer('durationMs', c.durationMs, 1, 86400000);
  integer('timeoutMs', c.timeoutMs, 1, 600000);
  integer('trajectoryLimit', c.trajectoryLimit, 0, MAX_EPISODE_COMMANDS);
  integer('sensoryLimit', c.sensoryLimit, 1, 16);
  integer('recentLimit', c.recentLimit, 1, 16);
  integer('notebookLimit', c.notebookLimit, 0, 16);
  integer('pixelsPerUnit', c.pixelsPerUnit, 32, 4096);
  if (!Number.isFinite(c.step) || c.step < .01 || c.step > 1) throw new RangeError('Motor step must be in [.01, 1].');
  return c;
}

export function* path(choice: Choice, start: Point, config: Pick<Settings, 'step' | 'pixelsPerUnit'>): Generator<TactileCommand> {
  switch (choice.action) {
    case 'stop': return;
    case 'beginTrace': yield {kind: 'trace', at: choice.at}; return;
    case 'beginDrag': yield {kind: 'drag', at: choice.at}; return;
    case 'move': {
      // Allow for interpolation roundoff at the native 4096-pixel movement boundary.
      const step = Math.min(config.step, (4096 - 1e-9) / config.pixelsPerUnit);
      const dx = choice.at.x - start.x, dy = choice.at.y - start.y;
      const count = Math.max(1, Math.ceil(Math.hypot(dx, dy) / step));
      for (let i = 1; i <= count; i++) {
        yield {kind: 'move', at: i === count ? choice.at : {x: start.x + dx * i / count, y: start.y + dy * i / count}};
      }
      return;
    }
    default: yield {kind: choice.action};
  }
}
function asAction(c: TactileCommand): Action {
  if ('at' in c) return {action: c.kind === 'drag' ? 'beginDrag' : c.kind === 'trace' ? 'beginTrace' : 'move', at: c.at};
  return {action: c.kind};
}

function formatError(err: unknown) {
  return err instanceof SyntaxError ? 'Expected one JSON object.' : (err as Error).message;
}

type TactileSession = ReturnType<typeof createTactileSession>;

function noOpReason(session: TactileSession, choice: Choice) {
  switch (choice.action) {
    case 'move': return session.noOpReason({kind: 'move', at: choice.at});
    case 'beginTrace': return session.noOpReason({kind: 'trace', at: choice.at});
    case 'release': return session.noOpReason({kind: 'release'});
  }
}

function checkReply(raw: string, mode: Interaction, decisionIndex: number, motor: Point, preflight?: TactileSession):
  ReturnType<typeof decode> | {error: string; noOpReason?: TactileNoOpReason} {
  let decoded: ReturnType<typeof decode>;
  try { decoded = decode(raw, mode, decisionIndex); }
  catch (err) { return {error: formatError(err)}; }
  const reason = preflight && noOpReason(preflight, decoded.choice);
  if (!reason) return decoded;
  const position = `(${motor.x}, ${motor.y})`;
  const error = reason === 'stationary-move'
    ? `Your hand is already at ${position}. Move takes an absolute destination. Choose another destination or a different motor action.`
    : reason === 'stationary-trace'
      ? `Your hand is already tracing at ${position}. Move to sample a path, or choose a different motor action.`
      : 'Your hand is idle and has nothing to release. Choose a different motor action.';
  return {error, noOpReason: reason};
}

type Entry = TactileTrajectory['entries'][number];
type Decision = {
  formatCorrection?: string; prediction?: Prediction; tool?: ToolExchange; latencyMs?: number;
  inquiry?: View['inquiryNotebook'][number];
  view: View; raw?: string; generatedTokens?: number; choice?: Choice; error?: string; noOpReason?: TactileNoOpReason;
  responseMetadata?: Record<string, unknown>;
  providerResponse?: {body: string; truncated: boolean};
  motorStart: number; motorCount: number; source?: 'human';
};
type Ending = 'motor-limit' | 'decision-limit' | 'duration' | 'model-timeout' | 'provider-error' | 'host-stop' | 'agent-stop';
const nativeMemoryPolicy = {...memoryPolicy, rejectedProse: 'truncate-before-observations'} as const;
const groundedMemoryPolicy = {...memoryPolicy, rejectedProse: 'log-only'} as const;

export interface Episode {
  version: 2 | 3 | 4 | 5 | 6 | 7; curiosity?: typeof curiosityConfig; memoryPolicy: typeof memoryPolicy | typeof nativeMemoryPolicy | typeof groundedMemoryPolicy; started: string; elapsedMs: number; controller: Controller['metadata']; settings: Settings;
  initial: Experiment; decisions: Decision[]; trajectory: TactileTrajectory; overflow: Entry[];
  ending: Ending; inquiryNotebook: View['inquiryNotebook']; sensoryMemory: View['sensoryMemory']; experiment: Experiment;
  material?: {origin?: PaperHand; end: PaperHand};
  openingRelaxations?: number[];
}

export type MotorReading = {sense: ReturnType<typeof observe>; handMode: View['handMode']};
type Actor = 'human' | 'autonomous';
export type PaperHand = {checkpoint: TactileCheckpoint; last?: MotorReading; openingActor?: Actor};

export function paperHandMode({mode}: Pick<TactileCheckpoint, 'mode'>): View['handMode'] {
  return mode === 'drag' ? 'dragging' : mode === 'trace' ? 'tracing' : 'idle';
}

function handOrigin(origin?: PaperHand) {
  return origin && {motor: origin.checkpoint.motor, handMode: paperHandMode(origin.checkpoint)};
}

function paperHand(session: TactileSession, entry: Entry | undefined, origin?: PaperHand, actor?: Actor): PaperHand {
  const checkpoint = session.checkpoint();
  const last = entry ? {sense: observe(entry.feedback, entry.command), handMode: paperHandMode(checkpoint)} : origin?.last;
  return {checkpoint, ...(last && {last}), ...(checkpoint.tension !== undefined && actor && {openingActor: actor})};
}

export type DecisionReadings = {
  decisionIndex: number; action: Action; readings: MotorReading[]; complete: boolean;
  motorEvidence?: Entry[];
};
export type SharedBoundary = {
  paper: ReturnType<TactileSession['appearance']>;
  creases: {a: Point; b: Point}[];
  motor: Point; handMode: View['handMode']; remaining: number; commandBudget: number;
  physical: number; autonomous: number;
  underTension?: boolean;
  scene?: SharedScene;
};
export type SharedScene = {initial: ExperimentRecord; origin?: PaperHand; step: number; pixelsPerUnit: number;
  sensoryVersion: TactileTrajectory['version']; entries: readonly Entry[]; end: number;
  mechanics?: Mechanics; mechanicsVersion?: MechanicsVersion; openingRelaxations?: readonly number[];
  material: ReturnType<TactileSession['experiment']>['final']};
export type SharedPlay = {
  extraChoicesSpent?: () => number;
  before(boundary: SharedBoundary, signal: AbortSignal, relaxOpening?: () => SharedBoundary): Promise<Action | undefined>;
  forecast(action: Action, signal: AbortSignal): Promise<void>;
  present?: (boundary: SharedBoundary) => void;
};
export type AppearanceObserver = (appearance: ReturnType<TactileSession['appearance']>, result?: DecisionReadings) => void;

function interactionMode(controller: Controller['metadata']): Interaction {
  const mode = controller.interaction ?? 'structured';
  if (mode === 'structured' || (controller.type === 'lmstudio' && (mode === 'native-tools' || mode === 'hermes-tools' || mode === 'motor-json'))) return mode;
  throw new Error('Unsupported recorded interaction mode.');
}

function nextStopStatus(choice: Choice, previous: StopStatus | undefined, confirmStop: boolean): StopStatus | undefined {
  if (!confirmStop || choice.action !== 'stop') return;
  return previous === 'pending' ? 'confirmed' : 'pending';
}

export async function runEpisode(controller: Controller, options: Partial<Settings> = {},
  initial = createExperiment(), signal?: AbortSignal,
  onReadings?: (result: DecisionReadings) => void, onAppearance?: AppearanceObserver, shared?: SharedPlay,
  material?: {origin?: PaperHand}): Promise<Episode> {
  const config = settings(options);
  const mode = interactionMode(controller.metadata);
  const exploration = explorationMode(controller.metadata.explorationMode, mode);
  const hostOnlyRetries = controller.metadata.retryPolicy === groundedRetryPolicy;
  const confirmStop = controller.metadata.stopPolicy === confirmStopPolicy;
  const episodeMemoryPolicy = hostOnlyRetries ? groundedMemoryPolicy : mode === 'native-tools' ? nativeMemoryPolicy : memoryPolicy;
  const predictor = exploration === 'bayesian' ? createCuriosity(controller.metadata.boredomPolicy === boredomPolicy) : undefined;
  const turns: HistoryTurn[] = [];
  // At large explicit recording limits the host already owns the complete motor log.
  // Keep the ordinary tactile session's independent diagnostic buffer bounded.
  const hostTrajectory = config.trajectoryLimit > defaults.trajectoryLimit;
  const origin = material?.origin;
  const mechanical = recordedMechanics(controller.metadata);
  const resistant = openingResistance(mechanical.mechanics);
  const session = createTactileSession(initial, {...config, ...(hostTrajectory && {trajectoryLimit: 0}), ...mechanical,
    checkpoint: origin?.checkpoint});
  const preflight = controller.metadata.noOpPolicy === noOpPolicy ? session : undefined;
  const started = new Date().toISOString();
  const start = performance.now(), deadline = start + config.durationMs;
  const duration = AbortSignal.timeout(config.durationMs);
  const decisions: Decision[] = [], log: Entry[] = [];
  const memory = createMemory(config, handOrigin(origin));
  onAppearance?.(session.appearance());
  let correction: string | undefined;
  let stopStatus: StopStatus | undefined;
  function hostLimit(): Ending | undefined {
    if (signal?.aborted) return 'host-stop';
    if (performance.now() >= deadline || duration.aborted) return 'duration';
    if (log.length >= config.maxCommands) return 'motor-limit';
  }

  let ending: Ending | undefined;
  let autonomous = 0;
  let actor = origin?.openingActor;
  const openingRelaxations: number[] = [];
  function relaxOpening() {
    if (session.relaxOpening()) openingRelaxations.push(log.length);
    return boundary();
  }
  const sceneOrigin = shared?.present && material ? compactExperiment(initial) : initial;
  const boundary = (): SharedBoundary => ({paper: session.appearance(),
    creases: session.experiment().final.creases.map(({a,b}) => ({a,b})), motor: memory.motor, handMode: memory.handMode,
    remaining: config.maxDecisions - autonomous, commandBudget: config.maxCommands - log.length,
    physical: decisions.length, autonomous, ...(resistant && {underTension: session.underTension()}),
    ...(shared?.present && {scene: {initial: sceneOrigin, ...(origin && {origin}), step: config.step, pixelsPerUnit: config.pixelsPerUnit,
      sensoryVersion: TACTILE_VERSION, entries: log, end: log.length, material: session.experiment().final,
      ...mechanical, ...(resistant && {openingRelaxations})}})});
  while (!(ending = hostLimit())) {
    if (autonomous + (shared?.extraChoicesSpent?.() ?? 0) >= config.maxDecisions) { ending = 'decision-limit'; break; }
    const human = shared && await shared.before(boundary(), signal ? AbortSignal.any([duration, signal]) : duration,
      resistant ? relaxOpening : undefined);
    if ((ending = hostLimit())) break;
    const decision: Decision = {view: memory.view(correction), motorStart: log.length, motorCount: 0};
    const nextActor = human ? 'human' : 'autonomous';
    if (actor !== nextActor && session.underTension()) relaxOpening();
    actor = nextActor;
    decisions.push(decision);
    if (human) decision.source = 'human';
    else autonomous++;
    const requested = performance.now();
    const requestDeadline = requested + config.timeoutMs;
    const timeout = AbortSignal.timeout(config.timeoutMs);
    const request = AbortSignal.any(signal ? [duration, timeout, signal] : [duration, timeout]);
    let rejectOnAbort: (() => void) | undefined;
    try {
      const cancelled = new Promise<never>((_, reject) => {
        rejectOnAbort = () => reject(request.reason);
        request.addEventListener('abort', rejectOnAbort, {once: true});
      });
      // Controllers receive a detached observation. Session, host history and diagnostics stay here.
      const input: ReturnType<Controller['decide']> = human && shared
        ? shared.forecast(human, request).then(() => ({raw: JSON.stringify(human)}))
        : controller.decide(structuredClone(decision.view), request, structuredClone(turns),
          metadata => { decision.responseMetadata = structuredClone(metadata); });
      const reply = await Promise.race([input, cancelled]);
      decision.raw = reply.raw;
      decision.generatedTokens = reply.generatedTokens;
      if (reply.responseMetadata) decision.responseMetadata = reply.responseMetadata;
    } catch (err) {
      decision.error = err instanceof Error ? err.message : 'Controller failed.';
      if (err instanceof ProviderError) decision.providerResponse = {body: err.body, truncated: err.truncated};
      ending = hostLimit() ?? (timeout.aborted ? 'model-timeout' : 'provider-error');
      break;
    } finally {
      if (controller.metadata.type === 'lmstudio') decision.latencyMs = Math.round(performance.now() - requested);
      if (rejectOnAbort) request.removeEventListener('abort', rejectOnAbort);
    }
    if ((ending = hostLimit())) break;
    if (performance.now() >= requestDeadline) {
      decision.error = 'Controller exceeded its response deadline.';
      ending = 'model-timeout'; break;
    }
    const reply = checkReply(decision.raw, mode, decisions.length - 1, memory.motor, preflight);
    if ('error' in reply) {
      const {error, noOpReason} = reply;
      decision.error = error;
      if (noOpReason) decision.noOpReason = noOpReason;
      correction = hostOnlyRetries ? groundedRetryCorrection(decisions.length, stopStatus === 'pending', noOpReason && error) : error;
      if (mode === 'native-tools' && !hostOnlyRetries) rememberTurn(turns, rejectedTurn(decision.raw, correction, decision.view), config.recentLimit);
      continue;
    }
    correction = undefined;
    const {choice, call, formatCorrection} = reply;
    decision.choice = choice;
    if (formatCorrection) decision.formatCorrection = formatCorrection;
    stopStatus = nextStopStatus(choice, stopStatus, confirmStop);
    if (predictor && choice.action !== 'stop') decision.prediction = predictor.predict(decision.view, choice);
    if (choice.note) decision.inquiry = memory.inquire(choice.note);
    const senses: ReturnType<typeof observe>[] = [];
    const readings: MotorReading[] = [];
    let complete = true;
    for (const command of path(choice, memory.motor, config)) {
      if (hostLimit()) { complete = false; break; }
      const feedback = execute(session.hand, command);
      log.push({command, feedback});
      decision.motorCount++;
      const sense = observe(feedback, command);
      memory.record(asAction(command), sense, resistant ? paperHandMode({mode: session.mode()}) : undefined);
      if (call) senses.push(sense);
      if (onReadings || onAppearance) readings.push({sense, handMode: memory.handMode});
    }
    if ((onReadings || onAppearance) && readings.length) {
      const action: Action = 'at' in choice ? {action: choice.action, at: choice.at} : {action: choice.action};
      const result = {decisionIndex: decisions.length - 1, action, readings, complete,
        ...(human && {motorEvidence: log.slice(decision.motorStart)})};
      if (complete) onAppearance?.(session.appearance(), structuredClone(result));
      onReadings?.(structuredClone(result));
    }
    if (call) {
      const learning = predictor && decision.prediction && senses.length ? predictor.update(decision.prediction, senses) : undefined;
      decision.tool = toolExchange(call, decision.motorStart, senses, memory, true, learning, stopStatus);
      rememberTurn(turns, {...decision.tool, before: decision.view, stopStatus}, config.recentLimit);
    }
    if (choice.action === 'stop' && stopStatus !== 'pending') { ending = 'agent-stop'; break; }
  }
  if (resistant && ending !== 'decision-limit') relaxOpening();
  shared?.present?.(boundary());
  const trajectory: TactileTrajectory = hostTrajectory ? {
    version: TACTILE_VERSION, pixelsPerUnit: config.pixelsPerUnit,
    entries: log.slice(0, config.trajectoryLimit), truncated: log.length > config.trajectoryLimit,
    ...mechanical,
  } : session.trajectory() ?? {
    version: TACTILE_VERSION, pixelsPerUnit: config.pixelsPerUnit, entries: [], truncated: log.length > 0,
    ...mechanical,
  };
  return {version: mode === 'hermes-tools' ? 7 : mode === 'native-tools' ? 6 : mode === 'structured' ? 2 : 4,
    ...(predictor && {curiosity: structuredClone(curiosityConfig)}), memoryPolicy: structuredClone(episodeMemoryPolicy), started, elapsedMs: Math.round(performance.now() - start), controller: controller.metadata,
    settings: config, initial, decisions, trajectory, overflow: log.slice(trajectory.entries.length),
    ending, inquiryNotebook: memory.inquiryNotebook, sensoryMemory: memory.sensoryMemory, experiment: session.experiment(),
    ...(openingRelaxations.length && {openingRelaxations}),
    ...(material && {material: {...(origin && {origin}), end: paperHand(session, log.at(-1), origin, actor)}})};
}

// JSON object key order can change when a saved record passes through another tool.
function sortedJSON(value: unknown): string {
  return JSON.stringify(value, (_key, item) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return item;
    return Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]]));
  });
}

type HistoricalEpisode = Pick<Episode, 'initial' | 'experiment' | 'trajectory' | 'overflow'> & {
  version: 1; settings: Omit<Settings, 'sensoryLimit'>; decisions: Pick<Decision, 'motorStart' | 'motorCount'>[];
};

type RecordedEpisode = Omit<Episode, 'initial' | 'experiment'> & {initial: ExperimentRecord; experiment: ExperimentRecord};

export function replayEpisode(record: RecordedEpisode | HistoricalEpisode,
  onDecision?: (index: number, experiment: Experiment, motor: Point) => void, onAppearance?: AppearanceObserver) {
  if (record.version !== 1 && record.version !== 2 && record.version !== 3 && record.version !== 4 && record.version !== 5 && record.version !== 6 && record.version !== 7) throw new Error('Unsupported Clydie episode version.');
  const initial = importExperiment(JSON.stringify(record.initial));
  const {trajectory} = record;
  if (trajectory.truncated || record.overflow.length) return {status: 'incomplete' as const};
  const config = settings(record.settings);
  const humanDecisions = record.version === 1 ? 0 : record.decisions.filter(d => d.source === 'human').length;
  if (trajectory.pixelsPerUnit !== config.pixelsPerUnit || trajectory.entries.length > config.maxCommands ||
      humanDecisions > (record.version === 1 ? 0 : config.maxCommands) ||
      record.decisions.length - humanDecisions > config.maxDecisions) throw new Error('Trajectory exceeds recorded settings.');
  if (![1, 2, 3].includes(trajectory.version)) throw new Error('Unsupported tactile trajectory.');
  if (record.version === 1 && onAppearance) throw new Error('Visual replay needs decision-level motor actions.');
  const material = record.version === 1 ? undefined : record.material;
  const origin = material?.origin;
  const mechanical = record.version === 1 ? {} : recordedMechanics(record.controller);
  const recorded = recordedMechanics(trajectory, LEGACY_MECHANICS_VERSION);
  if (mechanical.mechanics !== recorded.mechanics || mechanical.mechanicsVersion !== recorded.mechanicsVersion) {
    throw new Error('Tactile trajectory mechanics disagree with its controller.');
  }
  const resistant = openingResistance(mechanical.mechanics);
  const relaxations = record.version === 1 ? [] : record.openingRelaxations ?? [];
  if (relaxations.some((cursor, i) => !resistant || !Number.isInteger(cursor) ||
      cursor < 0 || cursor > trajectory.entries.length || (i > 0 && cursor <= relaxations[i - 1]))) {
    throw new Error('Invalid recorded opening relaxation.');
  }
  let actor = origin?.openingActor;
  const pendingRelaxations = new Set(relaxations);
  const session = createTactileSession(initial, {pixelsPerUnit: config.pixelsPerUnit, sensoryVersion: trajectory.version,
    ...mechanical, checkpoint: origin?.checkpoint});
  function relaxAt(cursor: number) {
    if (pendingRelaxations.delete(cursor) && !session.relaxOpening()) throw new Error('Replay found no opening tension to relax.');
  }
  onAppearance?.(session.appearance());
  function replayMotor({command, feedback}: Entry) {
    const actual = execute(session.hand, command);
    if (sortedJSON(actual) !== sortedJSON(feedback)) throw new Error('Replay disagrees with recorded tactile feedback.');
    return actual;
  }
  let count = 0;
  for (const d of record.decisions) {
    if (d.motorStart !== count || !Number.isSafeInteger(d.motorCount) || d.motorCount < 0) throw new Error('Invalid decision motor range.');
    count += d.motorCount;
  }
  if (count !== trajectory.entries.length) throw new Error('Decision log and trajectory length disagree.');
  let motor = {x: 0, y: 0};
  for (const entry of trajectory.entries) {
    const {command} = entry;
    const {kind, ...args} = command;
    if (!['trace', 'drag', 'move', 'release', 'mark', 'flip', 'unfold'].includes(kind) || 'action' in args || 'note' in args) {
      throw new Error('Unknown recorded motor command.');
    }
    const action = kind === 'trace' ? 'beginTrace' : kind === 'drag' ? 'beginDrag' : kind;
    const choice = parseChoice(JSON.stringify({action, ...args}));
    if ('at' in choice) {
      if (action === 'move' && Math.hypot(choice.at.x - motor.x, choice.at.y - motor.y) * config.pixelsPerUnit > 4096) {
        throw new Error('Recorded movement exceeds the tactile step limit.');
      }
      motor = choice.at;
    }
    if (record.version === 1) replayMotor(entry);
  }
  if (record.version !== 1) {
    const mode = interactionMode(record.controller);
    const exploration = explorationMode(record.controller.explorationMode, mode);
    const cue = record.controller.actionCue;
    if (cue !== undefined && (cue !== actionCuePolicy || record.version !== 6 ||
        mode !== 'native-tools' || exploration !== 'bayesian' || record.controller.tool_choice !== 'required')) {
      throw new Error('Unsupported recorded action cue policy.');
    }
    const retry = record.controller.retryPolicy;
    const hostOnlyRetries = retry === groundedRetryPolicy;
    if (retry !== undefined && (!hostOnlyRetries || cue !== actionCuePolicy)) throw new Error('Unsupported recorded retry policy.');
    const rejectsNoOps = record.controller.noOpPolicy === noOpPolicy;
    if (record.controller.noOpPolicy !== undefined && (!rejectsNoOps || !hostOnlyRetries || trajectory.version !== 3)) {
      throw new Error('Unsupported recorded no-op policy.');
    }
    const preflight = rejectsNoOps ? session : undefined;
    const stopPolicy = record.controller.stopPolicy;
    const confirmStop = stopPolicy === confirmStopPolicy;
    if (stopPolicy !== undefined && (!confirmStop || !hostOnlyRetries)) throw new Error('Unsupported recorded stop policy.');
    if ((record.version === 7) !== (mode === 'hermes-tools')) throw new Error('Hermes text-tool history requires version 7.');
    if (record.version === 6 && mode !== 'native-tools') throw new Error('Version 6 requires native tool history.');
    if (record.version < 6 && (record.version === 5) !== (exploration !== 'baseline')) throw new Error('Exploration mode and episode version disagree.');
    const reportBoredom = record.controller.boredomPolicy === boredomPolicy;
    if (record.controller.boredomPolicy !== undefined &&
        (!reportBoredom || record.version !== 6 || mode !== 'native-tools' || exploration !== 'bayesian')) {
      throw new Error('Unsupported recorded boredom policy.');
    }
    const explainBoredom = record.controller.boredomCuePolicy === boredomCuePolicy;
    if (record.controller.boredomCuePolicy !== undefined && (!explainBoredom || !reportBoredom || !hostOnlyRetries)) {
      throw new Error('Unsupported recorded boredom cue policy.');
    }
    const predictor = exploration === 'bayesian' ? createCuriosity(reportBoredom) : undefined;
    if (sortedJSON(record.curiosity) !== sortedJSON(predictor && curiosityConfig)) throw new Error('Unknown predictor configuration.');
    const turns: HistoryTurn[] = [];
    if ((mode === 'structured') !== (record.version === 2)) throw new Error('Interaction and episode version disagree.');
    const memory = createMemory(config, handOrigin(origin));
    let correction: string | undefined;
    let stopStatus: StopStatus | undefined;
    let agentStopped = false;
    const policy = hostOnlyRetries ? groundedMemoryPolicy :
      record.version === 6 && 'rejectedProse' in record.memoryPolicy ? nativeMemoryPolicy : memoryPolicy;
    if (sortedJSON(record.memoryPolicy) !== sortedJSON(policy)) throw new Error('Unknown sensory memory policy.');
    // Early v6 episodes evicted snapshot observations before shortening the rejected reply.
    const correctionPolicy = hostOnlyRetries ? groundedMemoryPolicy.rejectedProse : record.version < 6 ? 'legacy-notices' :
      policy === nativeMemoryPolicy ? nativeMemoryPolicy.rejectedProse : 'truncate-after-observations';
    const interrupted = record.ending === 'duration' || record.ending === 'host-stop' ||
      (record.ending === 'motor-limit' && trajectory.entries.length === config.maxCommands);
    for (const [decisionIndex, d] of record.decisions.entries()) {
      relaxAt(d.motorStart);
      const nextActor = d.source === 'human' ? 'human' : 'autonomous';
      if (actor !== nextActor && session.underTension()) throw new Error('Replay found tension carried between actors.');
      actor = nextActor;
      if (record.version >= 3 && agentStopped) throw new Error('Replay disagrees with recorded stop decision.');
      const view = memory.view(correction);
      if (sortedJSON(d.view) !== sortedJSON(view)) throw new Error('Replay disagrees with recorded controller view.');
      if (record.version >= 3 && (d.raw !== undefined || ((record.version === 7 || confirmStop) && d.responseMetadata))) {
        const {instructions, inputBudget} = record.controller;
        if (typeof instructions !== 'string' || typeof inputBudget !== 'number' || !Number.isFinite(inputBudget)) {
          throw new Error('Missing recorded input configuration.');
        }
        const input = motorMessages(instructions, view, turns, mode, inputBudget, exploration !== 'baseline',
          correctionPolicy, cue === actionCuePolicy, explainBoredom);
        if (input.inputBytes !== d.responseMetadata?.inputBytes || sortedJSON(input.messages) !== sortedJSON(d.responseMetadata?.messages)) {
          throw new Error('Replay disagrees with recorded model input.');
        }
      }
      if (d.choice) {
        const reply = checkReply(d.raw ?? '', mode, decisionIndex, memory.motor, preflight);
        if ('error' in reply || d.noOpReason !== undefined) throw new Error('Replay disagrees with recorded choice.');
        const {choice: parsed, call, formatCorrection} = reply;
        if (record.version === 7 && formatCorrection !== d.formatCorrection) throw new Error('Replay disagrees with recorded tag correction.');
        if (sortedJSON(parsed) !== sortedJSON(d.choice)) throw new Error('Replay disagrees with recorded choice.');
        stopStatus = nextStopStatus(parsed, stopStatus, confirmStop);
        agentStopped = parsed.action === 'stop' && stopStatus !== 'pending';
        const inquiry = parsed.note ? memory.inquire(parsed.note) : undefined;
        if (sortedJSON(inquiry) !== sortedJSON(d.inquiry)) throw new Error('Replay disagrees with time-stamped inquiry.');
        const senses: ReturnType<typeof observe>[] = [];
        const readings: MotorReading[] = [];
        const prediction = parsed.action === 'stop' ? undefined : predictor?.predict(view, parsed);
        if (sortedJSON(prediction) !== sortedJSON(d.prediction)) throw new Error('Replay disagrees with recorded Bayesian prediction.');
        const expected = path(parsed, memory.motor, config);
        for (let i = d.motorStart; i < d.motorStart + d.motorCount; i++) {
          const command = trajectory.entries[i].command;
          const next = expected.next();
          if (next.done || sortedJSON(next.value) !== sortedJSON(command)) {
            throw new Error(`Recorded command at motor index ${i} disagrees with the choice's motor path.`);
          }
          const sense = observe(replayMotor(trajectory.entries[i]), command);
          memory.record(asAction(command), sense, resistant ? paperHandMode({mode: session.mode()}) : undefined);
          if (call) senses.push(sense);
          if (onAppearance) readings.push({sense, handMode: memory.handMode});
        }
        const complete = Boolean(expected.next().done);
        if (!complete && !(interrupted && d === record.decisions.at(-1))) {
          throw new Error('Recorded decision ends before its motor path is complete.');
        }
        const learning = predictor && prediction && senses.length ? predictor.update(prediction, senses) : undefined;
        const exchange = call && toolExchange(call, d.motorStart, senses, memory, record.version >= 4, learning, stopStatus);
        if (sortedJSON(exchange) !== sortedJSON(d.tool)) throw new Error('Replay disagrees with recorded tool call or host result.');
        if (exchange) rememberTurn(turns, {...exchange, before: view, stopStatus}, config.recentLimit);
        correction = undefined;
        if (d.motorCount) onDecision?.(decisionIndex, session.experiment(), memory.motor);
        if (complete && readings.length && onAppearance) {
          const action: Action = 'at' in parsed ? {action: parsed.action, at: parsed.at} : {action: parsed.action};
          onAppearance(session.appearance(), {decisionIndex, action, readings, complete});
        }
      } else {
        if (d.motorCount || d.inquiry || d.tool || d.prediction || (record.version === 7 && d.formatCorrection)) throw new Error('Invalid decision issued motor commands or inquiry.');
        // Rejected requests can lead to another decision. Transport and deadline errors end the run.
        if (d.noOpReason !== undefined || d !== record.decisions.at(-1) || (record.version >= 3 && record.ending === 'decision-limit')) {
          if (d.raw === undefined) throw new Error('Missing model reply before correction.');
          const reply = checkReply(d.raw, mode, decisionIndex, memory.motor, preflight);
          if (!('error' in reply) || reply.error !== d.error || reply.noOpReason !== d.noOpReason) {
            throw new Error('Replay disagrees with recorded rejection or correction.');
          }
          const {error, noOpReason} = reply;
          correction = hostOnlyRetries ? groundedRetryCorrection(decisionIndex + 1, stopStatus === 'pending', noOpReason && error) : error;
          if (record.version === 6 && !hostOnlyRetries) rememberTurn(turns, rejectedTurn(d.raw, error, view), config.recentLimit);
        }
      }
    }
    if (record.version >= 3 && (record.ending === 'agent-stop') !== agentStopped) {
      throw new Error('Replay disagrees with recorded stop decision.');
    }
    if (confirmStop && ((record.ending === 'decision-limit' && record.decisions.length !== config.maxDecisions) ||
        (record.ending === 'motor-limit' && count !== config.maxCommands))) {
      throw new Error('Replay disagrees with recorded host limit.');
    }
    if (sortedJSON(record.sensoryMemory) !== sortedJSON(memory.sensoryMemory) ||
        sortedJSON(record.inquiryNotebook) !== sortedJSON(memory.inquiryNotebook)) throw new Error('Replay disagrees with final memory.');
  }
  relaxAt(trajectory.entries.length);
  if (pendingRelaxations.size) throw new Error('Replay found an unconsumed opening relaxation.');
  const final = 'compactHistory' in record.experiment
    ? compactExperiment(session.experiment(), record.experiment.compactHistory) : session.experiment();
  if (sortedJSON(final) !== sortedJSON(record.experiment)) throw new Error('Replay disagrees with canonical experiment.');
  if (material && sortedJSON(paperHand(session, trajectory.entries.at(-1), origin, actor)) !== sortedJSON(material.end)) {
    throw new Error('Replay disagrees with the terminal paper hand.');
  }
  return {status: 'verified' as const};
}

export function summarize(record: Episode) {
  const entries = [...record.trajectory.entries, ...record.overflow];
  const contacts: Record<string, number> = {}, outcomes: Record<string, number> = {};
  let snaps = 0, resistance = 0;
  for (const {feedback} of entries) {
    if (feedback.validation) {
      const key = feedback.validation.status;
      outcomes[key] = (outcomes[key] ?? 0) + 1;
    }
    for (const event of feedback.events) {
      if (event.kind === 'contact') contacts[event.contact] = (contacts[event.contact] ?? 0) + 1;
      if (event.kind === 'snap-acquired') snaps++;
      if (event.kind === 'resistance') resistance++;
    }
  }
  const attempts = record.experiment.attempts.slice(record.initial.attempts.length);
  return {decisions: record.decisions.length, motorCommands: entries.length, invalidChoices: record.decisions.filter(d => d.raw !== undefined && !d.choice && d.error).length,
    contacts, snaps, resistance, feedbackOutcomes: outcomes, recordedOperations: attempts.map(a => a.operation ?? 'fold'),
    finalFacets: record.experiment.final.facets.length, finalCreases: record.experiment.final.creases.length,
    finalMarks: record.experiment.final.marks?.length ?? 0, ending: record.ending};
}
