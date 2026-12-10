import { distance, lerp, scale, type Mat, type Vec } from '../../vendor/origamio/src/geometry';
import { createGestureInterpreter, type ConstraintIssue, type Draft, type GripState } from '../playground/gestures';
import type { Landmark, SurfaceContact } from '../playground/geometry';
import { commitInterpretation, interpretGesture, uniqueAccepted } from '../playground/intent';
import type { Validation } from './engine';
import {
  activeFoldAttempts, canFlip, canUnfold, openingMotions, recordFlip, recordMark, recordUnfold, type Experiment,
} from './experiment';
import { paperInView } from './paper-pose';
import { realizeMarkedPerpendicular } from './proof-geometry';
import {LEGACY_MECHANICS_VERSION, MECHANICS_VERSION, creaseResponse, openingResistance, recordedMechanics,
  type Mechanics, type MechanicsVersion} from './mechanics';

export type TactileContact = SurfaceContact;
export type TactileSnap = 'point' | 'line' | 'axis' | 'opening';
export type TactileEvent =
  | {readonly kind: 'contact'; readonly motor: Vec; readonly contact: TactileContact}
  | {readonly kind: 'contact-lost' | 'snap-lost'; readonly motor: Vec}
  | {readonly kind: 'snap-acquired'; readonly motor: Vec; readonly constraint: TactileSnap}
  | {readonly kind: 'resistance'; readonly motor: Vec; readonly validation: Validation};

export interface TactileFeedback {
  /** The probe or gripper position supplied by the controller, never a target position. */
  readonly motor: Vec;
  readonly proximity: number;
  readonly contact?: TactileContact;
  readonly landmark?: Landmark;
  readonly snapped: boolean;
  readonly events: readonly TactileEvent[];
  readonly validation?: Validation;
  /** Host diagnostics. The projection exposes only the ordinary sensed events. */
  readonly opening?: {readonly phase: 'pull' | 'opened' | 'impossible' | 'invalidated' | 'relaxed'; readonly heldGrip?: true};
}

export interface TactileHand {
  beginDrag(at: Vec): TactileFeedback;
  beginTrace(at: Vec): TactileFeedback;
  move(to: Vec): TactileFeedback;
  release(): TactileFeedback;
  mark(): TactileFeedback;
  flip(): TactileFeedback;
  unfold(): TactileFeedback;
}

export type TactileCommand =
  | {readonly kind: 'drag' | 'trace' | 'move'; readonly at: Vec}
  | {readonly kind: 'release' | 'mark' | 'flip' | 'unfold'};

export type TactileNoOpReason = 'stationary-move' | 'stationary-trace' | 'idle-release';

export interface TactileTrajectory {
  readonly version: 1 | 2 | 3;
  readonly pixelsPerUnit: number;
  readonly entries: readonly {readonly command: TactileCommand; readonly feedback: TactileFeedback}[];
  readonly truncated: boolean;
  readonly mechanics?: Mechanics;
  readonly mechanicsVersion?: MechanicsVersion;
}

export const TACTILE_VERSION = 3;

export interface TactileCheckpoint {
  readonly motor: Vec;
  readonly mode?: 'trace' | 'drag';
  readonly grip?: {readonly at: Vec; readonly state: GripState};
  readonly draft?: Draft;
  readonly issue?: ConstraintIssue;
  readonly lock?: string;
  readonly verdict?: Validation;
  readonly tension?: number;
}

export interface TactileOptions {
  readonly sensoryVersion?: TactileTrajectory['version'];
  /** Similarity transform used for the shared screen-space gesture thresholds. */
  readonly pixelsPerUnit?: number;
  /** Retain this many commands in a separate replayable log, up to 2048. Defaults to zero. */
  readonly trajectoryLimit?: number;
  readonly checkpoint?: TactileCheckpoint;
  readonly mechanics?: Mechanics;
  readonly mechanicsVersion?: MechanicsVersion;
}

type SurfaceSample = NonNullable<ReturnType<ReturnType<typeof createGestureInterpreter>['surfaceAt']>>;
const CONTACT_PIXELS = 3;
const WARM_PIXELS = 12;
const STEP_PIXELS = 2;
const MAX_MOVE_PIXELS = 4096;
const MAX_LOG_ENTRIES = 2048;
const MAX_LOG_EVENTS = 4096;
const rejected = (code: string, reason: string): Validation => ({status: 'rejected', code, reason});
const unverified = (code: string, reason: string): Validation => ({status: 'unverified', code, reason});
const historyFull = () => unverified('history-limit', 'The experiment has reached its history limit.');

export function executeTactileCommand(hand: TactileHand, command: TactileCommand): TactileFeedback {
  switch (command.kind) {
    case 'drag': return hand.beginDrag(command.at);
    case 'trace': return hand.beginTrace(command.at);
    case 'move': return hand.move(command.at);
    case 'release': return hand.release();
    case 'mark': return hand.mark();
    case 'flip': return hand.flip();
    case 'unfold': return hand.unfold();
  }
}

/** Give the controller only `hand`. The host owns the experiment and diagnostic log. */
export function createTactileSession(initial: Experiment, options: TactileOptions = {}) {
  let experiment = initial;
  const version = options.sensoryVersion ?? TACTILE_VERSION;
  const mechanical = recordedMechanics(options, MECHANICS_VERSION);
  const resistanceEnabled = openingResistance(mechanical.mechanics);
  const matchReversal = mechanical.mechanicsVersion === MECHANICS_VERSION;
  if (version !== 1 && version !== 2 && version !== 3) throw new Error('Unsupported tactile sensory version.');
  const pixelsPerUnit = options.pixelsPerUnit ?? 400;
  const logLimit = options.trajectoryLimit ?? 0;
  if (!Number.isFinite(pixelsPerUnit) || pixelsPerUnit < 32 || pixelsPerUnit > 4096) {
    throw new RangeError('Virtual pixels per sheet unit must be between 32 and 4096.');
  }
  if (!Number.isInteger(logLimit) || logLimit < 0 || logLimit > MAX_LOG_ENTRIES) {
    throw new RangeError('Invalid tactile trajectory limit.');
  }
  const transform: Mat = {a: pixelsPerUnit, b: 0, c: 0, d: pixelsPerUnit, e: 0, f: 0};
  let position: Vec = {x: 0, y: 0};
  let mode: 'drag' | 'trace' | undefined;
  let grippedAt: Vec | undefined;
  let surface: SurfaceSample = {proximity: 0};
  let lock: string | undefined;
  let draft: Draft | undefined;
  let issue: ConstraintIssue | undefined;
  let interpretedDraft: Draft | undefined;
  let interpretations: ReturnType<typeof interpretGesture> = [];
  let verdict: Validation | undefined;
  let events: TactileEvent[] = [];
  const entries: TactileTrajectory['entries'][number][] = [];
  let truncated = false;
  let loggedEvents = 0;
  let previewing = false;
  let tension: number | undefined;

  const gestures = createGestureInterpreter({
    transform: () => transform,
    exposedOnly: true,
    conditionedCreases: creaseResponse(mechanical.mechanics),
    snapping: () => true,
    openingMotions: () => openingMotions(experiment),
    show(next, _, problem) {
      if (next !== draft) interpretedDraft = undefined;
      draft = next;
      issue = problem;
    },
    commit(next, openings) {
      const interpretations = interpretGesture(experiment, next, matchReversal ? openings : undefined);
      const proposal = uniqueAccepted(next, interpretations);
      if (proposal && canFlip(experiment)) {
        experiment = commitInterpretation(experiment, proposal);
        verdict = experiment.attempts.at(-1)!.validation;
      } else {
        verdict = proposal ? historyFull() : draftVerdict(interpretations[0]?.result.validation);
      }
    },
    markedPerpendicular: (...refs) => realizeMarkedPerpendicular(experiment, ...refs),
  });
  syncPaper();

  function draftVerdict(validation: Validation | undefined): Validation {
    if (validation?.status === 'accepted') {
      return unverified('competing-interpretations', 'The gesture has competing interpretations. Move to resolve the choice before release.');
    }
    return validation ?? (issue?.status === 'rejected'
      ? rejected('unsolved-gesture', issue.reason)
      : unverified('unsolved-gesture', issue?.reason ?? 'No fold or opening was proposed by this movement.'));
  }

  function syncPaper() {
    interpretedDraft = undefined;
    gestures.setContext(paperInView(experiment.final), 'corner');
  }

  function currentInterpretations(next: Draft) {
    if (next !== interpretedDraft) {
      interpretations = interpretGesture(experiment, next, matchReversal ? gestures.tracking()?.openings : undefined);
      interpretedDraft = next;
    }
    return interpretations;
  }

  function input(at: Vec) {
    return {point: scale(at, pixelsPerUnit), pointerType: 'mouse', id: 1, time: 0};
  }

  function trace(at: Vec) {
    const next = gestures.surfaceAt(at, WARM_PIXELS / pixelsPerUnit, CONTACT_PIXELS / pixelsPerUnit, version === 1 ? 1 : 2) ?? {proximity: 0};
    if (next.key !== surface.key) {
      if (next.contact) events.push({kind: 'contact', motor: at, contact: next.contact});
      else if (surface.contact) events.push({kind: 'contact-lost', motor: at});
    }
    surface = next;
  }

  function resistance(validation: Validation, at = position) {
    events.push({kind: 'resistance', motor: at, validation});
  }

  function drag(at: Vec, last: boolean) {
    const sample = input(at);
    gestures.noticeMovement(sample);
    gestures.move(sample);
    const next = gestures.snapObservation().key;
    if (lock !== next) {
      if (lock) events.push({kind: 'snap-lost', motor: at});
      if (next) {
        const constraint = next.startsWith('opening/') ? 'opening'
          : next.startsWith('point/') ? 'point' : next.startsWith('line/') ? 'line' : 'axis';
        events.push({kind: 'snap-acquired', motor: at, constraint});
      }
      lock = next;
      if (next && !last && draft) {
        const result = currentInterpretations(draft)[0]?.result.validation;
        if (result && result.status !== 'accepted') resistance(result, at);
      }
    }
    if (last && draft) {
      const options = currentInterpretations(draft);
      if (!uniqueAccepted(draft, options)) verdict = draftVerdict(options[0]?.result.validation);
    } else if (last && issue?.status) verdict = draftVerdict(undefined);
  }

  function end() {
    if (lock) events.push({kind: 'snap-lost', motor: position});
    if (surface.contact) events.push({kind: 'contact-lost', motor: position});
    lock = undefined;
    surface = {proximity: 0};
    mode = undefined;
    grippedAt = undefined;
    gestures.cancel();
  }

  function checkPosition(at: Vec) {
    if (!Number.isFinite(at?.x * pixelsPerUnit) || !Number.isFinite(at?.y * pixelsPerUnit)) {
      throw new RangeError('A motor position must be finite.');
    }
  }

  const atCurrentPosition = (at: Vec) => position.x === at.x && position.y === at.y;

  function noOpReason(action: TactileCommand): TactileNoOpReason | undefined {
    switch (action.kind) {
      case 'move': {
        if (!atCurrentPosition(action.at)) return;
        if (mode === 'drag') {
          const preview = gestures.previewDrag(input(action.at));
          if (preview) {
            const current = {draft, issue, observation: gestures.snapObservation(), snapKey: gestures.tracking()?.snapKey};
            // A fresh projection can change the draft or constraint at the same motor position.
            if (JSON.stringify(preview) !== JSON.stringify(current)) return;
          }
        }
        return 'stationary-move';
      }
      case 'trace':
        if (mode === 'trace' && atCurrentPosition(action.at)) return 'stationary-trace';
        break;
      case 'release':
        if (tension === undefined && !mode && !lock && !draft && !gestures.pinned()) return 'idle-release';
        break;
    }
  }

  function command(action: TactileCommand): TactileFeedback {
    events = [];
    verdict = undefined;
    let opening: TactileFeedback['opening'];
    if (action.kind !== 'unfold' && tension !== undefined) {
      if ('at' in action) checkPosition(action.at);
      tension = undefined;
      opening = {phase: 'relaxed'};
    }
    switch (action.kind) {
      case 'drag':
      case 'trace':
        checkPosition(action.at);
        // Keep a tracing finger down at the same point. The common recorder below still logs the command.
        if (version === 3 && action.kind === 'trace' && mode === 'trace' && atCurrentPosition(action.at)) break;
        end();
        position = action.at;
        if (action.kind === 'trace') {
          mode = 'trace';
          trace(position);
        } else if (gestures.press(input(position))) {
          mode = 'drag';
          grippedAt = position;
        }
        else verdict = rejected('no-grab', 'There is no accessible grab here.');
        break;
      case 'move': {
        checkPosition(action.at);
        const pixels = distance(position, action.at) * pixelsPerUnit;
        if (mode && pixels > MAX_MOVE_PIXELS) throw new RangeError('Divide this motion into shorter moves.');
        const steps = Math.max(1, Math.ceil(pixels / STEP_PIXELS));
        if (mode) for (let i = 1; i <= steps; i++) {
          const at = i === steps ? action.at : lerp(position, action.at, i / steps);
          if (mode === 'trace') trace(at);
          else drag(at, i === steps);
        }
        position = action.at;
        break;
      }
      case 'release':
        if (mode === 'drag') {
          gestures.finish(input(position));
          verdict ??= draftVerdict(undefined);
          if (verdict.status === 'accepted') syncPaper();
        }
        end();
        break;
      case 'mark': {
        const point = mode === 'trace' ? surface.intersection : undefined;
        if (!point) verdict = rejected('no-intersection', 'Trace an accessible intersection before marking.');
        else if (surface.contact === 'mark') verdict = rejected('already-marked', 'This material point is already marked.');
        else if (!canFlip(experiment)) verdict = historyFull();
        else {
          try {
            experiment = recordMark(experiment, point.point, point.sources);
            verdict = experiment.attempts.at(-1)!.validation;
            syncPaper();
            trace(position);
          } catch {
            verdict = unverified('mark-unverified', 'The contacted intersection could not be verified for marking.');
          }
        }
        break;
      }
      case 'flip':
        end();
        if (!canFlip(experiment)) verdict = historyFull();
        else {
          experiment = recordFlip(experiment);
          verdict = experiment.attempts.at(-1)!.validation;
          syncPaper();
        }
        break;
      case 'unfold':
        if (resistanceEnabled) {
          const pending = tension;
          tension = undefined;
          const target = activeFoldAttempts(experiment).at(-1);
          if (!canFlip(experiment)) verdict = historyFull();
          else if (target === undefined) verdict = rejected('no-active-fold', 'There is no active fold to unfold.');
          else if ((pending !== undefined && pending !== target) || !canUnfold(experiment)) {
            verdict = unverified('unfold-unverified', 'The latest active fold could not be verified for reversal.');
          }
          if (verdict) {
            opening = {phase: pending === undefined ? 'impossible' : 'invalidated',
              ...(mode === 'drag' && {heldGrip: true})};
          } else if (pending === undefined) {
            end();
            tension = target;
            resistance(unverified('opening-tension', 'Flap under tension. Pull again to open, or release to let it settle.'));
            opening = {phase: 'pull'};
          } else {
            experiment = recordUnfold(experiment, pending);
            verdict = experiment.attempts.at(-1)!.validation;
            syncPaper();
            opening = {phase: 'opened'};
          }
          break;
        }
        end();
        if (!canFlip(experiment)) verdict = historyFull();
        else if (canUnfold(experiment)) {
          experiment = recordUnfold(experiment);
          verdict = experiment.attempts.at(-1)!.validation;
          syncPaper();
        } else if (activeFoldAttempts(experiment).length) {
          verdict = unverified('unfold-unverified', 'The latest active fold could not be verified for reversal.');
        } else {
          verdict = rejected('no-active-fold', 'There is no active fold to unfold.');
        }
        break;
    }
    if (verdict && verdict.status !== 'accepted') resistance(verdict);
    const feedback: TactileFeedback = {motor: position, proximity: mode === 'trace' ? surface.proximity : gestures.snapObservation().proximity,
      ...(surface.landmark && {landmark: surface.landmark}), contact: surface.contact, snapped: lock !== undefined, events, validation: verdict};
    const observed = opening ? {...feedback, opening} : feedback;
    if (!previewing && logLimit && !truncated) {
      if (entries.length >= logLimit || loggedEvents + events.length > MAX_LOG_EVENTS) truncated = true;
      else {
        entries.push(structuredClone({command: action, feedback: observed}));
        loggedEvents += events.length;
      }
    }
    // The controller must not be able to mutate the motor position or feedback retained by the session.
    return structuredClone(observed);
  }

  if (options.checkpoint) {
    const saved = options.checkpoint;
    checkPosition(saved.motor);
    position = structuredClone(saved.motor);
    mode = saved.mode;
    if (mode === 'trace') trace(position);
    if (mode === 'drag') {
      if (!saved.grip) throw new Error('Missing active tactile grip.');
      checkPosition(saved.grip.at);
      grippedAt = structuredClone(saved.grip.at);
      gestures.restoreGrip(input(grippedAt), saved.grip.state);
    }
    ({draft, issue, lock, verdict} = saved);
    if (resistanceEnabled && !mode && saved.tension !== undefined &&
        saved.tension === activeFoldAttempts(experiment).at(-1) && canUnfold(experiment)) tension = saved.tension;
  }

  const hand: TactileHand = {
    beginDrag: at => command({kind: 'drag', at: {x: at.x, y: at.y}}),
    beginTrace: at => command({kind: 'trace', at: {x: at.x, y: at.y}}),
    move: at => command({kind: 'move', at: {x: at.x, y: at.y}}),
    release: () => command({kind: 'release'}),
    mark: () => command({kind: 'mark'}),
    flip: () => command({kind: 'flip'}),
    unfold: () => command({kind: 'unfold'}),
  };
  /** Browser-only branch state. It never enters the physical checkpoint or the motor journal. */
  function previewCheckpoint() {
    const restoreGrip = gestures.previewCheckpoint();
    const saved = {experiment, position, mode, grippedAt, surface, lock, draft, issue, interpretedDraft,
      interpretations, verdict, events, tension};
    return () => {
      restoreGrip();
      ({experiment, position, mode, grippedAt, surface, lock, draft, issue, interpretedDraft,
        interpretations, verdict, events, tension} = saved);
    };
  }

  return {
    hand,
    noOpReason,
    mode: () => mode,
    underTension: () => tension !== undefined,
    relaxOpening() {
      const wasTense = tension !== undefined;
      tension = undefined;
      return wasTense;
    },
    checkpoint(): TactileCheckpoint {
      const state = gestures.gripState();
      return structuredClone({motor: position, mode, ...(state && grippedAt && {grip: {at: grippedAt, state}}),
        draft, issue, lock, verdict, ...(tension !== undefined && {tension})});
    },
    experiment: () => experiment,
    grips: () => ({corners: gestures.corners(), lines: gestures.grabLines().map(({line}) => line)}),
    /** Presentation uses the same interpretation as the physical grip. */
    presentation() {
      const options = draft ? currentInterpretations(draft) : [];
      const accepted = draft && uniqueAccepted(draft, options);
      return {experiment, motor: position, handMode: mode === 'drag' ? 'dragging' : mode === 'trace' ? 'tracing' : 'idle',
        draft: accepted?.draft ?? draft, endpoint: accepted?.result.state, selection: gestures.selection(), issue,
        intersection: mode === 'trace' ? surface.intersection : undefined,
        contact: mode === 'trace' ? surface.contact : undefined,
        contactPoint: mode === 'trace' ? surface.position : undefined,
        snapped: lock !== undefined, ...(tension !== undefined && {underTension: true}),
        validation: verdict ?? (draft && (accepted?.result.validation ?? draftVerdict(options[0]?.result.validation)))};
    },
    preview<T>(inspect: () => T): T {
      const restore = previewCheckpoint();
      const wasPreviewing = previewing;
      previewing = true;
      try { return inspect(); }
      finally {
        restore();
        previewing = wasPreviewing;
      }
    },
    previewCheckpoint,
    // Host-only. The gesture model represents an accepted preview as a flat endpoint.
    appearance() {
      const grip = gestures.tracking();
      if (mode !== 'drag' || (!draft && (!grip?.moved || grip.tapOnly))) return experiment.final;
      return draft && uniqueAccepted(draft, currentInterpretations(draft))?.result.state;
    },
    trajectory: (): TactileTrajectory | undefined => logLimit
      ? structuredClone({version, pixelsPerUnit, entries, truncated, ...mechanical})
      : undefined,
  };
}

/** Replay motor inputs from a log's starting experiment. Saved sensations are never authoritative. */
export function replayTactileTrajectory(initial: Experiment, trajectory: TactileTrajectory) {
  if ((trajectory.version !== 1 && trajectory.version !== 2 && trajectory.version !== 3) || trajectory.entries.length > MAX_LOG_ENTRIES) {
    throw new Error('Unsupported tactile trajectory.');
  }
  const session = createTactileSession(initial, {pixelsPerUnit: trajectory.pixelsPerUnit, sensoryVersion: trajectory.version,
    ...recordedMechanics(trajectory, LEGACY_MECHANICS_VERSION)});
  const feedback = trajectory.entries.map(({command}) => executeTactileCommand(session.hand, command));
  return {experiment: session.experiment(), feedback};
}
