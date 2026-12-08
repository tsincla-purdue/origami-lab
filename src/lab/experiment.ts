import { EPS, applyToLine, distance, type Vec } from '../../vendor/origamio/src/geometry';
import {
  ENGINE_REVISION, NUMERICS, apply, canReverseFold, deepFreeze, foldMotion, initialState, reverseFold, turnPaper,
  withMaterialMarks, type Move, type PaperState, type Validation,
} from './engine';
import { paperTransform } from './paper-pose';
import { materialIntersections, materialLine, segmentIntersection, type IntersectionSources } from './material-points';
import { DEFAULT_PAPER_STYLE, isPaperStyle, type PaperStyle } from './paper-style';
import { inspectGeometry, type CapturedGeometry, type GeometryCheckOptions, type GeometryReport } from './proof-geometry';

interface GeometryDiagnostic {
  readonly code: 'inconsistent-capture';
  readonly kind: string;
  readonly reason: string;
}

export type Attempt = {
  readonly validation: Validation;
  readonly state: PaperState;
} & ({
  readonly operation?: never;
  readonly move: Move;
  readonly geometryDiagnostic?: GeometryDiagnostic;
  /** Preserve a historical clearance decision while later attempts use the current validator. */
  readonly validatorVersion?: 1;
} | {
  readonly operation: 'unfold';
  readonly move: { readonly foldAttempt: number; readonly label: 'Unfold' };
  readonly validatorVersion?: never;
} | {
  readonly operation: 'flip';
  readonly move: { readonly axisX: number; readonly label: 'Flip over' };
  readonly validatorVersion?: never;
} | {
  readonly operation: 'mark';
  readonly move: { readonly point: Vec; readonly label: 'Mark point'; readonly sources?: IntersectionSources };
  readonly validatorVersion?: never;
} | {
  readonly operation: 'remove-mark';
  readonly move: { readonly markAttempt: number; readonly label: 'Remove mark' };
  readonly validatorVersion?: never;
});

type FoldAttempt = Extract<Attempt, {operation?: never}>;

export interface Experiment {
  readonly format: 'origami-lab';
  readonly version: 1;
  readonly engine: { readonly name: 'Origamio'; readonly revision: string };
  readonly numerics: typeof NUMERICS;
  readonly appearance: { readonly paperStyle: PaperStyle };
  readonly initial: PaperState;
  readonly attempts: readonly Attempt[];
  readonly historyLimit?: 4096;
  readonly final: PaperState;
}

const MAX_ATTEMPTS = 256;
const PERSISTENT_HISTORY_LIMIT = 4096;
export const MAX_EXPERIMENT_LENGTH = 32_000_000;

export function createExperiment(paperStyle: PaperStyle = DEFAULT_PAPER_STYLE, persistent = false): Experiment {
  const state = initialState();
  return deepFreeze({
    format: 'origami-lab',
    version: 1,
    engine: { name: 'Origamio', revision: ENGINE_REVISION },
    numerics: NUMERICS,
    appearance: { paperStyle },
    initial: state,
    attempts: [],
    final: state,
    ...(persistent && {historyLimit: PERSISTENT_HISTORY_LIMIT}),
  });
}

export function setPaperStyle(experiment: Experiment, paperStyle: PaperStyle): Experiment {
  return deepFreeze({ ...experiment, appearance: { paperStyle } });
}

/** Record an attempted action. Only an accepted action changes the paper. */
export function recordMove(experiment: Experiment, move: Move): Experiment {
  const next = appendAttempt(experiment, foldAttempt(experiment, move));
  if (move.geometry !== undefined) requireGeometry(inspectGeometry(next).at(-1)!, next.attempts.length);
  return next;
}

/** Keep the physical result and check captured evidence before recording it as a claim. */
export function recordGestureMove(experiment: Experiment, move: Move, capture: CapturedGeometry | undefined): Experiment {
  if (!capture) return recordMove(experiment, move);
  const geometry = capture.kind === 'freehand' ? {version: 1 as const, ...capture}
    : {version: 1 as const, ...capture, projection: {axis: move.line, side: move.side}};
  const attempt = foldAttempt(experiment, {...move, geometry});
  const next = appendAttempt(experiment, attempt);
  const report = inspectGeometry(next).at(-1)!;
  if (report.status !== 'invalid') return next;

  const {geometry: _withheld, ...physical} = attempt.move;
  return appendAttempt(experiment, {...attempt, move: physical, geometryDiagnostic: {
    code: 'inconsistent-capture', kind: typeof capture.kind === 'string' ? capture.kind : 'unknown',
    reason: report.detail,
  }});
}

function requireGeometry(report: GeometryReport, attempt: number) {
  if (report.status === 'invalid') {
    throw new Error(`Geometric evidence at attempt ${attempt}: ${report.detail}`);
  }
}

function requireHistorySpace(experiment: Experiment) {
  const limit = experiment.historyLimit ?? MAX_ATTEMPTS;
  if (!canFlip(experiment)) {
    throw new Error(`An experiment can contain up to ${limit} attempts.`);
  }
}

function foldAttempt(experiment: Experiment, move: Move, validatorVersion?: 1): FoldAttempt {
  requireHistorySpace(experiment);
  const snapshot = deepFreeze(JSON.parse(JSON.stringify(move)) as Move);
  const result = apply(experiment.final, snapshot, validatorVersion);
  const retainsClearance = validatorVersion === 1 && result.validation.code === 'hinge-cover';
  return { move: snapshot, ...result, ...(retainsClearance && {validatorVersion}) };
}

function appendAttempt(experiment: Experiment, attempt: Attempt): Experiment {
  return deepFreeze({ ...experiment, attempts: [...experiment.attempts, attempt], final: attempt.state });
}

/** Stable, one-based attempt IDs of the currently active folds, earliest first. */
export function activeFoldAttempts(experiment: Experiment): readonly number[] {
  const active: number[] = [];
  for (const [index, attempt] of experiment.attempts.entries()) {
    if (attempt.validation.status !== 'accepted') continue;
    if (!attempt.operation) active.push(index + 1);
    else if (attempt.operation === 'unfold' && active.at(-1) === attempt.move.foldAttempt) active.pop();
  }
  return active;
}

function unfoldSource(experiment: Experiment) {
  const foldAttempt = activeFoldAttempts(experiment).at(-1);
  if (foldAttempt === undefined) return;
  const source = stateAt(experiment, foldAttempt - 1);
  const folded = stateAt(experiment, foldAttempt);
  if (canReverseFold(experiment.final, source, folded)) return {foldAttempt, source, folded};
}

export function canUnfold(experiment: Experiment): boolean {
  return canFlip(experiment) && unfoldSource(experiment) !== undefined;
}

/** A prior flap can be recognized only while the entire moved packet still has its folded material geometry. */
export function openingMotions(experiment: Experiment) {
  const current = new Map(experiment.final.facets.map(facet => [facet.id, facet]));
  const pose = paperTransform(experiment.final.pose);
  return [...activeFoldAttempts(experiment)].reverse().flatMap(foldAttempt => {
    const folded = stateAt(experiment, foldAttempt);
    const motion = foldMotion(folded);
    if (!motion) return [];
    const moved = folded.facets.filter(facet => motion.packet.facetIds.includes(facet.id));
    if (!moved.every(facet => {
      const now = current.get(facet.id);
      return now?.poly === facet.poly && now.transform === facet.transform;
    })) return [];
    return [{foldAttempt, packet: motion.packet, line: applyToLine(pose, motion.line)}];
  });
}

const unfoldedValidation = deepFreeze({
  status: 'accepted', code: 'unfold', reason: 'Reversed the last fold and retained its material creases.',
} satisfies Validation);

/** The same reversal and retained material annotations power previews and recorded openings. */
export function previewUnfold(experiment: Experiment, foldAttempt: number): {state: PaperState; validation: Validation} {
  if (!canFlip(experiment)) return {state: experiment.final, validation: {
    status: 'unverified', code: 'history-limit', reason: 'The experiment has reached its history limit.',
  }};
  const plan = unfoldSource(experiment);
  const state = plan?.foldAttempt === foldAttempt ? reverseFold(experiment.final, plan.source, plan.folded) : undefined;
  return state ? {state, validation: unfoldedValidation} : {state: experiment.final, validation: {
    status: 'unverified', code: 'unfold-order', reason: 'Only the latest active fold can be opened by a verified reversal.',
  }};
}

export function recordUnfold(experiment: Experiment, expectedFold?: number): Experiment {
  requireHistorySpace(experiment);
  const plan = unfoldSource(experiment);
  if (expectedFold !== undefined && plan?.foldAttempt !== expectedFold) throw new Error('The grabbed fold can no longer be opened.');
  const state = plan && reverseFold(experiment.final, plan.source, plan.folded);
  if (!state || !plan) throw new Error('The latest state is not the result of a reversible fold.');
  return appendAttempt(experiment, {
    operation: 'unfold', move: { foldAttempt: plan.foldAttempt, label: 'Unfold' }, state,
    validation: unfoldedValidation,
  });
}

export function canFlip(experiment: Experiment): boolean {
  return experiment.attempts.length < (experiment.historyLimit ?? MAX_ATTEMPTS);
}

export function recordFlip(experiment: Experiment): Experiment {
  requireHistorySpace(experiment);
  const {state, axisX} = turnPaper(experiment.final);
  return appendAttempt(experiment, {
    operation: 'flip', move: {axisX, label: 'Flip over'}, state,
    validation: {status: 'accepted', code: 'flip', reason: 'Turned the entire sheet over around its vertical center.'},
  });
}

export function recordMark(experiment: Experiment, point: Vec, sources?: IntersectionSources): Experiment {
  const next = appendMark(experiment, point, sources);
  if (sources !== undefined) requireGeometry(inspectGeometry(next).at(-1)!, next.attempts.length);
  return next;
}

function appendMark(experiment: Experiment, point: Vec, sources?: IntersectionSources): Experiment {
  requireHistorySpace(experiment);
  const current = experiment.final;
  let exact: Vec | undefined;
  if (sources !== undefined) {
    if (!Array.isArray(sources) || sources.length !== 2 ||
        !sources.some(id => id && typeof id === 'object' && 'crease' in id)) {
      throw new Error('A mark needs two material lines including a crease.');
    }
    const [first, second] = sources.map(id => materialLine(current, id));
    exact = first && second ? segmentIntersection(first, second) : undefined;
    if (!exact || !(distance(point, exact) <= EPS)) throw new Error('The mark does not match its selected material lines.');
  } else [exact] = materialIntersections(current, point, EPS);
  if (!exact) throw new Error('Choose a crease intersection on the original sheet.');
  const marks = current.marks ?? [];
  if (marks.some(({point}) => distance(point, exact) <= EPS)) {
    throw new Error('This material point is already marked.');
  }
  const state = withMaterialMarks(current, [...marks, {id: experiment.attempts.length + 1, point: exact}]);
  return appendAttempt(experiment, {
    operation: 'mark', move: {point: exact, label: 'Mark point', ...(sources && {sources})}, state,
    validation: {status: 'accepted', code: 'mark-point', reason: 'Marked an exact intersection on the material sheet.'},
  });
}

export function recordRemoveMark(experiment: Experiment, markAttempt: number): Experiment {
  requireHistorySpace(experiment);
  const current = experiment.final;
  const marks = current.marks ?? [];
  const remaining = marks.filter(({id}) => id !== markAttempt);
  if (remaining.length === marks.length) throw new Error('Choose an existing mark to remove.');
  return appendAttempt(experiment, {
    operation: 'remove-mark', move: {markAttempt, label: 'Remove mark'}, state: withMaterialMarks(current, remaining),
    validation: {status: 'accepted', code: 'remove-mark', reason: 'Removed the selected material mark.'},
  });
}

export function undoMove(experiment: Experiment): Experiment {
  if (!experiment.attempts.length) return experiment;
  const attempts = experiment.attempts.slice(0, -1);
  return deepFreeze({ ...experiment, attempts, final: stateAt(experiment, attempts.length) });
}

export function stateAt(experiment: Experiment, cursor: number): PaperState {
  if (!Number.isInteger(cursor) || cursor < 0 || cursor > experiment.attempts.length) {
    throw new RangeError('History position is out of range.');
  }
  return cursor === 0 ? experiment.initial : experiment.attempts[cursor - 1].state;
}

export type CompactExperiment = Omit<Experiment, 'attempts'> & {
  readonly compactHistory: number;
  readonly attempts: readonly (Omit<Attempt, 'state'> | Attempt)[];
};
export type ExperimentRecord = Experiment | CompactExperiment;

/** Replay reconstructs intermediate states from the original ordered material operations. */
export function compactExperiment(experiment: Experiment, prefix = experiment.attempts.length): CompactExperiment {
  return {...experiment, compactHistory: prefix, attempts: experiment.attempts.map((attempt, index) => {
    if (index >= prefix) return attempt;
    const {state, ...recipe} = attempt;
    return recipe;
  })};
}

export function serializeExperiment(experiment: Experiment): string {
  return JSON.stringify(experiment, null, 2);
}

/** Compare supplied JSON to known data, independent of object key order. */
function matches(expected: unknown, supplied: unknown): boolean {
  if (expected === supplied) return true;
  if (Array.isArray(expected)) {
    return Array.isArray(supplied) && expected.length === supplied.length &&
      expected.every((value, i) => matches(value, supplied[i]));
  }
  if (!expected || typeof expected !== 'object' || !supplied ||
      typeof supplied !== 'object' || Array.isArray(supplied)) return false;
  const entries = Object.entries(expected);
  const object = supplied as Record<string, unknown>;
  return entries.length === Object.keys(object).length &&
    entries.every(([key, value]) => Object.hasOwn(object, key) && matches(value, object[key]));
}

function validDiagnostic(value: unknown): value is GeometryDiagnostic {
  if (!value || typeof value !== 'object' || Array.isArray(value) || Object.keys(value).length !== 3) return false;
  const {code, kind, reason} = value as Partial<GeometryDiagnostic>;
  return code === 'inconsistent-capture' && typeof kind === 'string' && typeof reason === 'string';
}

/** Replay and verify every attempt. Saved snapshots are assertions, never input to the engine. */
export function importExperiment(text: string, proofOptions?: GeometryCheckOptions): Experiment {
  if (text.length > MAX_EXPERIMENT_LENGTH) throw new Error('The experiment file is too large.');
  const file = JSON.parse(text) as Partial<ExperimentRecord> | null;
  if (!file || file.format !== 'origami-lab' || file.version !== 1) {
    throw new Error('Expected an Origami Lab v1 experiment.');
  }
  const compactPrefix = 'compactHistory' in file ? file.compactHistory : 0;
  if (typeof compactPrefix !== 'number' || !Number.isSafeInteger(compactPrefix) ||
      compactPrefix < 0 || compactPrefix > (file.attempts?.length ?? 0)) {
    throw new Error('Invalid compact material history.');
  }
  const paperStyle = file.appearance === undefined ? DEFAULT_PAPER_STYLE : file.appearance?.paperStyle;
  if (!isPaperStyle(paperStyle)) throw new Error('Unknown paper style.');
  if (file.historyLimit !== undefined && file.historyLimit !== PERSISTENT_HISTORY_LIMIT) {
    throw new Error('Unsupported experiment history limit.');
  }
  let replay = createExperiment(paperStyle, file.historyLimit !== undefined);
  const legacy = matches({ ...NUMERICS, validatorVersion: 1 }, file.numerics);
  if (!matches(replay.engine, file.engine) || (!legacy && !matches(replay.numerics, file.numerics))) {
    throw new Error('The engine revision or numerical policy differs from this build.');
  }
  if (!matches(replay.initial, file.initial) || !Array.isArray(file.attempts) ||
      file.attempts.length > (replay.historyLimit ?? MAX_ATTEMPTS)) {
    throw new Error('Invalid initial state or attempt history.');
  }
  for (const [index, entry] of file.attempts.entries()) {
    if (!entry || !entry.move || typeof entry.move !== 'object' || Array.isArray(entry.move)) {
      throw new Error(`Invalid move at attempt ${index + 1}.`);
    }
    const diagnostic = 'geometryDiagnostic' in entry ? entry.geometryDiagnostic : undefined;
    if (diagnostic !== undefined &&
        (!validDiagnostic(diagnostic) || entry.operation !== undefined || entry.move.geometry !== undefined)) {
      throw new Error(`Geometric evidence at attempt ${index + 1}: Invalid capture diagnostic.`);
    }
    if (entry.validatorVersion !== undefined &&
        (entry.operation !== undefined || entry.validatorVersion !== 1 || entry.validation?.code !== 'hinge-cover')) {
      throw new Error(`Invalid validator version at attempt ${index + 1}.`);
    }
    if (entry.operation === 'unfold') {
      const plan = !legacy && unfoldSource(replay);
      if (!plan || plan.foldAttempt !== entry.move.foldAttempt) {
        throw new Error(`Invalid unfold source at attempt ${index + 1}.`);
      }
      replay = recordUnfold(replay);
    } else if (entry.operation === 'flip' && !legacy) {
      replay = recordFlip(replay);
    } else if (entry.operation === 'mark' && !legacy) {
      replay = appendMark(replay, entry.move.point, entry.move.sources);
    } else if (entry.operation === 'remove-mark' && !legacy) {
      replay = recordRemoveMark(replay, entry.move.markAttempt);
    } else {
      if (entry.operation !== undefined) throw new Error(`Unknown operation at attempt ${index + 1}.`);
      const attempt = foldAttempt(replay, entry.move, legacy ? 1 : entry.validatorVersion);
      replay = appendAttempt(replay, {...attempt, ...(diagnostic && {geometryDiagnostic: diagnostic})});
    }
    const actual = replay.attempts[index];
    if ((entry.operation && !matches(actual.move, entry.move)) ||
        !matches(actual.validation, entry.validation) ||
        (index < compactPrefix ? 'state' in entry : !('state' in entry) || !matches(actual.state, entry.state))) {
      throw new Error(`Validation or state mismatch at attempt ${index + 1}.`);
    }
  }
  if (!matches(replay.final, file.final)) throw new Error('The saved final state does not match replay.');
  inspectGeometry(replay, proofOptions).forEach((report, index) => requireGeometry(report, index + 1));
  return replay;
}
