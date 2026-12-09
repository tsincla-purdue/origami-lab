import {path, type SharedScene} from '../clydie/episode';
import {createTactileSession, executeTactileCommand} from '../lab/tactile';
import {importExperiment} from '../lab/experiment';
import {gestureActions, type PilotGesture} from './gesture-plan';

export type MotorEntry = SharedScene['entries'][number];
export type ScenePage = Pick<SharedScene, 'entries' | 'end'> & {
  episode: string; revision: string; offset: number; next: number;
} & Partial<Pick<SharedScene, 'initial' | 'origin' | 'pixelsPerUnit' | 'sensoryVersion' | 'step' | 'material'>> & {
  motor?: MotorEntry['feedback']['motor']; handMode?: string;
};

/** Transport omits undefined properties. Allow rounding differences across JS engines. */
export function sameScene(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b) <= 1e-9;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object' || Array.isArray(a) !== Array.isArray(b)) return false;
  const left = Object.entries(a).filter(([, value]) => value !== undefined);
  return left.length === Object.values(b).filter(value => value !== undefined).length &&
    left.every(([key, value]) => Object.hasOwn(b, key) && sameScene(value, (b as Record<string, unknown>)[key]));
}

export type TactileView = ReturnType<ReturnType<typeof createTactileSession>['presentation']>;

export function createMotorMirror(page: ScenePage) {
  const {initial, origin, step, pixelsPerUnit, sensoryVersion} = page;
  if (page.offset !== 0 || !initial || !step || !pixelsPerUnit || !sensoryVersion) throw new Error('Missing sheet origin.');
  const session = createTactileSession(importExperiment(JSON.stringify(initial)), {pixelsPerUnit, sensoryVersion, checkpoint:origin?.checkpoint});
  let cursor = 0;
  let motor = origin?.checkpoint.motor ?? {x: 0, y: 0};
  let last: MotorEntry | undefined;
  return {
    view: session.presentation,
    grips: session.grips,
    cursor: () => cursor,
    last: () => last,
    apply(entry: MotorEntry) {
      const observed = executeTactileCommand(session.hand, entry.command);
      motor = observed.motor;
      last = entry;
      cursor++;
      return sameScene(observed, entry.feedback);
    },
    trial(gesture: PilotGesture) {
      return session.preview(() => {
        let at = motor;
        let view = session.presentation();
        const entries: MotorEntry[] = [];
        for (const action of gestureActions(gesture)) {
          if (action.action === 'release') view = session.presentation();
          for (const command of path(action, at, {step, pixelsPerUnit})) {
            const feedback = executeTactileCommand(session.hand, command);
            entries.push({command, feedback});
            at = feedback.motor;
          }
        }
        const after = session.presentation();
        if (entries.at(-1)?.command.kind !== 'release') view = after;
        return {entries, view, after};
      });
    },
  };
}

export type MotorMirror = ReturnType<typeof createMotorMirror>;
export type MotorTrial = ReturnType<MotorMirror['trial']>;

/** Keep contact, snap, grip and validation changes visible even when several moves share a frame. */
export function salient(entry: MotorEntry) {
  return entry.command.kind !== 'move' || entry.feedback.events.length > 0 || entry.feedback.validation !== undefined;
}

export function motorMessage(entries: readonly MotorEntry[]) {
  let outcome = '';
  let snap = '';
  for (const {command, feedback} of entries) {
    for (const event of feedback.events) {
      if (event.kind === 'snap-acquired') snap = `Snapped to ${event.constraint === 'opening' ? 'the fold hinge' : `a ${event.constraint}`}.`;
      if (event.kind === 'snap-lost' && command.kind === 'move') snap = 'Snap released.';
      if (event.kind === 'resistance') outcome = event.validation.reason;
    }
    if (feedback.validation) outcome = feedback.validation.status === 'accepted'
      ? `Accepted. ${feedback.validation.reason}` : feedback.validation.reason;
    else if (command.kind === 'drag') outcome = 'Gripped the paper.';
    else if (command.kind === 'trace') outcome = 'Tracing the paper.';
  }
  return [snap, outcome].filter(Boolean).join(' ');
}

export function tracePoint(entry: MotorEntry, previous: readonly MotorEntry['feedback']['motor'][]) {
  const {command, feedback} = entry;
  if (command.kind === 'trace') return [feedback.motor];
  if (command.kind === 'move' && previous.length) return [...previous.slice(-79), feedback.motor];
  if (command.kind === 'mark') return previous;
  return [];
}
