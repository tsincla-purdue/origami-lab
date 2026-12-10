import {path, type SharedScene} from '../clydie/episode';
import {createTactileSession, executeTactileCommand} from '../lab/tactile';
import {importExperiment} from '../lab/experiment';
import {LEGACY_MECHANICS_VERSION, recordedMechanics} from '../lab/mechanics';
import {gestureActions, type PilotGesture} from './gesture-plan';

export type MotorEntry = SharedScene['entries'][number];
export type ScenePage = Pick<SharedScene, 'entries' | 'end'> & {
  episode: string; revision: string; offset: number; next: number;
} & Partial<Pick<SharedScene, 'initial' | 'origin' | 'pixelsPerUnit' | 'sensoryVersion' | 'step' | 'material' |
  'mechanics' | 'mechanicsVersion' | 'openingRelaxations'>> & {
  motor?: MotorEntry['feedback']['motor']; handMode?: string; underTension?: boolean;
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

export type TactilePreview = {view: TactileView; feedback?: MotorEntry['feedback'];
  verdict?: MotorEntry['feedback']['validation']; message: string; stroke: readonly MotorEntry['feedback']['motor'][]};

/** Compile every prefix with the same sampling rule as submission. */
function previewActions(gesture: PilotGesture) {
  const actions = gestureActions(gesture);
  if ('points' in gesture || gesture.kind === 'markAt') actions.pop();
  return actions;
}

type PreviewAction = ReturnType<typeof previewActions>[number];

function sameAction(a: PreviewAction, b: PreviewAction) {
  return a.action === b.action && (!('at' in a) || 'at' in b && a.at.x === b.at.x && a.at.y === b.at.y);
}

export function createMotorMirror(page: ScenePage) {
  const {initial, origin, step, pixelsPerUnit, sensoryVersion} = page;
  if (page.offset !== 0 || !initial || !step || !pixelsPerUnit || !sensoryVersion) throw new Error('Missing sheet origin.');
  const session = createTactileSession(importExperiment(JSON.stringify(initial)), {pixelsPerUnit, sensoryVersion,
    ...recordedMechanics(page, LEGACY_MECHANICS_VERSION), checkpoint:origin?.checkpoint});
  let cursor = 0;
  let motor = origin?.checkpoint.motor ?? {x: 0, y: 0};
  let last: MotorEntry | undefined;
  return {
    view: session.presentation,
    experiment: session.experiment,
    grips: session.grips,
    cursor: () => cursor,
    last: () => last,
    relaxOpening: session.relaxOpening,
    apply(entry: MotorEntry) {
      const observed = executeTactileCommand(session.hand, entry.command);
      motor = observed.motor;
      last = entry;
      cursor++;
      return sameScene(observed, entry.feedback);
    },
    startPreview() {
      const startCursor = cursor;
      type Prefix = {action: PreviewAction; restore: ReturnType<typeof session.previewCheckpoint>;
        feedback: MotorEntry['feedback']; verdict?: TactilePreview['verdict']; message: string; stroke: TactilePreview['stroke']};
      const prefix: Prefix[] = [];
      return (gesture: PilotGesture): TactilePreview => {
        if (cursor !== startCursor) throw new Error('The preview belongs to an earlier motor revision.');
        const actions = previewActions(gesture);
        let reuse = 0;
        while (reuse < prefix.length && reuse < actions.length && sameAction(prefix[reuse].action, actions[reuse])) reuse++;
        prefix.length = reuse;
        return session.preview(() => {
          const prior = prefix.at(-1);
          prior?.restore();
          let at = prior?.feedback.motor ?? motor;
          let feedback = prior?.feedback;
          let verdict = prior?.verdict;
          let message = prior?.message ?? '';
          let stroke = prior?.stroke ?? [];
          for (const action of actions.slice(reuse)) {
            for (const command of path(action, at, {step, pixelsPerUnit})) {
              feedback = executeTactileCommand(session.hand, command);
              at = feedback.motor;
              const entry = {command, feedback};
              stroke = tracePoint(entry, stroke);
              message = motorMessage([entry]) || message;
              if (command.kind === 'drag' || feedback.validation) verdict = feedback.validation;
            }
            if (feedback) prefix.push({action, restore:session.previewCheckpoint(), feedback, verdict, message, stroke});
          }
          return {view:session.presentation(), feedback, verdict, message, stroke};
        });
      };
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
