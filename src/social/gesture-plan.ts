import type {Action, Point} from '../clydie/protocol';

export const MAX_GESTURE_COMMANDS = 32;
export const MAX_POINTER_SAMPLES = 128;

type Positioned = Extract<Action, {at: Point}>;
type Primitive = Positioned | {action: Exclude<Exclude<Action, Positioned>['action'], 'stop'>};
type AsGesture<A> = A extends Primitive ? Omit<A, 'action'> & {kind: A['action']} : never;
export type PilotGesture = AsGesture<Primitive> | {kind: 'drag' | 'trace'; points: readonly Point[]} | {kind: 'markAt'; at: Point};

/** Both the browser trial and the host's checked input use the Stage 2.7 sampling rule. */
export function gestureActions(gesture: PilotGesture): Primitive[] {
  if (gesture.kind === 'markAt') return [{action: 'beginTrace', at: gesture.at}, {action: 'mark'}];
  if (!('points' in gesture)) {
    return 'at' in gesture ? [{action: gesture.kind, at: gesture.at}] : [{action: gesture.kind}];
  }
  const points = gesture.points.filter((p, i, all) => i === 0 || p.x !== all[i - 1].x || p.y !== all[i - 1].y);
  const keep = Math.min(MAX_GESTURE_COMMANDS - 1, points.length);
  const kept = Array.from({length: keep}, (_, i) => points[keep === 1 ? 0 : Math.floor(i * (points.length - 1) / (keep - 1))]);
  return [{action: gesture.kind === 'drag' ? 'beginDrag' : 'beginTrace', at: kept[0]},
    ...kept.slice(1).map(at => ({action: 'move', at}) as const), {action: 'release'}];
}
