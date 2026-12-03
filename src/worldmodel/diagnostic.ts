import type {Controller, Point} from '../clydie/protocol';
import {seededDraw} from './controller';
import type {MotorAction} from './projection';

// Evaluation trajectories begin on the known blank sheet. Training and play never call this controller.
export function diagnosticController(seed: number, decisions: number): Controller {
  const draw = seededDraw(seed);
  let index = 0;
  const rotation = Math.floor(draw() * 4);
  const point = (x: number, y: number): Point => [
    {x, y}, {x: 1-y, y: x}, {x: 1-x, y: 1-y}, {x: y, y: 1-x},
  ][rotation];
  const at = (action: 'beginTrace' | 'beginDrag' | 'move', x: number, y: number): MotorAction => ({action, at: point(x, y)});
  const y = .25 + .4 * draw();
  const jitter = .002 * draw();
  const cornerFirst = draw() < .5 ? 1 : 0;
  const gripPath = [
    at('beginDrag', cornerFirst, 0),
    ...[.2, .10, .043, .02, .024, .029, .026, .06, .11, .035, .02].map(distance =>
      at('move', cornerFirst ? distance : 1-distance, .006 + jitter)),
    {action: 'release'}, {action: 'unfold'},
  ];
  const script = [
    at('beginTrace', -.035, y),
    ...[-.02, -.008, .003, .012, .025, .045, .025, .012, .003, -.01].map(x => at('move', x, y)),
    at('beginTrace', .05, .04),
    ...[.035, .024, .016, .008, .002, .012, .03, .05].map(x => at('move', x, x / 2)),
    {action: 'release'}, at('beginDrag', .43, .48), at('move', .51, .54),
    ...gripPath,
    at('beginTrace', .5, .015), at('move', .515, .015), at('move', .535, .015),
    {action: 'mark'}, {action: 'flip'}, at('beginTrace', .5, .015), at('move', .475, .015), {action: 'release'},
  ];
  if (decisions < script.length) throw new Error(`Diagnostic episodes require at least ${script.length} decisions.`);
  return {metadata: {type: 'diagnostic', policy: 'instrumented-sensory-encounters-v1', seed},
    async decide() { return {raw: JSON.stringify(script[index++ % script.length])}; }};
}
