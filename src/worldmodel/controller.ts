import type {Controller, Point} from '../clydie/protocol';
import type {Observation, MotorAction} from './projection';

export function seededDraw(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export function babblingController(seed: number) {
  const draw = seededDraw(seed);
  const felt = new Map<string, Point>();
  let remaining = 0;
  const clip = (n: number) => Math.min(2, Math.max(-1, n));
  const destination = (at: Point) => {
    const mode = draw();
    if (mode < .32 && felt.size) {
      const locations = [...felt.values()];
      return locations[Math.floor(draw() * locations.length)];
    }
    if (mode < .83) {
      const radius = .08 + .55 * draw();
      return {x: clip(at.x + (2 * draw() - 1) * radius), y: clip(at.y + (2 * draw() - 1) * radius)};
    }
    return {x: -1 + 3 * draw(), y: -1 + 3 * draw()};
  };
  const controller: Controller = {
    metadata: {type: 'babbling', policy: 'sensorimotor-bouts-v1', seed},
    async decide({handMode, motor}) {
      let action: MotorAction;
      const p = draw();
      if (handMode !== 'idle') {
        if (remaining > 0 && p < .86) {
          remaining--;
          action = {action: 'move', at: destination(motor)};
        } else action = {action: p > .95 ? 'mark' : 'release'};
      } else if (p < .86) {
        remaining = 2 + Math.floor(draw() * 5);
        action = {action: p < .52 ? 'beginTrace' : 'beginDrag', at: destination(motor)};
      } else action = {action: p < .91 ? 'flip' : p < .97 ? 'unfold' : 'mark'};
      return {raw: JSON.stringify(action)};
    },
  };
  return {controller, observe(observation: Observation) {
    for (const {sense} of observation.readings) {
      if (!sense.contact && sense.proximity === 0) continue;
      const {x, y} = sense.motor;
      const key = `${Math.round(x * 100)},${Math.round(y * 100)}`;
      if (!felt.has(key) && felt.size >= 512) felt.delete(felt.keys().next().value!);
      felt.set(key, {x, y});
    }
  }};
}
