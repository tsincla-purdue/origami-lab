import type {Controller, Point, View} from '../clydie/protocol';
import {babblingController, seededDraw} from './controller';
import type {MotorAction, Observation} from './projection';

const clip = (n: number) => Math.max(-1, Math.min(2, n));
const offset = (start: Point, angle: number, length: number): Point => ({
  x: clip(start.x + length * Math.cos(angle)), y: clip(start.y + length * Math.sin(angle)),
});

export function developmentalController(seed: number, decisions: number) {
  const original = babblingController(seed);
  const draw = seededDraw(seed ^ 0x392a18fb);
  const guidedFrom = Math.floor(decisions / 2);
  const features = new Map<string, Point>();
  let index = 0, remaining = 0;
  let latest: Observation | undefined, previous: Observation | undefined, lastAction: string | undefined;
  let direction = 0, moved = false, gain = 0;
  let mode: View['handMode'] = 'idle';
  const anyAngle = () => draw() * 2 * Math.PI;
  const remembered = () => {
    const points = [...features.values()];
    return points.length ? points[Math.floor(draw() * points.length)] : undefined;
  };
  const randomPoint = () => ({x: -1 + 3 * draw(), y: -1 + 3 * draw()});
  const feature = (sense: Observation['readings'][number]['sense'] | undefined) =>
    sense && ((sense.contact && sense.contact !== 'surface') || (sense.landmark?.intensity ?? 0) > .25);

  const controller: Controller = {
    metadata: {type: 'developmental-babbling', policy: 'developmental-bouts-v1', seed, guidedFrom},
    async decide(view, signal) {
      const current = index++;
      if (current < guidedFrom) return original.controller.decide(view, signal);
      const {handMode, motor} = view;
      const sense = latest?.readings.at(-1)?.sense;
      if (mode !== handMode || current === guidedFrom) {
        mode = handMode;
        remaining = handMode === 'dragging' ? 6 + Math.floor(draw() * 13) : 3 + Math.floor(draw() * 12);
      }
      const p = draw();
      let action: MotorAction;
      if (handMode === 'idle') {
        const location = remembered();
        if (location && p < .62) {
          action = {action: 'beginDrag', at: p < .43 ? location : offset(location, anyAngle(), .005 + .017 * draw())};
        } else if (p < .93) {
          action = {action: 'beginTrace', at: location && draw() < .65 ? offset(location, anyAngle(), .04 * draw()) : randomPoint()};
        } else action = {action: p < .968 ? 'flip' : 'unfold'};
      } else if (remaining <= 0 || (handMode === 'dragging' && remaining < 4 && p < .13)) {
        action = {action: 'release'};
      } else if (handMode === 'tracing' && feature(sense) && p < .23) {
        action = {action: 'beginDrag', at: p < .15 ? motor : offset(motor, anyAngle(), .005 + .012 * draw())};
      } else if (handMode === 'tracing' && p > .985) {
        action = {action: 'mark'};
      } else {
        remaining--;
        const near = (sense?.proximity ?? 0) > .02 || feature(sense);
        let angle = anyAngle();
        if (moved && p < .66) {
          const reverse = gain < -1e-6 ? draw() < .64 : draw() < .19;
          angle = direction + (reverse ? Math.PI : 0) + (draw() - .5) * (gain > 0 ? 1.1 : 2.5);
        }
        const scale = draw();
        const length = scale < (near ? .52 : .18) ? .005 + .01 * draw()
          : scale < (near ? .80 : .4) ? .015 + .035 * draw()
          : scale < .92 ? .05 + .15 * draw() : .2 + .55 * draw();
        const revisit = (p > (handMode === 'dragging' ? .79 : .92)) ? remembered() : undefined;
        const reverseTo = sense?.snapped && p > .36 && p < .53 && lastAction === 'move' ? previous?.motor : undefined;
        const destination = reverseTo ?? (revisit ? offset(revisit, anyAngle(), .025 * draw()) : offset(motor, angle, length));
        action = {action: 'move', at: destination};
      }
      lastAction = action.action;
      return {raw: JSON.stringify(action)};
    },
  };
  return {controller, guidedFrom, observe(observation: Observation) {
    original.observe(observation);
    for (const {sense} of observation.readings) {
      if (!feature(sense)) continue;
      const key = `${Math.round(sense.motor.x / .012)},${Math.round(sense.motor.y / .012)}`;
      if (!features.has(key) && features.size >= 256) features.delete(features.keys().next().value!);
      features.set(key, sense.motor);
    }
    const old = latest?.readings.at(-1)?.sense;
    const prior = latest?.motor ?? {x: 0, y: 0};
    const dx = observation.motor.x - prior.x, dy = observation.motor.y - prior.y;
    moved = Math.hypot(dx, dy) > 1e-6 && latest?.handMode === observation.handMode;
    if (moved) direction = Math.atan2(dy, dx);
    gain = old && moved ? observation.readings.at(-1)!.sense.proximity - old.proximity : 0;
    previous = latest;
    latest = observation;
  }};
}
