// Host-only adapter. Optical choices never enter the motor protocol or its trajectory.
import {paperHandMode, path, type MotorReading} from '../clydie/episode';
import {object, observe, parseChoice, type Point} from '../clydie/protocol';
import {createExperiment, createTactileSession} from '../lab';
import {MECHANICS_VERSION} from '../lab/mechanics';
import {executeTactileCommand} from '../lab/tactile';
import {initialObservation, type MotorAction, type Observation} from './projection';
import {camera, retinalFrame, retinalSchedule, type RetinalFrame} from './retina';

export const mechanics = {mechanics: 'both', mechanicsVersion: MECHANICS_VERSION} as const;
export const motion = {step: .01, pixelsPerUnit: 400};
export type Switch = 'beginInspect' | 'endInspect';

export function closeCamera({x, y}: Point, scale = 8) {
  if (![1, 2, 4, 8].includes(scale)) throw new RangeError('Unsupported inspection scale');
  const extent = camera.extent / scale;
  return {minX: x - extent / 2, maxY: y + extent / 2, extent, scale};
}

export function opticalChoice(value: unknown): {action: Switch} | MotorAction {
  if (!object(value)) throw new Error('Expected one choice');
  if (value.action === 'beginInspect' || value.action === 'endInspect') {
    if (Object.keys(value).length !== 1) throw new Error('Inspection takes no arguments');
    return {action: value.action};
  }
  const choice = parseChoice(JSON.stringify(value));
  if (choice.action === 'stop' || choice.note) throw new Error('Expected one physical action');
  return choice as MotorAction;
}

export class Inspection {
  readonly session = createTactileSession(createExperiment(undefined, true), {...motion, ...mechanics});
  observation: Observation = initialObservation();
  B = 0;
  M = 0;
  I = 0;
  commands = 0;
  inspecting = false;
  partial = false;
  human = false;
  wide: RetinalFrame;
  local?: RetinalFrame;

  constructor(readonly seed: number, readonly limit = 250, readonly commandLimit = 32768) {
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 2048 ||
        !Number.isSafeInteger(commandLimit) || commandLimit < 1 || commandLimit > 32768) {
      throw new RangeError('Invalid inspection budget');
    }
    this.wide = this.globalFrame();
  }

  private globalFrame() {
    return retinalFrame(this.session.appearance(), retinalSchedule(this.seed, this.M), true);
  }

  get done() {
    return this.partial || this.B >= this.limit || this.commands >= this.commandLimit;
  }

  legal(mandatory = false): Switch | null {
    if (this.done || mandatory || this.human || this.session.underTension() ||
        this.observation.handMode === 'dragging') return null;
    return this.inspecting ? 'endInspect' : 'beginInspect';
  }

  private close(reason: string) {
    const wasOn = this.inspecting;
    this.inspecting = false;
    this.local = undefined;
    return wasOn ? reason : null;
  }

  handoff(human: boolean) {
    if (human === this.human) return null;
    this.human = human;
    this.session.relaxOpening();
    return this.close('handoff');
  }

  // Exposed only to the host and the sealed-trace evaluator.
  sample(scale = 8, replicate = 0) {
    const view = closeCamera(this.observation.motor, scale);
    const offsets = retinalSchedule(this.seed ^ 0x35c105e ^ Math.imul(replicate, 0x9e3779b1), this.B);
    return retinalFrame(this.session.appearance(), offsets, true, view);
  }

  step(value: unknown, mandatory = false) {
    const choice = opticalChoice(value);
    if (this.done || this.human) throw new Error('Autonomous control unavailable');
    let closure: string | null = null;
    const readings: MotorReading[] = [];
    if (choice.action === 'beginInspect' || choice.action === 'endInspect') {
      if (choice.action !== this.legal(mandatory)) throw new Error('Illegal inspection switch');
      if (this.inspecting) closure = this.close('explicit');
      else this.inspecting = true;
      this.I++;
    } else {
      if (choice.action === 'beginDrag') closure = this.close('beginDrag');
      for (const command of path(choice as MotorAction, this.observation.motor, motion)) {
        if (this.commands >= this.commandLimit) {
          this.partial = true;
          this.session.relaxOpening();
          return {closure: this.close('partial'), readings, complete: false};
        }
        const sense = observe(executeTactileCommand(this.session.hand, command), command);
        readings.push({sense, handMode: paperHandMode({mode: this.session.mode()})});
        this.commands++;
      }
      const last = readings.at(-1)!;
      this.observation = {motor: last.sense.motor, handMode: last.handMode, readings};
      if (choice.action === 'release') closure = this.close('release');
      this.M++;
      this.wide = this.globalFrame();
    }
    this.B++;
    if (this.inspecting) this.local = this.sample();
    // runEpisode checks the motor limit before the decision limit, even on a tie.
    // Relax only after the last observation. A clean decision stop keeps the pending pull.
    if (this.commands === this.commandLimit) this.session.relaxOpening();
    return {closure, readings, complete: true};
  }

  boundary() {
    return this.close('sheet');
  }
}
