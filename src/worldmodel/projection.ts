import {paperHandMode, type DecisionReadings, type Episode, type MotorReading, type PaperHand} from '../clydie/episode';
import type {Action, Point, View} from '../clydie/protocol';

// Version the experiment's wire format independently of the tactile engine.
export const version = 1;
export type MotorAction = Action & {
  action: Exclude<Action['action'], 'stop'>;
};
export type Observation = {motor: Point; handMode: View['handMode']; readings: MotorReading[]};
export type Transition = {decision: number; action: MotorAction; next: Observation};

export function initialObservation(origin?: PaperHand): Observation {
  if (origin) return {motor: origin.checkpoint.motor, handMode: paperHandMode(origin.checkpoint),
    readings: origin.last ? [origin.last] : []};
  return {motor: {x: 0, y: 0}, handMode: 'idle', readings: []};
}

export function executed({decisionIndex, action, readings, complete}: DecisionReadings): Transition | undefined {
  if (!complete || action.action === 'stop') return;
  const last = readings.at(-1);
  if (!last) return;
  return {decision: decisionIndex, action: action as MotorAction, next: {
    motor: last.sense.motor, handMode: last.handMode, readings,
  }};
}

export function experience(episode: Episode, id: string, seed: number, transitions: Transition[]) {
  // A bad request breaks the sequence. Collection policies are expected to succeed.
  if (transitions.some((step, index) =>
    step.decision !== index || step.next.readings.length !== episode.decisions[index]?.motorCount)) {
    throw new Error('Cannot collect noncontiguous decisions from this episode.');
  }
  return {id, seed, initial: initialObservation(episode.material?.origin), transitions};
}
