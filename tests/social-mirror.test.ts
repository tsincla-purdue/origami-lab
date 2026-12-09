import {expect, it} from 'vitest';
import {createExperiment, createTactileSession} from '../src/lab';
import {path} from '../src/clydie/episode';
import {executeTactileCommand} from '../src/lab/tactile';
import {gestureActions, type PilotGesture} from '../src/social/gesture-plan';
import {createMotorMirror, sameScene} from '../src/social/mirror';

const config = {step: .01, pixelsPerUnit: 400, sensoryVersion: 3 as const};
const initial = createExperiment();
const newMirror = () => createMotorMirror({offset: 0, end: 0, next: 0, entries: [],
  episode: 'test', revision: '0', initial, ...config});

it('previews the same resampled tactile commands, snaps and final material as the host', () => {
  const points = Array.from({length: 97}, (_, i) => ({x: 1 - .993 * i / 96, y: .005 * i / 96}));
  const gesture: PilotGesture = {kind: 'drag', points};
  expect(gestureActions(gesture)).toHaveLength(32);
  const mirror = newMirror();
  const forecast = mirror.trial(gesture);
  expect(mirror.view().handMode).toBe('idle');
  expect(mirror.view().experiment.attempts).toHaveLength(0);
  expect(forecast.view.draft?.snapped?.length).toBeGreaterThan(0);
  expect(forecast.after.validation?.status).toBe('accepted');
  expect(forecast.after.experiment.final.facets).toHaveLength(2);

  const host = createTactileSession(initial, config);
  let motor = {x: 0, y: 0};
  const observed = gestureActions(gesture).flatMap(action => [...path(action, motor, config)].map(command => {
    const feedback = executeTactileCommand(host.hand, command);
    motor = feedback.motor;
    return {command, feedback};
  }));
  expect(sameScene(forecast.entries, observed)).toBe(true);
  expect(host.experiment()).toEqual(forecast.after.experiment);
});

it('reconstructs an active grip and restores it after a trial release', () => {
  const mirror = newMirror();
  const host = createTactileSession(initial, config);
  for (const command of [{kind: 'drag', at: {x: 1, y: 0}}, {kind: 'move', at: {x: .01, y: 0}}] as const) {
    expect(mirror.apply({command, feedback: executeTactileCommand(host.hand, command)})).toBe(true);
  }
  const held = mirror.view();
  expect(held.handMode).toBe('dragging');
  expect(held.draft).toBeDefined();
  const first = mirror.trial({kind: 'release'});
  expect(first.after.validation?.status).toBe('accepted');
  expect(mirror.view()).toEqual(held);
  expect(mirror.trial({kind: 'release'})).toEqual(first);
  const command = {kind: 'release'} as const;
  expect(mirror.apply({command, feedback: executeTactileCommand(host.hand, command)})).toBe(true);
  expect(mirror.view().experiment).toEqual(host.experiment());
});

it('rebinds a checkpointed grip and snap to the continuing paper in a new mirror', () => {
  const host = createTactileSession(createExperiment(undefined, true), config);
  host.hand.beginDrag({x:1,y:0});
  host.hand.move({x:.008,y:.005});
  const origin = {checkpoint:JSON.parse(JSON.stringify(host.checkpoint()))};
  const mirror = createMotorMirror({offset:0, end:0, next:0, entries:[], episode:'continued', revision:'0',
    initial:host.experiment(), origin, ...config});
  expect(mirror.view().handMode).toBe('dragging');
  expect(mirror.view().motor).toEqual({x:.008,y:.005});
  expect(mirror.trial({kind:'release'}).after.validation?.status).toBe('accepted');
  for (const command of [{kind:'move',at:{x:.2,y:.01}}, {kind:'move',at:{x:.008,y:.005}}, {kind:'release'}] as const) {
    expect(mirror.apply({command,feedback:executeTactileCommand(host.hand,command)})).toBe(true);
  }
  expect(mirror.view().experiment).toEqual(host.experiment());
  expect(mirror.view().experiment.final.facets).toHaveLength(2);
});

it('keeps incremental previews exact when the pointer sampler changes earlier actions', () => {
  const mirror = newMirror();
  const draw = mirror.startPreview();
  const initial = mirror.view();
  const points = Array.from({length:96}, (_, i) => ({x:1 - .99 * i / 95,y:.006 * Math.sin(i / 5)}));
  for (const limit of [2, 18, 30, 31, 32, 33, 48, 31, 96]) {
    const gesture = {kind:'drag', points:points.slice(0, limit)} as const;
    const held = draw(gesture);
    const canonical = mirror.trial(gesture);
    expect(held.view).toEqual(canonical.view);
    expect(held.feedback).toEqual(canonical.entries.at(-2)?.feedback);
    expect(mirror.view()).toEqual(initial);
    expect(mirror.cursor()).toBe(0);
  }
});
