import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {camera, centeredRetina, executed, replayEpisode, retinalFrame, retinalSchedule} from '../.worldmodel-build/index.js';

export const digest = bytes => createHash('sha256').update(bytes).digest('hex');
export const recordBytes = 1 + camera.exposures * (8 + camera.resolution ** 2);
export const retinalSeed = 17;

export function packFrame(frame) {
  const record = Buffer.allocUnsafe(recordBytes);
  record[0] = Number(frame.available);
  frame.offsets.flat().forEach((value, i) => record.writeFloatLE(value, 1 + 4 * i));
  record.set(frame.pixels, 1 + camera.exposures * 8);
  return record;
}

export function visualEpisode(episode, seed, onFrame, onDecision) {
  const outlined = episode.controller?.optics === 'material-edges-v1';
  let index = 0;
  let previousScene;
  const available = {observations: 0, activeDrags: 0, unavailableActiveDrags: 0};
  const sceneChanges = [], transformations = [];
  const verified = replayEpisode(episode, onDecision, (paper, result) => {
    const transition = result && executed(result);
    const frame = retinalFrame(paper, retinalSchedule(seed, index), outlined);
    if (transition?.next.handMode === 'dragging') {
      available.activeDrags++;
      if (!frame.available) available.unavailableActiveDrags++;
    }
    if (frame.available) available.observations++;
    if (transition) {
      const transformed = ['release', 'unfold', 'flip'].includes(transition.action.action) &&
        transition.next.readings.some(({sense}) => sense.outcome === 'accepted');
      transformations.push(transformed);
    }
    const scene = paper && digest(centeredRetina(paper, outlined));
    if (index) sceneChanges.push(scene === undefined || previousScene === undefined ? null : scene !== previousScene);
    previousScene = scene;
    onFrame(frame, index++, transition, scene);
  });
  assert.equal(verified.status, 'verified', 'Retinal capture requires verified motor replay.');
  return {count: index, available, sceneChanges, transformations};
}
