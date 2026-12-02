import {describe, expect, it} from 'vitest';
import {observe, replayEpisode, runEpisode, type DecisionReadings} from '../src/clydie/episode';
import type {Controller} from '../src/clydie/protocol';
import {executed, experience, initialObservation, type Transition} from '../src/worldmodel/projection';
import {auditEpisode, explorationMetrics} from '../src/worldmodel/research';

function scripted(choices: object[]): Controller {
  return {metadata: {type: 'scripted'}, async decide() {return {raw: JSON.stringify(choices.shift())};}};
}

describe('Clydie-WM experience', () => {
  it('keeps the full projected sweep and real failures, with evaluator geometry isolated', async () => {
    const transitions: Transition[] = [];
    const episode = await runEpisode(scripted([
      {action: 'beginTrace', at: {x: -.2, y: .5}},
      {action: 'move', at: {x: 1.2, y: .5}},
      {action: 'beginDrag', at: {x: .5, y: .5}},
      {action: 'mark'},
    ]), {maxDecisions: 4}, undefined, undefined, result => {
      const step = executed(result);
      if (step) transitions.push(step);
    });
    expect(replayEpisode(episode)).toEqual({status: 'verified'});
    const row = experience(episode, 'test', 17, transitions);
    expect(row.initial).toEqual(initialObservation());
    expect(row.transitions[1].next.readings.length).toBeGreaterThan(8);
    for (const [index, transition] of row.transitions.entries()) {
      const {motorStart, motorCount} = episode.decisions[index];
      const motors = episode.trajectory.entries.slice(motorStart, motorStart + motorCount);
      expect(transition.next.readings.map(reading => reading.sense)).toEqual(
        motors.map(({feedback, command}) => observe(feedback, command)));
    }
    expect(row.transitions[2].next.readings[0]).toMatchObject({handMode: 'idle',
      sense: {outcome: 'rejected', events: expect.arrayContaining([{kind: 'grip-failed'}])}});
    expect(row.transitions[3].next.readings[0].sense.outcome).toBe('rejected');
    const serialized = JSON.stringify(row);
    for (const key of ['facet', 'facets', 'creaseEquation', 'layerMultiplicity', 'engine', 'validation',
      'reason', 'code', 'view', 'experiment', 'trajectory', 'proof']) {
      expect(serialized).not.toContain(`"${key}":`);
    }
    expect(auditEpisode(episode)).toHaveLength(4);
    expect(auditEpisode(episode)[2]).toMatchObject({decision: 2, layerMultiplicity: 1, foldDepth: 0, retainedCreases: 0});
  });

  it('drops a budget-interrupted target while retaining its executed motor prefix in host replay', async () => {
    const readings: DecisionReadings[] = [];
    const episode = await runEpisode(scripted([
      {action: 'beginTrace', at: {x: 0, y: 0}}, {action: 'move', at: {x: 2, y: 2}},
    ]), {maxCommands: 3}, undefined, undefined, result => readings.push(result));
    expect(readings.map(result => [result.complete, result.readings.length])).toEqual([[true, 1], [false, 2]]);
    expect(executed(readings[1])).toBeUndefined();
    expect(episode.ending).toBe('motor-limit');
    expect(replayEpisode(episode).status).toBe('verified');
  });

  it('does not treat malformed or never-executed choices as experience', async () => {
    const readings: DecisionReadings[] = [];
    const episode = await runEpisode(scripted([
      {action: 'move', at: {x: 3, y: 0}}, {action: 'flip'},
    ]), {maxDecisions: 2}, undefined, undefined, result => readings.push(result));
    expect(episode.decisions[0].error).toBeTruthy();
    expect(episode.decisions[0].motorCount).toBe(0);
    expect(readings.map(result => result.decisionIndex)).toEqual([1]);
    expect(() => experience(episode, 'test', 17, [executed(readings[0])!])).toThrow('noncontiguous');
  });

  it('counts contact by decision and reports ordinary actions following a grip', async () => {
    const episode = await runEpisode(scripted([
      {action: 'beginTrace', at: {x: -.2, y: .5}}, {action: 'move', at: {x: 1.2, y: .5}},
      {action: 'release'}, {action: 'beginDrag', at: {x: 1, y: 0}},
      {action: 'move', at: {x: 0, y: 0}}, {action: 'release'}, {action: 'unfold'},
    ]), {maxDecisions: 7});
    expect(replayEpisode(episode).status).toBe('verified');
    const metrics = explorationMetrics(episode);
    expect(metrics.decisionDetails[0]).toMatchObject({contact: false, before: {sense: null}});
    expect(metrics.decisionDetails[1]).toMatchObject({contact: true});
    expect(metrics.decisionDetails[3]).toMatchObject({acquired: true});
    expect(metrics.contactDecisions).toBe(metrics.decisionDetails.filter(row => row.contact).length);
    expect(Object.values(metrics.contactCategories).reduce((sum, count) => sum + count, 0))
      .toBeGreaterThan(metrics.contactDecisions);
    expect(metrics.afterGripActions).toEqual({move: 1});
    expect(metrics.acceptedMaterialTransformations).toEqual({fold: 1, unfold: 1});
  });
});
