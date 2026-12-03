import {describe, expect, it} from 'vitest';
import {observe, replayEpisode, runEpisode, type DecisionReadings} from '../src/clydie/episode';
import type {Controller} from '../src/clydie/protocol';
import {executed, experience, initialObservation, type Transition} from '../src/worldmodel/projection';
import {auditEpisode, explorationMetrics} from '../src/worldmodel/research';
import {babblingController} from '../src/worldmodel/controller';
import {developmentalController} from '../src/worldmodel/developmental';
import {diagnosticController} from '../src/worldmodel/diagnostic';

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

  it('keeps original babbling in the first half and records only public observations', async () => {
    async function collect(bundle: ReturnType<typeof babblingController>) {
      const rows: Transition[] = [];
      const episode = await runEpisode(bundle.controller, {maxDecisions: 40, maxCommands: 2048},
        undefined, undefined, result => {
          const step = executed(result);
          if (step) { rows.push(step); bundle.observe(step.next); }
        });
      expect(replayEpisode(episode).status).toBe('verified');
      return experience(episode, 'same', 7043, rows);
    }
    const guided = await collect(developmentalController(7043, 40));
    const original = await collect(babblingController(7043));
    expect(guided.transitions).toHaveLength(40);
    expect(guided.transitions.slice(0, 20)).toEqual(original.transitions.slice(0, 20));
    expect(await collect(developmentalController(7043, 40))).toEqual(guided);
    expect(JSON.stringify(guided)).not.toMatch(/guidedFrom|facetId|creaseEquation|validation.*reason/);
  });

  it('instruments rare diagnostic events through the ordinary replayable host', async () => {
    const episode = await runEpisode(diagnosticController(9157, 46), {maxDecisions: 46, maxCommands: 2048});
    expect(replayEpisode(episode).status).toBe('verified');
    const metrics = explorationMetrics(episode);
    expect(metrics.gripAttempts).toBe(2);
    expect(metrics.successfulGrips).toBe(1);
    expect(metrics.snapAcquisitions).toBeGreaterThan(1);
    expect(metrics.acceptedMaterialTransformations).toMatchObject({fold: 1, unfold: 1});
  });

  it('retains endpoint proximity and marks internal contact events without adding scalar samples', async () => {
    async function probe(xs: number[]) {
      const readings: DecisionReadings[] = [];
      const episode = await runEpisode(scripted([
        {action: 'beginTrace', at: {x: -.08, y: .5}},
        ...xs.map(x => ({action: 'move', at: {x, y: .5}})),
      ]), {maxDecisions: xs.length + 1}, undefined, undefined, row => readings.push(row));
      return {episode, readings};
    }
    const coarse = await probe([.04]);
    expect(coarse.readings[1].readings).toHaveLength(1);
    expect(coarse.readings[1].readings[0].sense.proximity).toBe(0);
    const raw = coarse.episode.trajectory.entries[1].feedback;
    expect(raw.events.some(e => e.kind === 'contact' && e.contact === 'edge' && e.motor.x < .03)).toBe(true);
    const fine = await probe([-.04, -.012, .004, .014, .024, .04]);
    expect(fine.readings.map(r => r.readings[0].sense.proximity).filter(x => x > 0)).toHaveLength(3);
    expect(replayEpisode(coarse.episode).status).toBe('verified');
  });
});

describe('fine spatial episodes', () => {
  it('samples the proximity band at actual motor positions and preserves the exact destination', async () => {
    const readings: DecisionReadings[] = [];
    const end = {x: .041, y: .5};
    const episode = await runEpisode(scripted([
      {action: 'beginTrace', at: {x: -.015, y: .5}}, {action: 'move', at: end},
    ]), {maxDecisions: 2, step: .01}, undefined, undefined, row => readings.push(row));
    expect(replayEpisode(episode).status).toBe('verified');
    const steps = readings[1].readings.map(row => row.sense);
    expect(steps.at(-1)?.motor).toEqual(end);
    expect(steps.filter(row => row.proximity > 0)).toHaveLength(3);
    for (let i = 1; i < steps.length; i++) {
      expect(steps[i].motor.x - steps[i - 1].motor.x).toBeLessThanOrEqual(.010000000001);
    }
    expect(steps.at(-1)?.proximity).toBe(0);
  });

  it('replays the complete host trajectory beyond the legacy diagnostic buffer', async () => {
    const path = [
      {action: 'beginTrace', at: {x: -1, y: .5}},
      ...Array.from({length: 8}, (_, i) => ({action: 'move', at: {x: i % 2 === 0 ? 2 : -1, y: .5}})),
    ];
    const episode = await runEpisode(scripted(path), {maxDecisions: path.length, maxCommands: 3200, trajectoryLimit: 3200, step: .01});
    expect(episode.trajectory.entries).toHaveLength(2401);
    expect(episode.trajectory.truncated).toBe(false);
    expect(replayEpisode(episode).status).toBe('verified');
  });

  it('leaves incomplete motor paths out of completed fine-resolution experience', async () => {
    const readings: DecisionReadings[] = [];
    const episode = await runEpisode(scripted([
      {action: 'beginTrace', at: {x: 0, y: 0}}, {action: 'move', at: {x: .3, y: 0}},
    ]), {maxDecisions: 2, maxCommands: 20, step: .01}, undefined, undefined, row => readings.push(row));
    expect(episode.ending).toBe('motor-limit');
    expect(readings[1].readings).toHaveLength(19);
    expect(readings[1].complete).toBe(false);
    expect(executed(readings[1])).toBeUndefined();
    expect(replayEpisode(episode).status).toBe('verified');
  });

  it('records acquisition, loss, resistance and accepted release without changing the hand semantics', async () => {
    const episode = await runEpisode(scripted([
      {action: 'beginDrag', at: {x: .5, y: .5}},
      {action: 'beginDrag', at: {x: 1, y: 0}},
      {action: 'move', at: {x: .02, y: .006}},
      {action: 'move', at: {x: .11, y: .042}},
      {action: 'move', at: {x: .02, y: .006}}, {action: 'release'},
    ]), {maxDecisions: 6, maxCommands: 250, step: .01});
    const events = episode.trajectory.entries.flatMap(row => row.feedback.events.map(event => event.kind));
    expect(events).toEqual(expect.arrayContaining(['snap-acquired', 'snap-lost', 'resistance']));
    expect(episode.trajectory.entries.at(-1)?.feedback.validation?.status).toBe('accepted');
    expect(replayEpisode(episode).status).toBe('verified');
  });
});
