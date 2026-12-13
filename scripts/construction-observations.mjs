import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {activeFoldAttempts, paperInView, compactExperiment, foldSegments, importExperiment, materialOverlap} from '../.worldmodel-build/index.js';

/** Read verified material prefixes from the existing retinal replay callback. */
export function constructionObservations(episode, gallery, playback = false) {
  const initialDepth = episode.initial.final.foldCount;
  // Evaluator-only, never returned to the hand or the proposal model.
  const material = state => state.facets.reduce((n, f) => n + f.poly.length, 0) > 256 ? null :
    paperInView(state).facets.map(({id, z, poly, transform: t}) => ({id, z, points: poly.map(({x, y}) =>
      [t.a*x + t.c*y + t.e, t.b*x + t.d*y + t.f])}));
  const layers = playback ? [material(episode.initial.final)] : [];
  const rows = [], best = new Map();
  const relaxations = new Set(episode.openingRelaxations);
  const opened = [];
  let initialActive, prior = episode.initial.attempts.length;
  let current;
  function segments(history, index) {
    return foldSegments(index > 1 ? history.attempts[index - 2].state : history.initial,
      history.attempts[index - 1].state);
  }
  function onDecision(index, experiment) {
    current = {index, experiment};
  }
  function onFrame(transition) {
    if (!transition) return;
    const i = transition.decision, decision = episode.decisions[i];
    assert.equal(current.index, i);
    const {experiment} = current;
    if (!initialActive) {
      initialActive = activeFoldAttempts(episode.initial);
      for (const attempt of experiment.attempts.slice(0, prior)) {
        if (attempt.operation === 'unfold' && attempt.validation.status === 'accepted') {
          opened.push(...segments(experiment, attempt.move.foldAttempt).hinge);
        }
      }
    }
    if (playback) layers.push(material(experiment.final));
    const motors = episode.trajectory.entries.slice(decision.motorStart, decision.motorStart + decision.motorCount);
    const operations = [];
    for (const attempt of experiment.attempts.slice(prior)) {
      const index = ++prior;
      if (attempt.validation.status !== 'accepted') continue;
      const kind = attempt.operation ?? 'fold';
      const depth = attempt.state.foldCount;
      const operation = {kind, index, depth};
      if (kind === 'unfold') {
        operation.fold = attempt.move.foldAttempt;
        opened.push(...segments(experiment, operation.fold).hinge);
      }
      if (kind === 'fold') {
        const {hinge, distinct} = segments(experiment, index);
        const before = index > 1 ? experiment.attempts[index - 2].state : experiment.initial;
        Object.assign(operation, {distinct, overlap: materialOverlap(hinge, before.creases),
          openedOverlap: materialOverlap(hinge, opened)});
        if (gallery) for (const [reason, score] of [['depth', depth], ['creases', distinct]]) {
          if (score > (best.get(reason)?.score ?? 0)) {
            const peak = compactExperiment({...experiment, attempts: experiment.attempts.slice(0, index), final: attempt.state});
            best.set(reason, {reason, score, depth, index, decision: i, peak});
          }
        }
      }
      operations.push(operation);
    }
    const events = motors.flatMap(({feedback}) => feedback.events);
    rows.push({decision: i, depth: experiment.final.foldCount, operations,
      opening: motors.find(({feedback}) => feedback.opening)?.feedback.opening ?? null,
      actorRelaxation: relaxations.has(decision.motorStart),
      snapAcquisitions: events.filter(({kind}) => kind === 'snap-acquired').length,
      snapLosses: events.filter(({kind}) => kind === 'snap-lost').length});
  }
  async function write(directory) {
    const specimens = [];
    for (const {peak, ...sample} of best.values()) {
      const raw = JSON.stringify(peak);
      assert.deepEqual(importExperiment(raw).final, peak.final);
      await writeFile(join(directory, `construction-${sample.reason}.json`), raw);
      specimens.push(sample);
    }
    await writeFile(join(directory, 'construction.json'), JSON.stringify({
      ...(playback && {layers}), initialDepth, initialActive: initialActive ?? activeFoldAttempts(episode.initial), rows, specimens,
      terminalRelaxation: relaxations.has(episode.trajectory.entries.length),
      finalDepth: episode.experiment.final.foldCount,
    }));
  }
  return {onDecision, onFrame, write};
}
