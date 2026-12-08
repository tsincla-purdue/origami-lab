/** Read-only verification of a committed browser fold against canonical replay. */
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {DatabaseSync} from 'node:sqlite';
import {gunzipSync} from 'node:zlib';
import {replayEpisode, surfaces} from '../.worldmodel-build/index.js';
import {digest, packFrame, visualEpisode} from './retinal-replay.mjs';

const [root, browserEvidence] = process.argv.slice(2);
const {interior, fold, layerGrip, previewFacets} = JSON.parse(readFileSync(browserEvidence));
const db = new DatabaseSync(join(root, 'lifetime.sqlite3'), {readOnly: true});
try {
  const row = JSON.parse(Buffer.from(db.prepare('SELECT record FROM ledger WHERE idx=?').get(fold.episode).record));
  const evidence = row.social.evidence;
  const artifact = name => {
    const raw = readFileSync(join(root, evidence.directory, name));
    assert.equal(digest(raw), evidence.sha256[name]);
    return gunzipSync(raw);
  };
  const read = name => JSON.parse(artifact(`${name}.json.gz`));
  const episode = read('episode'), sources = read('sources').sources;
  const projected = read('experience-verified'), retina = artifact('retina.bin.gz');
  const retinal = read('retina'), log = read('worldmodel').decisions;

  function gesture(sample) {
    const request = db.prepare('SELECT * FROM social_requests WHERE id=?').get(sample.id);
    assert.equal(request.disposition, 'committed');
    assert.equal(request.status, 'executed');
    assert.equal(request.revision, sample.revision);
    assert.equal(request.episode, sample.episode);
    const primitives = db.prepare('SELECT * FROM social_primitives WHERE request_id=? ORDER BY ordinal').all(sample.id);
    const actions = JSON.parse(request.actions);
    assert.equal(primitives.length, actions.length);
    const physical = primitives.map(({evidence: raw, sha256, ordinal}) => {
      assert.equal(digest(raw), sha256);
      const proof = JSON.parse(raw);
      const index = proof.physicalIndex;
      const {motorStart, motorCount, source, choice} = episode.decisions[index];
      assert.equal(source, 'human');
      assert.equal(sources[index], 'human');
      assert.equal(proof.complete, true);
      assert.equal(index, sample.physical + ordinal);
      assert.deepEqual(proof.action, actions[ordinal]);
      assert.deepEqual(proof.action, choice);
      assert.deepEqual(proof.motor, episode.trajectory.entries.slice(motorStart, motorStart + motorCount));
      assert.deepEqual(proof.observation, projected.transitions[index].next);
      assert.deepEqual(proof.priorObservation, index ? projected.transitions[index - 1].next : projected.initial);
      assert.equal(proof.retinalBefore, retina.subarray(index * retinal.recordBytes, (index + 1) * retinal.recordBytes).toString('base64'));
      assert.equal(proof.retinalAfter, retina.subarray((index + 1) * retinal.recordBytes, (index + 2) * retinal.recordBytes).toString('base64'));
      assert.deepEqual(proof.learningBoundary, log[index].learningBoundary);
      assert.deepEqual(proof.learningBoundary, JSON.parse(primitives[0].evidence).learningBoundary);
      assert.equal(log[index].sensoryReadings, proof.observation.readings.length);
      assert(log[index].sensoryTokens > 0);
      return proof;
    });
    assert.equal(physical[0].beforeRevision, sample.revision);
    return physical;
  }

  const interiorActions = gesture(interior);
  assert(interiorActions.some(proof => proof.observation.readings.some(({sense}) =>
    sense.events.some(event => event.kind === 'grip-failed'))));
  assert(interiorActions.every(proof => proof.outcome !== 'accepted'));
  const actions = gesture(fold), release = actions.at(-1), index = release.physicalIndex;
  assert.equal(actions[0].action.action, 'beginDrag');
  assert(actions.slice(1, -1).every(proof => proof.action.action === 'move'));
  assert.equal(release.action.action, 'release');
  assert.equal(release.outcome, 'accepted');
  assert(projected.transforms[index]);

  const configurations = [], faces = [];
  const canonical = replayEpisode(episode, (i, experiment) => { configurations[i + 1] = experiment; },
    paper => faces.push(paper && surfaces(paper)));
  assert.equal(canonical.status, 'verified');
  assert.deepEqual(fold.faces, JSON.parse(JSON.stringify(faces[fold.physical])));
  assert.deepEqual(fold.creases, configurations[fold.physical].final.creases.map(({a,b}) => ({a,b})));
  const before = configurations[index], after = configurations[index + 1];
  const attempt = after.attempts.at(-1);
  assert.equal(attempt.operation ?? 'fold', 'fold');
  assert.equal(attempt.validation.status, 'accepted');
  assert.deepEqual(attempt.validation, release.motor.at(-1).feedback.validation);
  assert.deepEqual(JSON.parse(JSON.stringify(attempt)), episode.experiment.attempts[episode.materialAttemptsAfter[index] - 1]);
  assert.equal(after.attempts.length, before.attempts.length + 1);
  assert(after.final.facets.length > before.final.facets.length);
  assert(after.final.creases.length > before.final.creases.length);
  assert.notDeepEqual(faces[index + 1], faces[fold.physical]);
  if (previewFacets) {
    const actual = faces[index + 1].map(face => face.polygon);
    assert.equal(actual.length, previewFacets.length);
    for (const [i, polygon] of actual.entries()) {
      assert.equal(polygon.length, previewFacets[i].length);
      for (const [j, point] of polygon.entries()) {
        for (const axis of ['x','y']) assert(Math.abs(point[axis] - previewFacets[i][j][axis]) < 1e-6);
      }
    }
  }
  if (layerGrip) {
    assert(configurations[layerGrip.physical].final.facets.length > 1);
    const held = gesture(layerGrip);
    assert.equal(held.length,1);
    assert.equal(held[0].observation.handMode,'dragging');
    assert.equal(db.prepare('SELECT count(*) AS n FROM social_requests WHERE nonce=?').get(row.social.episodeNonce).n,3);
  }

  const frames = [];
  visualEpisode(episode, retinal.seed, frame => frames.push(packFrame(frame)));
  assert.deepEqual(Buffer.concat(frames), retina);
  assert.equal(digest(retina), row.retinalSha256);
  assert.equal(row.social.acceptedTransformations.human.fold, 1);
  assert.notEqual(sources[index + 1], 'human');
  assert.equal(log[index + 1].source, undefined);
  assert.deepEqual(log[index + 1].motorBefore, release.observation.motor);
  assert.equal(log[index + 1].handModeBefore, release.observation.handMode);
  assert.equal(log[index + 1].posteriorObservationCount, release.learningBoundary.posteriorObservations + 1);

  console.log(JSON.stringify({episode: row.episode, physicalRelease: index, canonicalValidation: attempt.validation.code,
    facetsBefore: before.final.facets.length, facetsAfter: after.final.facets.length, humanPrimitives: row.social.sourceCounts.human,
    autonomousDecisions: row.completed, nextAutonomousDecision: index + 1, retinaSha256: row.retinalSha256}));
} finally {
  db.close();
}
