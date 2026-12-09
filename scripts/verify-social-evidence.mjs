/** Read-only replay of permanent social evidence, independent of rolling traces and model state. */
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve, join, basename} from 'node:path';
import {fileURLToPath} from 'node:url';
import {DatabaseSync} from 'node:sqlite';
import {gunzipSync} from 'node:zlib';
import {initialObservation} from '../.worldmodel-build/index.js';
import {digest, packFrame, recordBytes, visualEpisode} from './retinal-replay.mjs';

export function readEvidence(root, evidence) {
  assert.match(evidence.directory, /^social-evidence\/[a-f0-9-]{36}$/);
  const raw = new Map();
  for (const [name, sha256] of Object.entries(evidence.sha256)) {
    assert.equal(basename(name), name);
    const bytes = readFileSync(join(root, evidence.directory, name));
    assert.equal(digest(bytes), sha256, `Changed evidence ${evidence.directory}/${name}`);
    raw.set(name, bytes);
  }
  const artifact = name => gunzipSync(raw.get(name));
  const read = name => JSON.parse(artifact(`${name}.json.gz`));
  const episode = read('episode'), projected = read('experience-verified'), sourceLog = read('sources'), retinal = read('retina');
  const frames = [], transitions = [], scenes = [];
  const replay = visualEpisode(episode, retinal.seed, (frame, index, transition, scene) => {
    frames[index] = packFrame(frame);
    if (transition) transitions.push(transition);
    scenes.push(scene ?? null);
  });
  assert.deepEqual(projected.initial, initialObservation(episode.material?.origin));
  assert.deepEqual(projected.transitions, transitions);
  assert.deepEqual(projected.scenes, scenes);
  assert.deepEqual(projected.transforms, replay.transformations);
  assert.equal(replay.count, retinal.count);
  assert.equal(retinal.recordBytes, recordBytes);
  assert.equal(sourceLog.sources.length, transitions.length);
  assert.equal(sourceLog.prequential.length, transitions.length);
  for (const [index, source] of sourceLog.sources.entries()) {
    assert.equal(source === 'human', episode.decisions[index].source === 'human');
    assert.equal(sourceLog.prequential[index].decision, index);
  }
  const retina = Buffer.concat(frames);
  assert.equal(digest(retina), retinal.sha256);
  if (evidence.version === 2) {
    assert.equal(sourceLog.version, 2);
    assert.deepEqual([...raw.keys()].sort(), ['episode.json.gz', 'experience-verified.json.gz', 'retina.json.gz', 'sources.json.gz']);
    const ranges = [];
    let start = 0;
    for (const [end, source] of [...sourceLog.sources, 'human'].entries()) {
      if (source !== 'human') continue;
      if (start < end) ranges.push([start,end]);
      start = end + 1;
    }
    assert.deepEqual(sourceLog.autonomousRanges, ranges);
  } else {
    assert.equal(evidence.version, undefined, 'Unsupported social evidence version.');
    assert.deepEqual(artifact('retina.bin.gz'), retina);
  }
  return {episode, projected, sourceLog, retinal, frames, retina, read};
}

export function verifyPrimitive(proof, record) {
  const {episode, projected, sourceLog, frames} = record;
  const index = proof.physicalIndex;
  const {motorStart, motorCount, source, choice} = episode.decisions[index];
  const transition = projected.transitions[index];
  assert.equal(source, 'human');
  assert.deepEqual(proof.action, choice);
  assert.deepEqual(proof.motor, episode.trajectory.entries.slice(motorStart, motorStart + motorCount));
  assert.deepEqual(proof.priorObservation, index ? projected.transitions[index - 1].next : projected.initial);
  const before = frames[index], after = proof.complete ? frames[index + 1] : null;
  assert.equal(proof.visionAvailableBefore, Boolean(before[0]));
  assert.equal(proof.visionAvailableAfter, after && Boolean(after[0]));
  if (proof.schema === 2) {
    assert.equal(proof.retinalBeforeSha256, digest(before));
    assert.equal(proof.retinalAfterSha256, after && digest(after));
  } else {
    assert.equal(proof.schema, 1);
    assert.equal(proof.retinalBefore, before.toString('base64'));
    assert.equal(proof.retinalAfter, after && after.toString('base64'));
  }
  if (proof.complete) {
    assert.equal(sourceLog.sources[index], 'human');
    assert.deepEqual(proof.observation, transition.next);
    assert.deepEqual(proof.forecastSha256, sourceLog.prequential[index].forecastSha256);
  }
}

function verifyLifetime(root) {
  const db = new DatabaseSync(join(root, 'lifetime.sqlite3'), {readOnly:true});
  try {
    db.exec("PRAGMA busy_timeout=3000; BEGIN");
    const totals = {legacyEpisodes:0, compactEpisodes:0, orphanedEpisodes:0, humanPrimitives:0, orphanedPrimitives:0};
    const requests = db.prepare('SELECT rowid,* FROM social_requests WHERE nonce=? ORDER BY rowid');
    const primitives = db.prepare('SELECT ordinal,evidence,sha256 FROM social_primitives WHERE request_id=? ORDER BY ordinal');
    const selectAncestor = db.prepare(`SELECT r.lineage,r.disposition,r.episode,p.evidence,p.sha256
      FROM social_requests r JOIN social_primitives p ON p.request_id=r.id WHERE r.id=? AND p.ordinal=?`);
    for (const {nonce, lineage, generation, evidence:raw, disposition} of db.prepare('SELECT * FROM social_episodes ORDER BY generation').iterate()) {
      const evidence = JSON.parse(raw);
      assert.equal(evidence.directory, `social-evidence/${nonce}`);
      const record = readEvidence(root, evidence);
      const {episode, sourceLog, retinal} = record;
      totals[evidence.version === 2 ? 'compactEpisodes' : 'legacyEpisodes']++;
      if (disposition === 'orphaned') totals.orphanedEpisodes++;
      const seen = [];
      for (const request of requests.all(nonce)) {
        assert.equal(request.lineage, lineage);
        assert.equal(request.episode, generation);
        const actions = JSON.parse(request.actions);
        const rows = primitives.all(request.id);
        if (request.status === 'executed') assert.equal(rows.length, actions.length);
        for (const [ordinal, row] of rows.entries()) {
          assert.equal(row.ordinal, ordinal);
          assert.equal(digest(row.evidence), row.sha256);
          const proof = JSON.parse(row.evidence);
          assert.equal(proof.nonce, nonce);
          assert.equal(proof.lineage, lineage);
          assert.equal(proof.episode, generation);
          assert.equal(proof.encounter, request.encounter);
          assert.equal(proof.gesture, request.id);
          assert.deepEqual(proof.action, actions[ordinal]);
          assert.equal(proof.beforeRevision, `${nonce}:${proof.physicalIndex}`);
          assert.equal(proof.afterRevision, `${nonce}:${proof.physicalIndex+1}`);
          if (ordinal === 0) assert.equal(proof.beforeRevision, request.revision);
          verifyPrimitive(proof, record);
          seen.push(proof.physicalIndex);
          totals.humanPrimitives++;
        }
      }
      assert.deepEqual(seen, episode.decisions.flatMap((decision, i) =>
        decision.source === 'human' && decision.motorCount ? [i] : []));
      if (disposition !== 'committed') continue;
      const row = JSON.parse(Buffer.from(db.prepare('SELECT record FROM ledger WHERE idx=?').get(generation).record));
      assert.deepEqual(row.social.evidence, evidence);
      assert.equal(row.retinalSha256, retinal.sha256);
      const hashes = sourceLog.prequential.flatMap(({forecastSha256}) =>
        ['adaptive','frozen'].map(predictor => Buffer.from(forecastSha256[predictor], 'hex')));
      assert.equal(row.forecastSha256, digest(Buffer.concat(hashes)));
      assert.equal(row.completed, sourceLog.sources.filter(source => source !== 'human').length);
      if (evidence.version === 2) {
        if (evidence.encounterCount !== undefined) assert.equal(evidence.encounterCount, row.social.encounters.length);
        assert.deepEqual(sourceLog.autonomousRanges.map(([start,end]) => end-start), row.social.autonomousSegments);
        for (const offer of sourceLog.selectedOffers) {
          const [id, ordinal] = offer.catalogueId.split(':');
          const ancestor = selectAncestor.get(id, Number(ordinal));
          assert(ancestor && ancestor.lineage === lineage && ancestor.disposition === 'committed' && ancestor.episode < generation);
          assert.equal(digest(ancestor.evidence), ancestor.sha256);
          assert.deepEqual(JSON.parse(ancestor.evidence).action, episode.decisions[offer.decision].choice);
          if (!offer.nativeOverlap && offer.decision < sourceLog.sources.length) {
            assert.equal(sourceLog.sources[offer.decision], 'autonomous-retrieved');
          }
        }
      }
    }
    for (const row of db.prepare(`SELECT p.evidence,p.sha256 FROM social_primitives p
      JOIN social_requests r ON r.id=p.request_id WHERE r.disposition='orphaned'`).iterate()) {
      assert.equal(digest(row.evidence),row.sha256);
      totals.orphanedPrimitives++;
    }
    return totals;
  } finally {
    db.close();
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [root] = process.argv.slice(2);
  if (!root) throw new Error('Supply a stopped lifetime, consistent backup or research export lifetime directory.');
  console.log(JSON.stringify(verifyLifetime(resolve(root))));
}
