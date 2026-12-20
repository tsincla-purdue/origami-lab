// One disposable sheet per process. The learner receives only sensed data and a switch mask.
import assert from 'node:assert/strict';
import {createInterface} from 'node:readline';
import {Inspection, mechanics, motion, runEpisode, replayEpisode, retinalFrame, retinalSchedule,
  activeFoldAttempts, centeredRetina, paperInView, createExperiment, serializeExperiment} from '../.worldmodel-build/index.js';
import {packFrame, digest} from './retinal-replay.mjs';

const [seed, limit, commands] = process.argv.slice(2).map(Number);
const host = new Inspection(seed, limit, commands);
const pack = frame => packFrame(frame).toString('base64');
const rows = [];
const labels = [];
let scene = digest(centeredRetina(host.session.appearance(),true));
let depth = 0;
let sealed = false;

function sense(motor) {
  return {legal:host.legal(), done:host.done, B:host.B, M:host.M, I:host.I, commands:host.commands,
    ...(motor && {wide:pack(host.wide), observation:host.observation}),
    local:host.local ? pack(host.local) : null};
}

// Re-run just the motor stream through the ordinary episode driver and independent replay.
async function verify(probe = false) {
  if (!rows.length) return;
  let n = 0;
  const episode = await runEpisode({metadata:{type:'scripted', ...mechanics},
    async decide() { return {raw:JSON.stringify(rows[n++].action)}; }},
  {...motion, trajectoryLimit:commands, maxCommands:commands, maxDecisions:rows.length}, createExperiment(undefined, true),
  undefined, undefined, undefined, undefined, {});
  assert.equal(n, rows.length);
  assert.equal(episode.ending, host.commands === commands ? 'motor-limit' : 'decision-limit');
  assert.deepEqual(episode.material.end.checkpoint, host.session.checkpoint());
  assert.equal(serializeExperiment(episode.experiment), serializeExperiment(host.session.experiment()));
  // The probe's first release defines the realized shape. Keep it on the evaluator side.
  let geometry;
  const status = replayEpisode(episode, (index, experiment) => {
    if (probe && !geometry && rows[index].action.action === 'release') {
      assert.equal(rows[index].readings.at(-1).sense.outcome, 'accepted');
      geometry = paperInView(experiment.final).facets.map(({poly, transform, z}) => ({poly, transform, z}));
    }
  }, (paper, result) => {
    if (!result) return;
    const row = rows[result.decisionIndex];
    assert.deepEqual(row.readings, result.readings);
    const wide = retinalFrame(paper, retinalSchedule(seed, result.decisionIndex + 1), true);
    assert.equal(row.hash, digest(packFrame(wide)));
  });
  assert.equal(status.status, 'verified');
  if (probe) assert.ok(geometry);
  return geometry;
}

async function handle(request) {
  if (sealed) throw new Error('Sheet sealed');
  if (request.op === 'reset' && !host.B) return sense(true);
  if (request.op === 'verify') { await verify(); return {replay:'verified'}; }
  if (request.op === 'seal') {
    const geometry = await verify(request.probe);
    sealed = true;
    return {closure:host.done ? host.boundary() : null, replay:'verified', labels, geometry,
      tension:host.session.underTension(), depth};
  }
  if (request.op !== 'choose') throw new Error('Unknown request');
  const {readings, closure, complete} = host.step(request.choice);
  if (readings.length) rows.push({action:request.choice, readings, hash:digest(packFrame(host.wide))});
  if (!complete) return {complete, closure, readings, commands:host.commands};
  if (readings.length) {
    const paper = host.session.appearance();
    const next = paper && digest(centeredRetina(paper,true));
    labels.push({depth, change:scene && next ? next!==scene : null});
    scene = next;
    depth = activeFoldAttempts(host.session.experiment()).length;
  }
  return {complete, closure, ...sense(readings.length > 0)};
}

for await (const line of createInterface({input:process.stdin})) {
  console.log(JSON.stringify(await handle(JSON.parse(line))));
}
