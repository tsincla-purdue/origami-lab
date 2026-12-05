import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {executed, initialObservation, runEpisode, seededDraw} from '../.worldmodel-build/index.js';
import {digest, packFrame, recordBytes, visualEpisode} from './retinal-replay.mjs';

const {values} = parseArgs({options: {
  output: {type: 'string'}, model: {type: 'string'}, foundation: {type: 'string'}, python: {type: 'string'},
}});
if (!values.output || !values.model || !values.foundation) throw new Error('Pass --output, --model, and --foundation.');
const output = resolve(values.output);
await mkdir(output, {recursive: true});
await mkdir(join(output, 'host'));
await mkdir(join(output, 'retina'));
const initial = initialObservation();
const step = .01;
const release = {action: 'release'};
const draw = seededDraw(27199);
const pairs = [];
for (let i = 0; i < 12; i++) {
  const rotation = i % 4;
  const at = (action, x, y) => ({action, at: [{x, y}, {x: 1-y, y: x}, {x: 1-x, y: 1-y}, {x: y, y: 1-x}][rotation]});
  const y = .24 + .46 * draw();
  const prefix = [at('beginTrace', .11, .35), release, at('beginDrag', 1, 0)];
  const fold = at('move', 0, 0), back = at('move', 1, 0);
  const trace = at('beginTrace', .985, y), cross = at('move', .475, y);
  pairs.push({id: 'release-order-' + i, family: 'releaseOrder', prefix,
    plans: [[fold, release, trace, cross], [release, fold, trace, cross]]});
  pairs.push({id: 'drag-order-' + i, family: 'dragOrder', prefix,
    plans: [[fold, back, release, trace], [back, fold, release, trace]]});
  const edge = at('beginTrace', .935, y);
  const near = at('move', .994, y), outside = at('move', 1.027, y);
  pairs.push({id: 'trace-order-' + i, family: 'traceOrder', prefix: [edge],
    plans: [[near, outside, near, cross], [outside, near, near, cross]]});
}

async function capture(id, actions, seed) {
  let index = 0;
  const rows = [];
  const episode = await runEpisode({metadata: {type: 'temporal-diagnostic', id}, async decide() {
    return {raw: JSON.stringify(actions[index++])};
  }}, {step, maxCommands: 12000, trajectoryLimit: 12000, maxDecisions: actions.length},
  undefined, undefined, result => {
    const row = executed(result);
    if (row) rows.push(row);
  });
  assert.equal(rows.length, actions.length);
  const frames = [];
  const stats = visualEpisode(episode, seed, (frame, i, row) => {
    if (i) assert.deepEqual(row, rows[i - 1]);
    frames.push(packFrame(frame));
  });
  assert.equal(stats.count, actions.length + 1);
  const data = Buffer.concat(frames);
  const retinalFile = `retina/${id}.bin`;
  const host = `host/${id}.json`;
  const hostBytes = JSON.stringify(episode);
  await writeFile(join(output, retinalFile), data, {flag: 'wx'});
  await writeFile(join(output, host), hostBytes, {flag: 'wx'});
  return {rows, data, retinal: {count: stats.count, file: retinalFile, sha256: digest(data), seed},
    host, hostSha256: digest(hostBytes), changes: stats.sceneChanges, transformations: stats.transformations};
}

const requests = {};
for (const pair of pairs) {
  const seed = Number.parseInt(digest(pair.id).slice(0, 8), 16) >>> 1;
  pair.record = await capture(pair.id + '-prefix', pair.prefix, seed);
  requests[pair.id] = {family: pair.family, history: pair.record.rows, plans: pair.plans, retinal: pair.record.retinal,
    host: pair.record.host, hostSha256: pair.record.hostSha256};
}
const requestFile = join(output, 'forecast-input.json');
const forecastFile = join(output, 'forecasts.json');
await writeFile(requestFile, JSON.stringify({version: 1, step, seed: 27199, initial, requests}), {flag: 'wx'});
const python = values.python ?? process.env.WORLDMODEL_PYTHON ?? 'python';
const seal = spawnSync(python, ['-m', 'worldmodel.evaluate_temporal_control', '--model', values.model,
  '--foundation', values.foundation, '--input', requestFile, '--seal', forecastFile], {stdio: 'inherit'});
if (seal.error) throw seal.error;
if (seal.status !== 0) throw new Error('Sealing failed. No alternatives were executed.');

const trials = {};
for (const pair of pairs) {
  const {seed} = pair.record.retinal;
  const branches = [];
  for (const [i, sequence] of pair.plans.entries()) {
    const record = await capture(pair.id + '-' + i, [...pair.prefix, ...sequence], seed);
    assert.deepEqual(record.rows.slice(0, pair.prefix.length), pair.record.rows);
    assert.ok(record.data.subarray(0, pair.record.data.length).equals(pair.record.data));
    branches.push(record);
  }
  for (let offset = pair.record.data.length; offset < branches[0].data.length; offset += recordBytes) {
    assert.ok(branches[0].data.subarray(offset + 1, offset + 33).equals(branches[1].data.subarray(offset + 1, offset + 33)));
  }
  trials[pair.id] = branches.map(({data, ...record}) => record);
}
await writeFile(join(output, 'trials.json'), JSON.stringify({version: 1, sealedSha256: digest(await readFile(forecastFile)), trials}), {flag: 'wx'});
console.log(`Executed ${pairs.length} sealed pairs and verified all shared tactile and retinal prefixes.`);
