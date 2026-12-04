import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, open, readFile, readdir, writeFile} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {camera} from '../.worldmodel-build/index.js';
import {digest, packFrame, recordBytes, retinalSeed, visualEpisode} from './retinal-replay.mjs';

const {values} = parseArgs({options: {
  dataset: {type: 'string'}, 'host-dir': {type: 'string'}, output: {type: 'string'},
  'per-split': {type: 'string'}, seed: {type: 'string', default: String(retinalSeed)},
}});
if (!values.dataset || !values.output) throw new Error('Pass --dataset and --output.');
const datasetFile = resolve(values.dataset);
let hosts = values['host-dir'];
if (!hosts) {
  const candidates = (await readdir(dirname(datasetFile), {withFileTypes: true}))
    .filter(entry => entry.isDirectory() && entry.name.startsWith('host-'));
  assert.equal(candidates.length, 1, 'Specify --host-dir when the dataset has multiple or no host directories.');
  hosts = join(dirname(datasetFile), candidates[0].name);
}
const limit = values['per-split'] === undefined ? undefined : Number(values['per-split']);
const seed = Number(values.seed);
assert.ok(limit === undefined || Number.isSafeInteger(limit) && limit > 0);
assert.ok(Number.isSafeInteger(seed) && seed >= 0 && seed <= 0x7fffffff);
const raw = await readFile(datasetFile);
const dataset = JSON.parse(raw);
const splits = Object.fromEntries(Object.entries(dataset.splits).map(([split, ids]) => [split, ids.slice(0, limit)]));
const ids = new Set(Object.values(splits).flat());
const output = resolve(values.output);
await mkdir(dirname(output), {recursive: true});
await mkdir(output);
const file = await open(join(output, 'retina.bin'), 'wx');
const records = {}, hash = createHash('sha256');
const started = performance.now();
let count = 0;
try {
  for (const item of dataset.episodes) {
    if (!ids.has(item.id)) continue;
    const hostBytes = await readFile(join(hosts, `${item.id}.json`));
    const host = JSON.parse(hostBytes);
    assert.equal(host.controller.seed, item.seed);
    assert.equal(host.trajectory.version, dataset.sensoryVersion);
    assert.equal(host.settings.step, dataset.settings.step);
    assert.deepEqual(item.initial, {motor: {x: 0, y: 0}, handMode: 'idle', readings: []});
    const frames = [];
    const summary = visualEpisode(host, item.seed ^ seed, (frame, i, transition) => {
      if (i) assert.deepEqual(transition, item.transitions[i - 1], `Tactile projection disagrees in ${item.id} frame ${i}.`);
      frames.push(packFrame(frame));
    });
    assert.equal(summary.count, item.transitions.length + 1);
    const bytes = Buffer.concat(frames);
    await file.writeFile(bytes);
    hash.update(bytes);
    records[item.id] = {start: count, hostSha256: digest(hostBytes), ...summary};
    count += summary.count;
  }
  assert.equal(Object.keys(records).length, ids.size);
} finally {
  await file.close();
}
const seconds = (performance.now() - started) / 1000;
const manifest = {version: 1, datasetSha256: digest(raw), retinalSha256: hash.digest('hex'),
  camera, seed, recordBytes, count, bytes: recordBytes * count, splits, records, subset: limit !== undefined,
  benchmark: {seconds, observationsPerSecond: count / seconds}};
await writeFile(join(output, 'manifest.json'), JSON.stringify(manifest, null, 2), {flag: 'wx'});
console.log(JSON.stringify({output, observations: count, bytes: manifest.bytes, ...manifest.benchmark}));
