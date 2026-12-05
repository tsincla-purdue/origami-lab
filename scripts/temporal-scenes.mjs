import assert from 'node:assert/strict';
import {readFile, readdir, writeFile} from 'node:fs/promises';
import {dirname, join} from 'node:path';
import {parseArgs} from 'node:util';
import {centeredRetina, replayEpisode} from '../.worldmodel-build/index.js';
import {digest} from './retinal-replay.mjs';

const {values} = parseArgs({options: {
  dataset: {type: 'string'}, retina: {type: 'string'}, 'host-dir': {type: 'string'}, output: {type: 'string'},
}});
if (!values.dataset || !values.retina || !values.output) throw new Error('Pass --dataset, --retina and --output.');
let host = values['host-dir'];
if (!host) {
  const dirs = (await readdir(dirname(values.dataset), {withFileTypes: true}))
    .filter(entry => entry.isDirectory() && entry.name.startsWith('host-'));
  assert.equal(dirs.length, 1, 'Provide the canonical --host-dir.');
  host = join(dirname(values.dataset), dirs[0].name);
}
const manifestBytes = await readFile(join(values.retina, 'manifest.json'));
const manifest = JSON.parse(manifestBytes);
assert.equal(digest(await readFile(values.dataset)), manifest.datasetSha256);
assert.equal(manifest.subset, false);
const scenes = {};
for (const [id, expected] of Object.entries(manifest.records)) {
  const bytes = await readFile(join(host, id + '.json'));
  assert.equal(digest(bytes), expected.hostSha256);
  const appearance = [];
  const replay = replayEpisode(JSON.parse(bytes), undefined, paper => {
    appearance.push(paper ? digest(centeredRetina(paper)) : null);
  });
  assert.equal(replay.status, 'verified');
  assert.equal(appearance.length, expected.count);
  for (let i = 1; i < appearance.length; i++) {
    const [before, after] = appearance.slice(i - 1, i + 1);
    assert.equal(before && after ? before !== after : null, expected.sceneChanges[i - 1]);
  }
  scenes[id] = appearance;
}
await writeFile(values.output, JSON.stringify({version: 1, dataset: manifest.datasetSha256,
  retinalManifest: digest(manifestBytes), scenes}), {flag: 'wx'});
console.log(`Verified evaluator scene signatures from ${Object.keys(scenes).length} original motor logs.`);
