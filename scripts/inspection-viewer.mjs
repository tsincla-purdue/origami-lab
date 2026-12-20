import {readFile, writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
import {build} from 'vite';

// Single file, no server, remote dependencies or access to a running hand.
const [output, trace] = process.argv.slice(2);
const read = async path => JSON.parse(await readFile(path, 'utf8'));
const data = trace ? await read(trace) : {seed:17, mode:'script', rows:
  (await read('scripts/inspection-example.json')).map(choice => ({choice}))};
if (trace) {
  const {Inspection} = await import('../.worldmodel-build/index.js');
  const {digest,packFrame} = await import('./retinal-replay.mjs');
  assert.equal(data.version, 'inspection-1');
  assert.equal(data.evidence.replay, 'verified');
  const hand = new Inspection(data.seed, data.budget, data.commandLimit);
  assert.equal(digest(packFrame(hand.wide)), data.initial);
  for (const r of data.rows) {
    const result = hand.step(r.choice);
    assert.equal(result.complete, !r.partial);
    assert.deepEqual([hand.B,hand.M,hand.I,hand.commands], [r.B,r.M,r.I,r.commands]);
    if (!result.complete) continue;
    assert.equal(digest(packFrame(hand.wide)), r.wide);
    assert.equal(hand.local ? digest(packFrame(hand.local)) : null, r.local);
    assert.deepEqual(hand.local?.offsets ?? null, r.localOffsets);
  }
  assert.equal(hand.done, data.complete);
}
const result = await build({logLevel:'error', build:{write:false,
  lib:{entry:'src/inspection/viewer.ts', name:'Viewer', formats:['iife']}}});
const js = result[0].output.find(item => item.type === 'chunk').code;
const html = await readFile('src/inspection/viewer.html', 'utf8');
await writeFile(output, html.replace('</body>', () =>
  '<script id="record" type="application/json">' + JSON.stringify(data).replaceAll('<','\\u003c') +
  '</script><script>' + js.replace(/<\/script/gi,'<\\/script') + '</script></body>'), {flag:'wx'});
