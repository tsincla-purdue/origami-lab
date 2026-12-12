import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright';
import { MECHANICS_VERSION, runEpisode } from '../.worldmodel-build/index.js';
import { constructionObservations } from './construction-observations.mjs';
import { visualEpisode, packFrame } from './retinal-replay.mjs';

const root = await mkdtemp(join(tmpdir(), 'flip31-'));
const actions = [
  { action: 'beginDrag', at: { x: 1, y: 0 } },
  { action: 'move', at: { x: 0.3, y: 0 } },
  { action: 'release' },
  { action: 'flip' },
  { action: 'flip' },
];
async function capture(choices, initial, playback) {
  const episode = await runEpisode(
    {
      metadata: { type: 'fixture', mechanics: 'both', mechanicsVersion: MECHANICS_VERSION },
      async decide() {
        return { raw: JSON.stringify(choices.shift()) };
      },
    },
    { maxCommands: 1000, step: 0.01, pixelsPerUnit: 400, maxDecisions: choices.length },
    initial,
  );
  const c = constructionObservations(episode, false, playback);
  const touch = [],
    retina = [];
  visualEpisode(
    episode,
    17,
    (frame, i, row) => {
      retina.push(packFrame(frame).toString('base64'));
      if (row) touch.push(row);
      c.onFrame(row);
    },
    c.onDecision,
  );
  await c.write(root);
  const { layers } = JSON.parse(await readFile(join(root, 'construction.json'), 'utf8'));
  return { layers, experiment: episode.experiment, evidence: { touch, retina, motor: episode.trajectory } };
}
const main = await capture([...actions], undefined, true);
assert.deepEqual(main.evidence, (await capture([...actions], undefined, false)).evidence);
const turned = await capture(actions.slice(0, 4), undefined, true);
const resumed = await capture(actions.slice(4), turned.experiment, true);
const [front, back, again] = main.layers.slice(3);
console.log(JSON.stringify({ front, back, again }));
assert.deepEqual(resumed.layers, [back, again]);
assert.deepEqual(again, front);
const span = (layer) =>
  [Math.min(...layer.points.map((p) => p[0])), Math.max(...layer.points.map((p) => p[0]))].map((x) =>
    Number(x.toFixed(6)),
  );
assert.deepEqual(front.map(span), [
  [0, 0.65],
  [0.3, 0.65],
]);
assert.deepEqual(back.map(span), [
  [0, 0.35],
  [0, 0.65],
]);
assert.deepEqual(
  back.map((l) => l.id),
  front.map((l) => l.id).reverse(),
);
assert.ok(front[1].z > front[0].z && back[0].z < back[1].z);
for (const l of front) {
  const reflected = back.find((b) => b.id === l.id);
  l.points.forEach(([x, y], i) =>
    assert.ok(Math.abs(reflected.points[i][0] - (0.65 - x)) < 1e-9 && reflected.points[i][1] === y),
  );
}

// Build a scripted source window from the replay. Include a missing overlay on the reset frame.
const file = join(root, 'turnover.html');
execFileSync(
  process.env.WORLDMODEL_PYTHON ?? 'python',
  [
    '-c',
    `
import base64,json,sys
from pathlib import Path
import numpy as np
from worldmodel.retinal_data import RECORD
from worldmodel.autobiography_evidence import frame
from worldmodel.export_autobiography import render
data=json.load(sys.stdin)
path=[]
frames={}
for i,raw in enumerate(data["evidence"]["retina"]):
    if i:
        row=data["evidence"]["touch"][i-1]
        path.append(dict(episode=1,physical=i-1,decision=i-1,action=row["action"],visible=True,flags={"native":True}))
        obs=row["next"]
    else:
        obs=dict(handMode="idle",motor=dict(x=0,y=0),readings=[])
    f=frame(np.frombuffer(base64.b64decode(raw),dtype=RECORD)[0],obs)
    if i:
        f["material"]=dict(layers=data["layers"][i],operations=[path[-1]["action"]["action"]])
    frames[f"1/{i}"]=f
m=dict(id="turnover",sheet=0,kind="interesting",birth=5,score=.5,path=path,events=[],recalls=0)
Path(sys.argv[1]).write_bytes(render(dict(schema=2,arm="full",scripted=True,start=0,end=5,generation=1,items=[m],frames=frames,missing=0,total=1)))
`,
    file,
  ],
  { input: JSON.stringify(main) },
);
const browser = await chromium.launch({ executablePath: process.env.ORIGAMI_CHROMIUM_PATH });
try {
  const page = await browser.newPage({ offline: true });
  if (process.env.OFFLINE_CONTENT) await page.setContent(await readFile(file, 'utf8'));
  else await page.goto(pathToFileURL(file).href);
  await page.locator('.panel summary').first().click();
  assert.equal(await page.locator('#ops0').innerText(), 'Reconstruction unavailable');
  assert.ok(await page.locator('#layer0').isHidden());
  let frontColor;
  for (let i = 1; i <= 5; i++) {
    await page.keyboard.press('Shift+ArrowRight');
    if (i < 3) continue;
    assert.match(await page.locator('#ops0').innerText(), i === 4 ? /1 @ 0, 0 @ 1/ : /0 @ 0, 1 @ 1/);
    // The top layer at x=.5 is flap 1 before turnover and base 0 afterwards.
    const color = await page
      .locator('#layer0')
      .evaluate((c) => Array.from(c.getContext('2d').getImageData(160, 160, 1, 1).data));
    if (i === 3) frontColor = color;
    else if (i === 4) assert.notDeepEqual(color, frontColor);
    else assert.deepEqual(color, frontColor);
    await page.screenshot({ path: join(root, 'frame' + i + '.png') });
  }
  console.log(file);
} finally {
  await browser.close();
}
