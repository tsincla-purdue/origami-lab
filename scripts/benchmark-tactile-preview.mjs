/** Compare local pointer processing on identical paper states in both browser interfaces. */
import assert from 'node:assert/strict';
import {randomBytes, randomUUID} from 'node:crypto';
import {mkdtemp, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {chromium} from 'playwright';
import {preview} from 'vite';
import {createExperiment, createTactileSession, recordFlip, recordMove, recordUnfold} from '../dist/api/index.js';
import {startPilot} from './social-http.mjs';
import {onPaper} from './pilot-browser.mjs';

const matchedOnly = process.argv[2] === '--matched-only';
const alternate = !matchedOnly && process.argv[2] && resolve(process.argv[2]);
const screenshots = matchedOnly && process.argv[3] && resolve(process.argv[3]);
const rounds = Number(process.env.ORIGAMI_PROFILE_ROUNDS ?? 3);
assert(Number.isInteger(rounds) && rounds > 0);
const root = fileURLToPath(new URL('../', import.meta.url));
const directory = await mkdtemp(join(tmpdir(), 'origami-profile-'));
const secret = randomBytes(32).toString('hex');
const secretFile = join(directory, 'secret');
await writeFile(secretFile, secret, {mode:0o600});

function sheet(size) {
  let paper = createExperiment(undefined, size > 0);
  if (!size) return paper;
  for (const x of [.26,.43,.64,.79]) {
    paper = recordMove(paper,{line:[[x,0],[x,1]],side:-1,label:'Fixture crease'});
    assert.equal(paper.attempts.at(-1).validation.status, 'accepted');
    paper = recordUnfold(paper);
  }
  while (paper.attempts.length < size - 2) paper = recordFlip(paper);
  paper = recordMove(paper,{line:[[0,.78],[1,.78]],side:1,label:'Fixture flap'});
  assert.equal(paper.attempts.at(-1).validation.status, 'accepted');
  return paper;
}

let initial = sheet(0), episode = randomUUID(), watched;
const fixture = {
  publicState() {
    return {episode:1, revision:episode, inviteRevision:episode, lease:'profile',
      phase:watched ? 'clydie' : 'human', turn:watched ? 'read-only' : 'human',
      canInvite:false, motorCursor:watched?.length ?? 0, remainingGestures:10,
      ...(watched && {busy:true,response:{gesture:1,start:0,end:watched.length}})};
  },
  scene(_episode, offset) {
    const end = watched?.length ?? 0;
    const motor = watched?.at(-1).feedback.motor ?? {x:0,y:0};
    return {initial, episode, revision:episode, offset, next:end, end, entries:watched?.slice(offset) ?? [],
      material:initial.final, pixelsPerUnit:400, step:.01, sensoryVersion:3, motor,
      handMode:watched ? 'dragging' : 'idle'};
  },
  submit() { throw new Error('The profiling fixture only allows cancelled gestures.'); },
};

function statistics(values) {
  const ordered = [...values].sort((a,b)=>a-b);
  const at = q => Number(ordered[Math.floor(q*(ordered.length-1))].toFixed(2));
  return ordered.length ? {p50:at(.5), p95:at(.95), max:at(1)} : null;
}

async function openFixture(page, url, paper, kind) {
  await page.goto(url);
  if (kind === 'standalone') {
    if (paper.attempts.length) {
      await page.locator('#import-file').setInputFiles({
        name:'fixture.json', mimeType:'application/json', buffer:Buffer.from(JSON.stringify(paper)),
      });
      await page.getByText('Experiment imported and verified by replay.').waitFor();
    }
  } else {
    await page.getByLabel('Pilot access key').fill(secret);
    await page.getByRole('button',{name:'Sign in'}).click();
    await page.waitForFunction(() => document.querySelector('#paper').dataset.turn === 'human');
  }
  await page.locator('#paper').scrollIntoViewIfNeeded();
}

async function matched(browser) {
  const square = createExperiment();
  const vertical = recordMove(square,{line:[[.5,0],[.5,1]],side:-1,label:'Vertical fixture'});
  const diagonal = recordMove(square,{line:[[0,0],[1,1]],side:-1,label:'Diagonal fixture'});
  const flat = recordUnfold(vertical);
  const marker = createTactileSession(flat);
  marker.hand.beginTrace({x:.5,y:0});
  assert.equal(marker.hand.mark().validation.status,'accepted');
  const markedFlap = recordMove(marker.experiment(),{line:[[.5,0],[.5,1]],side:-1,label:'Fold marked fixture'});
  assert.equal(markedFlap.final.facets.length,2);
  const cases = [
    {name:'corner-snap', paper:square, from:[1,0], to:[.008,.005], guide:'.snap-active'},
    {name:'crease-alignment', paper:recordUnfold(diagonal), from:[.64,0], to:[.45,.45], guide:'.constraint-target'},
    {name:'accessible-flap', paper:vertical, from:[0,0], to:[1,0], guide:'.fold-endpoint .paper-facet', previewCount:1},
    {name:'no-grab', paper:square, from:[.43,.48], to:[.52,.54]},
    {name:'mark-opportunity', paper:flat, to:[.5,.004], mark:true},
    {name:'marked-flap', paper:markedFlap, from:[0,0], to:[1,0], guide:'.fold-endpoint .paper-facet', previewCount:1},
  ];
  for (const scenario of cases) {
    initial = scenario.paper;
    episode = randomUUID();
    for (const kind of ['standalone','shared']) {
      const page = await browser.newPage({viewport:{width:1160,height:1060}});
      page.setDefaultTimeout(5000);
      let submissions = 0;
      page.on('request',req=>{if(req.url().endsWith('/api/gesture')) submissions++;});
      try {
        await openFixture(page,`http://127.0.0.1:${kind === 'standalone' ? 19405 : 19406}/`,initial,kind);
        const end = await onPaper(page, ...scenario.to);
        const dots = page.locator('#paper-marks .material-mark');
        if (scenario.mark) {
          if (kind === 'shared') await page.getByLabel('Mark point',{exact:true}).check();
          await page.mouse.move(...end);
          await page.locator(kind === 'shared' ? '.tactile-mark-ready' : '.intersection-ghost').first().waitFor();
          assert.equal(await dots.count(),0);
        } else {
          await page.mouse.move(...await onPaper(page,...scenario.from));
          await page.mouse.down();
          await page.mouse.move(...end,{steps:22});
          if (scenario.guide) await page.locator(scenario.guide).first().waitFor();
          else assert.equal(await page.locator('.fold-endpoint').count(),0);
          if (scenario.previewCount) assert.equal(await page.locator('.fold-endpoint .paper-facet').count(),scenario.previewCount);
          if (scenario.name === 'corner-snap') {
            await page.mouse.move(...await onPaper(page,.012,.006));
            assert(await page.locator('.snap-active').count());
            await page.mouse.move(...await onPaper(page,.32,.19),{steps:8});
            await page.locator('.snap-active').first().waitFor({state:'detached'});
            await page.mouse.move(...end,{steps:8});
            await page.locator('.snap-active').first().waitFor();
          }
        }
        if (screenshots && ['corner-snap','crease-alignment','mark-opportunity'].includes(scenario.name)) {
          await page.screenshot({path:join(screenshots,`${kind}-${scenario.name}.png`)});
        }
        if (scenario.mark && kind === 'standalone') {
          await page.mouse.click(...end);
          await page.getByRole('button',{name:'Mark point',exact:true}).click();
          await dots.first().waitFor();
          assert.equal(Number(await dots.first().getAttribute('cx')),.5);
        }
        if (!scenario.mark) {
          await page.keyboard.press('Escape');
          await page.mouse.up();
          await page.locator('.fold-endpoint').first().waitFor({state:'detached'});
          assert.equal(await page.locator('#paper-art .paper-facet').count(),initial.final.facets.length);
        }
        assert.equal(submissions,0);
        console.log(`${scenario.name} · ${kind} passed`);
      } finally {
        await page.close();
      }
    }
  }
}

async function watchSnap(browser) {
  initial = sheet(0);
  episode = randomUUID();
  const session = createTactileSession(initial);
  const from = {x:1,y:0}, to = {x:.008,y:.005};
  watched = [{command:{kind:'drag', at:from}, feedback:session.hand.beginDrag(from)},
    {command:{kind:'move', at:to}, feedback:session.hand.move(to)}];
  assert(watched.at(-1).feedback.events.some(event => event.kind === 'snap-acquired'));
  const page = await browser.newPage({viewport:{width:1160,height:1060}});
  try {
    await page.goto('http://127.0.0.1:19406/');
    await page.getByLabel('Pilot access key').fill(secret);
    await page.getByRole('button',{name:'Sign in'}).click();
    await page.locator('#paper[data-actor="clydie"] .tactile-snap-landing').waitFor({timeout:5000});
    assert.equal(await page.locator('#paper-art .paper-facet').count(),1);
    assert.equal(await page.locator('.fold-endpoint .paper-facet').count(),2);
    if (screenshots) await page.screenshot({path:join(screenshots,'autonomous-snap.png')});
    console.log('Autonomous recorded snap · shared passed');
  } finally {
    await page.close();
    watched = undefined;
  }
}

async function run(browser, url, paper, kind) {
  const page = await browser.newPage({viewport:{width:1160,height:1060}});
  let submissions = 0;
  page.on('request', request => { if (request.url().endsWith('/api/gesture')) submissions++; });
  await page.addInitScript(() => {
    history.replaceState(null, '', '?profile-tactile');
    window.tactileFrames = [];
    const raf = window.requestAnimationFrame;
    window.requestAnimationFrame = callback => {
      const event = window.event;
      const input = event instanceof PointerEvent && event.type === 'pointermove' &&
        event.buttons && event.target.closest('#paper') ? event.timeStamp : undefined;
      return raf.call(window, ts => {
        if (input === undefined) return callback(ts);
        const start = performance.now();
        const result = callback(ts);
        window.tactileFrames.push({input,start,end:performance.now()});
        return result;
      });
    };
  });
  const latencies = [], frameTimes = [], processing = [], compute = [], render = [];
  try {
    await openFixture(page,url,paper,kind);
    const start = await onPaper(page,1,0);
    const low = await onPaper(page,.012,.008);
    const far = await onPaper(page,.32,.12);
    for (let repeat=0; repeat<rounds; repeat++) {
      await page.mouse.move(...start);
      await page.mouse.down();
      await page.evaluate(() => { window.tactileFrames = []; performance.clearMeasures(); });
      await page.mouse.move(...low,{steps:34});
      await page.mouse.move(...far,{steps:16});
      await page.mouse.move(...low,{steps:16});
      const rows = await page.evaluate(() => {
        const paint = performance.getEntriesByName('tactile:render');
        return window.tactileFrames.map(frame => {
          const {start,end} = frame;
          const slices = paint.filter(entry => entry.startTime >= start && entry.startTime + entry.duration <= end);
          return {...frame, render:slices.length ? slices.reduce((total,entry)=>total+entry.duration,0) : null};
        });
      });
      assert(rows.length >= 40, `${kind} processed only ${rows.length} drag frames`);
      for (const [i,row] of rows.entries()) {
        latencies.push(row.end - row.input);
        processing.push(row.end - row.start);
        if (i) frameTimes.push(row.start - rows[i-1].start);
        if (row.render !== null) {
          render.push(row.render);
          compute.push(Math.max(0,row.end-row.start-row.render));
        }
      }
      await page.keyboard.press('Escape');
      await page.mouse.up();
    }
    assert.equal(submissions,0);
    return {samples:latencies.length, latency:statistics(latencies), frameInterval:statistics(frameTimes),
      processing:statistics(processing), geometryAndValidation:statistics(compute), rendering:statistics(render)};
  } finally {
    await page.close();
  }
}

let browser, standalone, pilot, baseline;
try {
  standalone = await preview({root, preview:{host:'127.0.0.1', port:19405, strictPort:true}});
  pilot = await startPilot(fixture,{port:19406, secretFile, assetsDirectory:resolve(root,'.social-build')});
  if (alternate) baseline = await startPilot(fixture,{port:19407, secretFile, assetsDirectory:alternate});
  browser = await chromium.launch({executablePath:process.env.ORIGAMI_CHROMIUM_PATH});
  if (matchedOnly) {
    await matched(browser);
    await watchSnap(browser);
  }
  const results = [];
  for (const count of matchedOnly ? [] : [0,32,128,220]) {
    initial = sheet(count);
    episode = randomUUID();
    const row = {attempts:initial.attempts.length, facets:initial.final.facets.length, creases:initial.final.creases.length,
      standalone:await run(browser,'http://127.0.0.1:19405/',initial,'standalone'),
      shared:await run(browser,'http://127.0.0.1:19406/',initial,'shared')};
    if (baseline) row.stage272 = await run(browser,'http://127.0.0.1:19407/',initial,'shared');
    results.push(row);
    console.error(`Measured ${row.attempts} attempts, ${row.facets} facets, ${row.creases} creases`);
  }
  if (!matchedOnly) console.log(JSON.stringify({engine:browser.version(), rounds, units:'milliseconds', results}, null, 2));
} finally {
  await browser?.close();
  await Promise.all([pilot?.close(), baseline?.close(),
    standalone && new Promise((done,reject)=>standalone.httpServer.close(err=>err ? reject(err) : done()))]);
  await rm(directory,{recursive:true,force:true});
}
