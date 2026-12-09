/** Exercise layered paper in the real pilot with a deterministic, motor-only test controller. */
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile, mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {chromium} from 'playwright';
import {compactExperiment, createExperiment, createTactileSession, importExperiment, replayEpisode, runEpisode, surfaces} from '../.worldmodel-build/index.js';
import {startPilot} from './social-http.mjs';
import {SocialTurns} from './social-turns.mjs';
import {onPaper, waitHuman} from './pilot-browser.mjs';

const [port, secretFile, interpreter, screenshot] = process.argv.slice(2);
if (!port || !secretFile || !interpreter) throw new Error('Supply a disposable pilot port, secret and Python.');
const directory = await mkdtemp(join(tmpdir(),'layered-pilot-'));
const stop = new AbortController();
let turns, pilot, browser, page, playing;
try {
  execFileSync(interpreter,['-c',`import sqlite3,sys\nfrom worldmodel.lifetime_social import SOCIAL_SCHEMA\nwith sqlite3.connect(sys.argv[1]) as db: db.executescript(SOCIAL_SCHEMA)`, join(directory,'lifetime.sqlite3')]);
  const seed = createTactileSession(createExperiment(undefined, true));
  seed.hand.beginDrag({x:1,y:0});
  seed.hand.move({x:.008,y:.005});
  assert.equal(seed.hand.release().validation.status,'accepted');
  assert.equal(seed.experiment().final.facets.length,2);
  turns = new SocialTurns(directory,'disposable-layers',{presenting:true});
  turns.hasCapacity = () => true;
  turns.begin(1,0,{});
  pilot = await startPilot(turns,{port:Number(port),secretFile,
    assetsDirectory:fileURLToPath(new URL('../.social-build/',import.meta.url))});
  let moves = 0;
  const visible = boundary => ({...boundary,paper:boundary.paper && surfaces(boundary.paper)});
  const play = (initial, origin) => runEpisode({metadata:{type:'worldmodel'},async decide() {
    return {raw:JSON.stringify({action:'move',at:{x:.4 + ((moves++) % 2) * .04,y:.35}})};
  }}, {maxDecisions:60,maxCommands:4096,trajectoryLimit:4096,step:.01}, initial, stop.signal,
  result => {
    if (!result.motorEvidence) return;
    const last = result.readings.at(-1);
    turns.primitive({physicalIndex:result.decisionIndex,action:result.action,motor:result.motorEvidence,complete:result.complete,
      observation:{handMode:last.handMode},outcome:last.sense.outcome});
  }, undefined, {present:boundary=>turns.publishBoundary(visible(boundary)),forecast:async()=>{},async before(boundary,signal) {
    if (!boundary.physical) {
      turns.publishBoundary(visible(boundary));
      while (!turns.pending) await sleep(25,undefined,{signal});
    }
    return turns.before(visible(boundary),signal);
  }}, {origin});
  playing = play(seed.experiment());
  playing.catch(() => {});
  browser = await chromium.launch({executablePath:process.env.ORIGAMI_CHROMIUM_PATH});
  page = await browser.newPage();
  page.setDefaultTimeout(12_000);
  await page.goto(`http://127.0.0.1:${port}`);
  await page.getByLabel('Pilot access key').fill((await readFile(secretFile,'utf8')).trim());
  await page.getByRole('button',{name:'Sign in'}).click();
  await page.getByRole('button',{name:'Invite Clydie to play'}).click();
  await waitHuman(page,10);
  assert.equal(await page.locator('#paper-art .paper-facet').count(),2);
  await page.getByRole('checkbox',{name:'Show layer outlines'}).check();
  assert.equal(await page.locator('.layer-outline .paper-facet').count(),2);
  await page.mouse.move(...await onPaper(page,0,0));
  await page.mouse.down();
  await page.waitForFunction(() => document.querySelector('#paper').dataset.hand === 'dragging');
  await page.mouse.move(...await onPaper(page,1,0),{steps:16});
  await page.locator('.fold-endpoint .paper-facet').first().waitFor();
  if (screenshot) await page.screenshot({path:screenshot});
  const response = page.waitForResponse(r=>new URL(r.url()).pathname==='/api/gesture');
  await page.mouse.up();
  assert.equal((await response).status(),202);
  await waitHuman(page,9);
  assert.equal(await page.locator('#paper-art .paper-facet').count(),1);
  await page.getByLabel('Mark point',{exact:true}).check();
  await page.mouse.move(...await onPaper(page,.5,.004));
  await page.locator('#paper-preview .tactile-mark-ready').waitFor({timeout:2500});
  assert.equal(await page.locator('#paper-marks .material-mark').count(),0);
  if (screenshot) await page.screenshot({path:screenshot.replace(/\.png$/, '-mark-ready.png')});
  await page.mouse.down();
  assert.equal(await page.locator('#paper-marks .material-mark').count(),0);
  const marked = page.waitForResponse(r=>new URL(r.url()).pathname==='/api/gesture');
  await page.mouse.up();
  assert.equal((await marked).status(),202);
  await waitHuman(page,8);
  await page.locator('#paper-marks .material-mark.mark-confirmed').waitFor();
  await page.mouse.move(...await onPaper(page,.4,.15));
  await page.locator('.tactile-mark-unavailable').waitFor();
  await page.mouse.move(...await onPaper(page,.5,.004));
  await page.locator('.tactile-mark-existing').waitFor();
  assert.equal(await page.locator('.tactile-mark-ready').count(),0);
  if (screenshot) await page.screenshot({path:screenshot.replace(/\.png$/, '-mark-confirmed.png')});
  // Fold the marked paper again so both the fold and the mark must cross the boundary.
  await page.getByLabel('Drag',{exact:true}).check();
  await page.mouse.move(...await onPaper(page,1,0));
  await page.mouse.down();
  await page.mouse.move(...await onPaper(page,.008,.005),{steps:16});
  const folded = page.waitForResponse(r=>new URL(r.url()).pathname==='/api/gesture');
  await page.mouse.up();
  assert.equal((await folded).status(),202);
  await waitHuman(page,7);
  assert.equal(await page.locator('#paper-art .paper-facet').count(),2);
  await page.getByRole('button',{name:'Leave turn'}).click();
  const episode = await playing;
  assert.equal(replayEpisode(episode).status,'verified');
  assert.equal(episode.experiment.attempts.at(-3).operation,'unfold');
  assert.equal(episode.experiment.attempts.at(-2).operation,'mark');
  assert.equal(episode.experiment.attempts.at(-2).validation.status,'accepted');
  assert.equal(episode.experiment.final.facets.length,2);
  assert.equal(episode.experiment.final.marks.length,1);
  turns.end('decision-limit');

  turns.begin(2,60,{}, {start:0,remaining:940});
  const saved = JSON.parse(JSON.stringify({experiment:compactExperiment(episode.experiment), hand:episode.material.end}));
  playing = play(importExperiment(JSON.stringify(saved.experiment)), saved.hand);
  playing.catch(() => {});
  await page.waitForFunction(epoch => document.querySelector('#paper').dataset.epoch === epoch, turns.episode.nonce);
  const invited = page.waitForResponse(r=>new URL(r.url()).pathname==='/api/invite');
  await page.getByRole('button',{name:'Invite Clydie to play'}).click();
  assert.equal((await invited).status(),202);
  await waitHuman(page,10);
  assert.equal(await page.locator('#paper-art .paper-facet').count(),2);
  const origin = await page.evaluate(async () => {
    const state = await (await fetch('/api/state')).json();
    return (await (await fetch(`/api/scene/${state.inviteRevision}/0`)).json());
  });
  assert.equal(origin.material.marks.length,1);
  assert.deepEqual(origin.material, JSON.parse(JSON.stringify(episode.experiment.final)));

  await page.mouse.move(...await onPaper(page,0,0));
  await page.mouse.down();
  await page.mouse.move(...await onPaper(page,1,0),{steps:16});
  await page.locator('.fold-endpoint .paper-facet').first().waitFor();
  const openedMarked = page.waitForResponse(r=>new URL(r.url()).pathname==='/api/gesture');
  await page.mouse.up();
  assert.equal((await openedMarked).status(),202);
  await waitHuman(page,9);
  assert.equal(await page.locator('#paper-art .paper-facet').count(),1);
  const dot = page.locator('#paper-marks .material-mark');
  await dot.waitFor();
  const unfoldedX = Number(await dot.getAttribute('cx'));
  const unfoldedY = Number(await dot.getAttribute('cy'));
  const flipped = page.waitForResponse(r=>new URL(r.url()).pathname==='/api/gesture');
  await page.getByRole('button',{name:'Flip over'}).click();
  assert.equal((await flipped).status(),202);
  await waitHuman(page,8);
  await dot.waitFor();
  assert(Math.abs(unfoldedX + Number(await dot.getAttribute('cx')) - 1) < 1e-9);
  assert.equal(Number(await dot.getAttribute('cy')),unfoldedY);
  await page.getByRole('button',{name:'Leave turn'}).click();
  const continued = await playing;
  assert.equal(replayEpisode(continued).status,'verified');
  assert.deepEqual(continued.initial.final,episode.experiment.final);
  assert.equal(continued.experiment.attempts.at(-2).operation,'unfold');
  assert.equal(continued.experiment.attempts.at(-1).operation,'flip');
  assert.deepEqual(continued.experiment.final.marks,episode.experiment.final.marks);
  console.log('Browser fold and mark persisted across the boundary. Unfolding and flipping preserved the mark and replay verified.');
} catch (error) {
  if (page) {
    console.error(await page.locator('#feedback').textContent().catch(() => ''));
    if (screenshot) await page.screenshot({path:`${screenshot}.failure.png`}).catch(() => {});
  }
  throw error;
} finally {
  stop.abort();
  await playing?.catch(() => {});
  await browser?.close();
  await pilot?.close();
  turns?.db.close();
  await rm(directory,{recursive:true,force:true});
}
