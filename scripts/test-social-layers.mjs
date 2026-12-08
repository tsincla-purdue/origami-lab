/** Exercise layered paper in the real pilot with a deterministic, motor-only test controller. */
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile, mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {chromium} from 'playwright';
import {createExperiment, createTactileSession, replayEpisode, runEpisode, surfaces} from '../.worldmodel-build/index.js';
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
  const seed = createTactileSession(createExperiment());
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
  playing = runEpisode({metadata:{type:'worldmodel'},async decide() {
    return {raw:JSON.stringify({action:'move',at:{x:.4 + ((moves++) % 2) * .04,y:.35}})};
  }}, {maxDecisions:60,maxCommands:4096,trajectoryLimit:4096,step:.01}, seed.experiment(), stop.signal,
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
  }});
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
  await page.mouse.down();
  await page.locator('#paper-marks .material-mark').waitFor();
  const marked = page.waitForResponse(r=>new URL(r.url()).pathname==='/api/gesture');
  await page.mouse.up();
  assert.equal((await marked).status(),202);
  await waitHuman(page,8);
  await page.locator('#paper-marks .material-mark').waitFor();
  await page.getByRole('button',{name:'Leave turn'}).click();
  const episode = await playing;
  assert.equal(replayEpisode(episode).status,'verified');
  assert.equal(episode.experiment.attempts.at(-2).operation,'unfold');
  assert.equal(episode.experiment.attempts.at(-1).operation,'mark');
  assert.equal(episode.experiment.attempts.at(-1).validation.status,'accepted');
  console.log('The browser opened a multilayer flap and marked the retained intersection through canonical tactile replay.');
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
