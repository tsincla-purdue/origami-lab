/** Disposable browser fixture for an actor transfer, a cancellation and a completed opening. */
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {once} from 'node:events';
import {mkdtemp, rm, writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {chromium} from 'playwright';
import {createExperiment, createTactileSession, replayEpisode, runEpisode} from '../.worldmodel-build/index.js';
import {waitHuman} from './pilot-browser.mjs';
import {startPilot} from './social-http.mjs';
import {SocialTurns} from './social-turns.mjs';

const root = await mkdtemp(join(tmpdir(), 'stage282-pilot-'));
const secret = randomBytes(32).toString('hex'), secretFile = join(root, 'secret');
await writeFile(secretFile, secret, {mode: 0o600});
const socket = createServer().listen({host: '127.0.0.1', port: 0});
await once(socket, 'listening');
const {port} = socket.address();
await new Promise(resolve => socket.close(resolve));
const turns = new SocialTurns(root, 'stage282-fixture', {presenting: true});
const python = process.env.WORLDMODEL_PYTHON ?? 'python';
turns.db.exec(execFileSync(python, ['-c', 'from worldmodel.lifetime_social import SOCIAL_SCHEMA; print(SOCIAL_SCHEMA)'],
  {encoding: 'utf8'}));
turns.db.exec('CREATE TABLE ledger (idx INTEGER PRIMARY KEY)');
turns.begin(1, 0, {usedBytes: 0, limitBytes: 4096 * 1024 ** 2, minFreeBytes: 0,
  social: {limitBytes: 1024 * 1024 ** 2, pinnedEvidenceBytes: 0, detailedSpecimenBytes: 0,
    databaseAndSidecarsBytes: 0}});
const pilot = await startPilot(turns, {port, secretFile, assetsDirectory: resolve('.social-build')});
const stop = new AbortController();
let finish = false;
const paper = createTactileSession(createExperiment());
paper.hand.beginDrag({x: 1, y: 0});
paper.hand.move({x: 0, y: 0});
assert.equal(paper.hand.release().validation?.status, 'accepted');
let choices = 0;
const visible = state => ({...state, paper: state.paper?.facets ?? null});
const run = runEpisode({
  metadata: {type: 'fixture', mechanics: 'resistance', mechanicsVersion: 'opening-refold-v1'},
  async decide() {
    if (finish) return {raw: JSON.stringify({action: 'stop'})};
    return {raw: JSON.stringify({action: choices++ ? 'mark' : 'unfold'})};
  },
}, {maxDecisions: 100, maxCommands: 2048}, paper.experiment(), stop.signal, result => {
  if (result.motorEvidence) {
    turns.primitive({motor: result.motorEvidence, physicalIndex: result.decisionIndex,
      complete: result.complete, observation: result.readings.at(-1),
      outcome: result.readings.at(-1).sense.outcome});
  }
}, undefined, {
  async before(state, signal, relax) {
    if (state.physical === 1) {
      turns.publishBoundary(visible(state));
      while (!turns.pending) await sleep(20, undefined, {signal});
    }
    if (finish) turns.closeEncounter('fixture-complete');
    return turns.before(visible(state), signal, () => visible(relax()));
  },
  async forecast() {},
  present() {},
}, {});
run.catch(() => {});
const browser = await chromium.launch({executablePath: process.env.ORIGAMI_CHROMIUM_PATH});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  await page.goto(`http://127.0.0.1:${port}`);
  await page.getByLabel('Pilot access key').fill(secret);
  await page.getByRole('button', {name: 'Sign in'}).click();
  await page.waitForFunction(() => document.querySelector('#paper').dataset.tension === 'true');
  await page.getByRole('button', {name: 'Invite Clydie to play'}).click();
  await waitHuman(page, 10);
  assert.equal(await page.locator('#paper').getAttribute('data-tension'), 'false');
  await page.getByRole('button', {name: 'Unfold', exact: true}).click();
  await waitHuman(page, 9);
  await page.getByRole('button', {name: 'Pull again'}).waitFor();
  assert.match(await page.locator('#feedback').textContent(), /Flap under tension/);
  await page.getByRole('button', {name: 'Let settle'}).click();
  await waitHuman(page, 8);
  assert.equal(await page.locator('#paper').getAttribute('data-tension'), 'false');
  await page.getByRole('button', {name: 'Unfold', exact: true}).click();
  await waitHuman(page, 7);
  await page.getByRole('button', {name: 'Pull again'}).click();
  await waitHuman(page, 6);
  const state = await page.evaluate(async () => (await fetch('/api/state')).json());
  assert.equal(state.faces.length, 1);
  assert.deepEqual(errors, []);
  finish = true;
  await page.getByRole('button', {name: 'Leave turn'}).click();
  const captured = await run;
  assert.equal(captured.experiment.final.foldCount, 0);
  assert.deepEqual(captured.openingRelaxations, [1]);
  assert.equal(replayEpisode(captured).status, 'verified');
  console.log(JSON.stringify({actorTransferClearedTension: true, cancelledOpening: true, openedOnSecondPull: true,
    verifiedMotorReplay: true, humanGestures: 4}));
} finally {
  stop.abort();
  await run.catch(() => {});
  await browser.close();
  await pilot.close();
  turns.db.close();
  await rm(root, {recursive: true, force: true});
}
