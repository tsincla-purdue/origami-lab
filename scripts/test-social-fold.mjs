/** Browser fixture for the paced live mirror, genuine folds, and human evidence. */
import assert from 'node:assert/strict';
import {readFile, writeFile} from 'node:fs/promises';
import {chromium} from 'playwright';
import {onPaper, waitHuman} from './pilot-browser.mjs';

const [port, secretFile, evidenceFile, screenshot] = process.argv.slice(2);
if (!port || !secretFile || !evidenceFile) throw new Error('Provide a disposable pilot port, secret and evidence path.');
const browser = await chromium.launch({executablePath:process.env.ORIGAMI_CHROMIUM_PATH});
const page = await browser.newPage({hasTouch:true});
page.setDefaultTimeout(12_000);
try {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  let gestureRequests = 0;
  page.on('request', request => { if (new URL(request.url()).pathname === '/api/gesture') gestureRequests++; });
  await page.goto(`http://127.0.0.1:${Number(port)}`);
  await page.getByLabel('Pilot access key').fill((await readFile(secretFile,'utf8')).trim());
  await page.getByRole('button',{name:'Sign in'}).click();
  await page.waitForResponse(async response => new URL(response.url()).pathname === '/api/state' &&
    response.ok() && (await response.json()).autonomous === 24, {timeout: 45_000});
  await page.getByRole('button',{name:'Invite Clydie to play'}).click();
  await waitHuman(page, 10);
  const state = () => page.evaluate(async () => (await fetch('/api/state')).json());
  const scene = page.locator('#paper');
  const change = (...to) => onPaper(page, ...to).then(point => page.mouse.move(...point,{steps:16}));
  const first = await state();
  assert.equal(first.physical, 24);

  // Drive real touch events through Chromium's pointer adapter and cancel on a live preview.
  const touch = await page.context().newCDPSession(page);
  const touchAt = async (type, x, y) => {
    const [a,b] = await onPaper(page, x, y);
    await touch.send('Input.dispatchTouchEvent', {type, touchPoints:[{x:a,y:b}]});
  };
  await touchAt('touchStart',1,0);
  await touchAt('touchMove',.008,.005);
  await page.locator('.fold-endpoint .paper-facet').first().waitFor();
  await touch.send('Input.dispatchTouchEvent', {type:'touchCancel',touchPoints:[]});
  await page.locator('.fold-endpoint').waitFor({state:'detached'});
  assert.equal(gestureRequests,0);
  assert.equal((await state()).revision,first.revision);
  assert.equal((await state()).remainingGestures,10);

  // Pen follows the same local tactile path and can cancel without a submission.
  const pen = async (type, x, y) => {
    const [a,b] = await onPaper(page, x, y);
    await touch.send('Input.dispatchMouseEvent', {type,x:a,y:b,pointerType:'pen',button:'left',
      buttons:type === 'mouseReleased' ? 0 : 1,clickCount:1});
  };
  await pen('mousePressed',1,0);
  await pen('mouseMoved',.008,.005);
  await page.locator('.tactile-snap-landing').waitFor();
  await page.keyboard.press('Escape');
  await pen('mouseReleased',.008,.005);
  await page.locator('.tactile-snap-landing').waitFor({state:'detached'});
  assert.equal(gestureRequests,0);
  assert.equal((await state()).revision,first.revision);

  // A rejected stale submission never spends a move. It also forces a fresh host alignment.
  await page.route('**/api/gesture', async route => {
    const posted = route.request().postDataJSON();
    await route.continue({postData:{...posted,revision:`${first.inviteRevision}:0`}});
  }, {times:1});
  await page.mouse.click(...await onPaper(page,1,0));
  await page.waitForFunction(() => document.querySelector('#feedback').textContent.includes('Synchronizing with the host'));
  await waitHuman(page,10);
  assert.equal((await state()).revision,first.revision);

  async function drag(from,to, inspect) {
    const {turn, episode, revision, faces, creases, physical} = await state();
    assert.equal(turn,'human');
    assert(faces?.length);
    await page.mouse.move(...await onPaper(page, ...from));
    await page.mouse.down();
    await change(...to);
    await inspect();
    const submitted = page.waitForResponse(response => new URL(response.url()).pathname === '/api/gesture');
    await page.mouse.up();
    const response = await submitted;
    assert.equal(response.status(),202);
    const request = response.request().postDataJSON();
    assert.equal(request.episode,episode);
    assert.equal(request.revision,revision);
    return {id:request.id,episode,revision,faces,creases,physical};
  }

  const interior = await drag([.43,.48],[.51,.54], async () => {
    await page.waitForFunction(() => /no accessible grab/i.test(document.querySelector('#feedback').textContent));
    assert.equal(await page.locator('.fold-endpoint').count(),0);
  });
  await waitHuman(page,9);
  let previewFacets;
  const fold = await drag([1,0],[.008,.005],async () => {
    await page.locator('.tactile-snap-landing').waitFor();
    await change(.012,.006);
    await page.waitForFunction(() => document.querySelector('#paper').dataset.snap === 'true');
    assert.equal(await page.locator('.tactile-snap-landing').count(),1);
    const crease = page.locator('.preview-line').first();
    await crease.waitFor({state:'attached'});
    assert.notEqual(await crease.evaluate(line => getComputedStyle(line).stroke),'none');
    await page.locator('.fold-endpoint .paper-facet').first().waitFor();
    await change(.18,.18);
    await page.waitForFunction(() => document.querySelector('#paper').dataset.snap === 'false' &&
      document.querySelector('#feedback').textContent.includes('Snap released'));
    assert.equal(await page.locator('.tactile-snap-landing').count(),0);
    await change(.008,.005);
    await page.locator('.snap-active').first().waitFor();
    previewFacets = await page.locator('.fold-endpoint .paper-facet').evaluateAll(nodes => nodes.map(el => {
      const matrix = el.transform.baseVal.getItem(0).matrix;
      return Array.from(el.points, p => {
        const {x,y} = new DOMPoint(p.x,p.y).matrixTransform(matrix);
        return {x,y};
      });
    }));
    assert(previewFacets.length > 1);
    if (screenshot) await page.screenshot({path:screenshot});
    await page.evaluate(() => {
      window.played = [];
      const svg = document.querySelector('#paper');
      new MutationObserver(() => {
        if (document.querySelector('#status').value !== 'Watching Clydie respond') return;
        const hand = svg.querySelector('.motor-hand');
        if (hand) window.played.push([Number(svg.dataset.cursor), Number(hand.getAttribute('cx')), Number(hand.getAttribute('cy'))]);
      }).observe(svg,{attributes:true,attributeFilter:['data-cursor']});
    });
  });
  await page.getByRole('button',{name:'Skip response'}).waitFor();
  await page.waitForFunction(() => new Set(window.played.map(frame=>frame[0])).size >= 3);
  await page.getByRole('button',{name:'Skip response'}).click();
  await waitHuman(page,8);
  await page.waitForFunction(() => document.querySelector('#feedback').textContent.includes('Accepted.'));
  const after = await state();
  const played = await page.evaluate(() => window.played);
  const playback = await page.evaluate(({key,start}) => fetch(`/api/scene/${key}/${start}`).then(r=>r.json()),
    {key:after.inviteRevision,start:after.response.start});
  const unique = new Set();
  for (const [cursor,x,y] of played) {
    const frame = playback.entries[cursor-playback.offset-1];
    if (!frame) continue;
    assert.deepEqual({x,y},frame.feedback.motor);
    unique.add(cursor);
  }
  assert(unique.size >= 3);
  assert.equal(after.autonomous, first.autonomous+10);
  assert.equal(interior.episode,fold.episode);

  // Retained creases remain visible after the response, even if Clydie opens the fold.
  await page.getByRole('button',{name:'Crease pattern'}).click();
  const retainedCrease = page.locator('#paper-art .crease').first();
  await retainedCrease.waitFor({state:'attached'});
  assert.notEqual(await retainedCrease.evaluate(line => getComputedStyle(line).stroke),'none');
  await page.getByRole('button',{name:'Folded'}).click();
  await waitHuman(page,8);
  assert.equal(gestureRequests,3);
  await writeFile(evidenceFile, JSON.stringify({interior,fold,previewFacets,matchedPlaybackFrames:unique.size},null,2)+'\n',{flag:'wx',mode:0o600});
  await page.getByRole('button',{name:'Leave turn'}).click();
  assert.deepEqual(errors,[]);
  console.log('Verified tactile previews, cancellation, stale reconciliation and bounded autonomous playback in Chromium.');
} catch (error) {
  const visible = await page.evaluate(() => ({status:document.querySelector('#status')?.value,
    feedback:document.querySelector('#feedback')?.textContent,
    paper:{...document.querySelector('#paper')?.dataset}})).catch(() => ({}));
  console.error(JSON.stringify(visible));
  if (screenshot) await page.screenshot({path:`${screenshot}.failure.png`}).catch(() => {});
  throw error;
} finally { await browser.close(); }
