/** A representative folded-paper gesture through the actual private pilot. */
import assert from 'node:assert/strict';
import {readFile, writeFile} from 'node:fs/promises';
import {chromium} from 'playwright';

const [port, secretFile, evidenceFile, screenshot] = process.argv.slice(2);
if (!port || !secretFile || !evidenceFile) throw new Error('Provide a disposable pilot port, secret file and evidence path.');
const browser = await chromium.launch({executablePath:process.env.ORIGAMI_CHROMIUM_PATH});
try {
  const page=await browser.newPage();
  await page.goto(`http://127.0.0.1:${Number(port)}`);
  await page.getByLabel('Pilot access key').fill((await readFile(secretFile,'utf8')).trim());
  await page.getByRole('button',{name:'Sign in'}).click();
  await page.waitForResponse(async response => new URL(response.url()).pathname === '/api/state' &&
    response.ok() && (await response.json()).autonomous === 24, {timeout: 45_000});
  await page.getByRole('button',{name:'Invite Clydie to play'}).click();
  await page.waitForFunction(() => document.querySelector('#status').value.startsWith('Your turn'));
  await page.getByLabel('Drag',{exact:true}).check();
  const canvas=await page.locator('canvas').boundingBox();
  const at=(x,y)=>[canvas.x+(x+1)*canvas.width/3,canvas.y+(2-y)*canvas.height/3];
  const state = () => page.evaluate(async () => (await fetch('/api/state')).json());
  async function drag(from,to) {
    const {turn, episode, revision, faces, creases, physical} = await state();
    assert.equal(turn, 'human');
    assert(faces?.length, 'A current authoritative sheet must be visible before the pointer gesture.');
    const submitted = page.waitForResponse(response => new URL(response.url()).pathname === '/api/gesture');
    await page.mouse.move(...at(...from));
    await page.mouse.down();
    await page.mouse.move(...at(...to),{steps:16});
    await page.mouse.up();
    const response = await submitted;
    assert.equal(response.status(), 202);
    const request = response.request().postDataJSON();
    assert.equal(request.episode, episode);
    assert.equal(request.revision, revision);
    return {id: request.id, episode, revision, faces, creases, physical};
  }
  // A legal interior grasp should fail. It uses exactly the same physical path as the corner.
  const interior = await drag([.43,.48],[.51,.54]);
  assert.equal(interior.physical, 24);
  await page.waitForFunction(() => document.querySelector('#status').value.startsWith('Your turn') &&
    Number(document.querySelector('#moves').textContent) === 9);
  const fold = await drag([1,0],[.02,.007]);
  await page.waitForFunction(() => document.querySelector('#feedback').textContent.includes('accepted'));
  assert.equal(interior.episode, fold.episode);
  await writeFile(evidenceFile, JSON.stringify({interior, fold}, null, 2) + '\n', {flag: 'wx', mode: 0o600});
  if (screenshot) await page.screenshot({path:screenshot});
  await page.getByRole('button',{name:'Leave turn'}).click();
  console.log('The browser reported an accepted corner drag and recorded its live sheet revision.');
} finally { await browser.close(); }
