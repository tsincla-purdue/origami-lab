/** Drive a disposable, already running private pilot through the normal browser UI. */
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {chromium} from 'playwright';

const [port, secretFile, screenshot] = process.argv.slice(2);
if (!port || !secretFile) throw new Error('Provide port and the disposable secret file.');
const origin = `http://127.0.0.1:${Number(port)}`;
const secret = (await readFile(secretFile,'utf8')).trim();
const browser = await chromium.launch({executablePath:process.env.ORIGAMI_CHROMIUM_PATH});
try {
  const first = await browser.newPage();
  const second = await browser.newPage();
  const errors = [];
  first.on('pageerror',error => errors.push(error.message));
  await Promise.all([first.goto(origin),second.goto(origin)]);
  async function login(page) {
    await page.getByLabel('Pilot access key').fill(secret);
    await page.getByRole('button',{name:'Sign in'}).click();
    await page.locator('#play').waitFor();
  }
  await Promise.all([login(first),login(second)]);
  const get = page => page.evaluate(async () => (await fetch('/api/state')).json());
  const send = (page,path,data,csrf) => page.evaluate(async ({path,data,csrf}) => {
    const res = await fetch(path,{method:'POST',headers:{'content-type':'application/json','x-clydie-csrf':csrf},
      body:JSON.stringify(data)});
    return {status:res.status,body:await res.json()};
  },{path,data,csrf});
  assert.equal((await fetch(origin+'/api/state')).status,401);
  assert.equal((await fetch(origin+'/api/invite',{method:'POST',headers:{origin:'https://wrong.invalid'}})).status,403);
  const before = await get(first);
  await first.getByRole('button',{name:'Invite Clydie to play'}).click();
  await first.waitForFunction(() => document.querySelector('#status').value.startsWith('Your turn'), undefined, {timeout:90_000});
  const invited = await get(first);
  assert.equal(invited.turn,'human');
  assert(invited.episode === before.episode || invited.episode === before.episode + 1);
  const viewer = await get(second);
  assert.equal(viewer.turn,'read-only');
  assert.equal(viewer.lease,undefined);
  assert.equal((await send(second,'/api/gesture',{id:crypto.randomUUID(),lease:invited.lease,episode:invited.episode,
    revision:invited.revision,gesture:{kind:'flip'}},viewer.csrf)).status,409);
  assert.equal((await send(first,'/api/gesture',{id:crypto.randomUUID(),lease:invited.lease,episode:invited.episode,
    revision:invited.revision,gesture:{kind:'move',at:{x:9,y:0}}},invited.csrf)).status,400);
  if (screenshot) await first.screenshot({path:screenshot});
  await first.getByLabel('Trace',{exact:true}).check();
  const canvas = await first.locator('canvas').boundingBox();
  const at = (x,y) => [canvas.x+(x+1)*canvas.width/3,canvas.y+(2-y)*canvas.height/3];
  await first.mouse.move(...at(.1,.01));
  await first.mouse.down();
  await first.mouse.move(...at(.65,.01),{steps:40});
  await first.mouse.up();
  for (let i=1;i<10;i++) {
    await first.waitForFunction(expected => document.querySelector('#status').value.startsWith('Your turn') &&
      Number(document.querySelector('#moves').textContent) === expected,10-i);
    const state = await get(first);
    assert.equal(state.episode,invited.episode);
    assert.equal(state.autonomous,invited.autonomous+5*i);
    const request = {id:crypto.randomUUID(),lease:state.lease,episode:state.episode,revision:state.revision,
      gesture:{kind:i%2 ? 'flip' : 'unfold'}};
    const accepted = await send(first,'/api/gesture',request,state.csrf);
    assert.equal(accepted.status,202);
    if (i === 1) {
      assert.equal((await send(first,'/api/gesture',request,state.csrf)).status,202);
      assert.equal((await send(first,'/api/gesture',{...request,id:crypto.randomUUID()},state.csrf)).status,409);
    }
  }
  await first.waitForFunction(() => document.querySelector('#feedback').textContent.includes('completed'));
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({browserGestures:10,verifiedExclusiveLease:true,verifiedMalformedAndDuplicate:true,
    autonomousBetweenGestures:5,episode:invited.episode}));
} finally {
  await browser.close();
}
