/** Submit one authorized gesture to an already running disposable pilot. */
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';

const [port, secretFile] = process.argv.slice(2);
if (!port || !secretFile) throw new Error('Provide a disposable pilot port and secret path.');
const origin = `http://127.0.0.1:${Number(port)}`;
const secret = (await readFile(secretFile,'utf8')).trim();
let cookie;
async function get(path, body, csrf) {
  const res = await fetch(origin+path,{headers:{...(cookie && {cookie}),
    ...(body && {origin,'content-type':'application/json','x-clydie-csrf':csrf ?? ''})},
    ...(body && {method:'POST',body:JSON.stringify(body)})});
  if (path === '/api/login') cookie=res.headers.get('set-cookie')?.split(';',1)[0];
  return [res.status,await res.json()];
}
assert.equal((await get('/api/login',{secret}))[0],200);
const [,first] = await get('/api/state');
assert.equal((await get('/api/invite',{id:crypto.randomUUID(),episode:first.episode,
  revision:first.inviteRevision},first.csrf))[0],202);
let state;
for (let i=0;i<100;i++) {
  [,state]=await get('/api/state');
  if (state?.turn === 'human') break;
  await delay(250);
}
assert.equal(state?.turn,'human');
const id=crypto.randomUUID();
const gesture = process.env.CLYDIE_TEST_GESTURE === 'trace'
  ? {kind:'trace',points:[{x:.1,y:.01},{x:.2,y:.01},{x:.3,y:.01}]} : {kind:'flip'};
const data={id,episode:state.episode,revision:state.revision,lease:state.lease,gesture};
assert.equal((await get('/api/gesture',data,state.csrf))[0],202);
let result;
for (let i=0;i<50;i++) {
  [,result]=await get('/api/result/'+id);
  if (result?.status === 'executed') break;
  await delay(120);
}
assert.equal(result?.status,'executed');
assert.equal(result?.primitives,1);
console.log(JSON.stringify({episode:state.episode,id,acknowledged:true}));
if (process.env.CLYDIE_TEST_RELINQUISH === '1') {
  const [,current] = await get('/api/state');
  assert.equal((await get('/api/relinquish',{id:crypto.randomUUID(),episode:current.episode,
    revision:current.leaseRevision,lease:current.lease},current.csrf))[0],202);
}
