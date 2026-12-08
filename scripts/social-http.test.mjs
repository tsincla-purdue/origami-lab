import assert from 'node:assert/strict';
import {randomBytes} from 'node:crypto';
import {once} from 'node:events';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {createServer,request} from 'node:http';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {test} from 'vitest';
import {startPilot} from './social-http.mjs';

test('pilot binds loopback and enforces session, origin, CSRF, routes and rate limits', async () => {
  const root=await mkdtemp(join(tmpdir(),'clydie-http-'));
  const socket=createServer().listen({host:'127.0.0.1',port:0});
  await once(socket,'listening');
  const {port}=socket.address();
  await new Promise(resolve=>socket.close(resolve));
  const origin=`http://127.0.0.1:${port}`;
  const secret=randomBytes(32).toString('hex');
  const path=join(root,'secret');
  await writeFile(path,secret,{mode:0o600});
  for (const name of ['index.html','pilot.js','pilot.css']) await writeFile(join(root,name),'fixture');
  // The HTTP boundary is the subject of this test. No worker or simulation is started.
  let gestures=0;
  const turns={publicState:()=>({phase:'human'}),scene:(episode,offset)=>({episode,offset}),submit:()=>{gestures++;return {status:'pending'};}};
  const pilot=await startPilot(turns,{port,secretFile:path,assetsDirectory:root});
  try {
    assert.equal(pilot.address.address,'127.0.0.1');
    const unauth=await fetch(origin+'/api/state');
    assert.equal(unauth.status,401);
    const scene='/api/scene/aaaa1111-1111-1111-1111-111111111111/12';
    assert.equal((await fetch(origin+scene)).status,401);
    assert.equal(unauth.headers.get('access-control-allow-origin'),null);
    const foreign=await new Promise((resolve,reject)=>{
      const client=request(origin+'/api/state',{headers:{Host:'other.invalid'}},response=>{
        response.resume(); resolve(response.statusCode);
      });
      client.on('error',reject);
      client.end();
    });
    assert.equal(foreign,403);
    const rejected=await fetch(origin+'/api/login',{method:'POST',headers:{origin:'https://elsewhere.invalid',
      'content-type':'application/json'},body:JSON.stringify({secret})});
    assert.equal(rejected.status,403);
    const post=(route,body,more={})=>fetch(origin+route,{method:'POST',headers:{origin,
      'content-type':'application/json',...more},body:JSON.stringify(body)});
    const login=await post('/api/login',{secret});
    assert.equal(login.status,200);
    const cookie=login.headers.get('set-cookie').split(';',1)[0];
    assert.match(login.headers.get('set-cookie'),/HttpOnly; SameSite=Strict/);
    assert.equal((await post('/api/gesture',{}, {cookie})).status,403);
    const state=await (await fetch(origin+'/api/state',{headers:{cookie}})).json();
    const authorized={cookie,'x-clydie-csrf':state.csrf};
    assert.equal((await fetch(origin+'/.git/config',{headers:{cookie}})).status,404);
    const page=await (await fetch(origin+scene,{headers:{cookie}})).json();
    assert.equal(page.offset,12);
    assert.equal((await post('/api/admin',{},authorized)).status,404);
    assert.equal((await post('/api/gesture',{text:'x'.repeat(20_000)},authorized)).status,413);
    assert.equal((await post('/api/gesture',{},authorized)).status,202);
    assert.equal(gestures,1);
    const exhausted = await Promise.all(Array.from({length:15},()=>post('/api/gesture',{},authorized)));
    assert(exhausted.some(response=>response.status===429));
  } finally {
    await pilot.close();
    await rm(root,{recursive:true,force:true});
  }
});
