import {createHash, randomBytes, timingSafeEqual} from 'node:crypto';
import {readFile, stat} from 'node:fs/promises';
import {createServer} from 'node:http';
import {once} from 'node:events';
import {resolve} from 'node:path';
import {ClientError, exact} from './social-turns.mjs';

const opaque = () => randomBytes(32).toString('base64url');
const digest = value => createHash('sha256').update(value).digest();
const assets = {'/':['index.html','text/html; charset=utf-8'], '/pilot.js':['pilot.js','text/javascript; charset=utf-8'],
  '/pilot.css':['pilot.css','text/css; charset=utf-8']};
const sessionIdle = 15 * 60_000, sessionLife = 8 * 60 * 60_000;

async function json(req) {
  if (req.headers['content-type'] !== 'application/json') throw new ClientError(415,'JSON required.');
  const declared = req.headers['content-length'];
  if (declared !== undefined && Number(declared) > 16_384) throw new ClientError(413,'Request too large.');
  let bytes = 0, chunks = [];
  // Drain oversize bodies without keeping them in memory.
  for await (const chunk of req) {
    bytes += chunk.length;
    if (bytes <= 16_384) chunks.push(chunk);
    else { chunks = []; throw new ClientError(413,'Request too large.'); }
  }
  try { return JSON.parse(Buffer.concat(chunks).toString('utf8')); }
  catch { throw new ClientError(400,'Invalid JSON.'); }
}

export async function startPilot(turns, {port, secretFile, assetsDirectory, now = Date.now}) {
  if (!Number.isSafeInteger(port) || port < 1 || port > 65535) throw new Error('Invalid loopback pilot port.');
  const info = await stat(secretFile);
  if (!info.isFile() || info.mode & 0o077 || info.size > 256) throw new Error('Use a private 0600 pilot secret file.');
  const token = (await readFile(secretFile,'utf8')).trim();
  if (!/^[a-f0-9]{64}$/.test(token)) throw new Error('Generate the pilot secret with openssl rand -hex 32.');
  const expected = digest(token);
  const served = new Map();
  for (const [path,[file,type]] of Object.entries(assets)) {
    served.set(path,{type,body:await readFile(resolve(assetsDirectory,file))});
  }
  const allowed = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
  const sessions = new Map();
  const rates = new Map();
  let outstanding = 0;
  function limit(key, cap, period) {
    const time = now();
    let entry = rates.get(key);
    if (!entry || time >= entry.until) {
      entry = {remaining:cap,until:time+period};
      rates.set(key,entry);
    }
    if (--entry.remaining < 0) throw new ClientError(429,'Too many requests.');
  }
  function clean() {
    const time = now();
    for (const [key,entry] of rates) if (time >= entry.until) rates.delete(key);
    for (const [key,entry] of sessions) if (time >= entry.expires || time >= entry.idle) sessions.delete(key);
  }
  const server = createServer({requestTimeout:5000,headersTimeout:5000,keepAliveTimeout:3000,maxHeaderSize:8192}, async (req,res) => {
    res.setHeader('Cache-Control','no-store');
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Referrer-Policy','no-referrer');
    res.setHeader('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'");
    function reply(status,data) {
      res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'});
      res.end(JSON.stringify(data));
    }
    if (++outstanding > 16) {
      outstanding--;
      reply(503,{error:'Too many outstanding requests.'});
      return;
    }
    try {
      clean();
      const host = req.headers.host;
      if (!allowed.has(host) || req.headers.forwarded || Object.keys(req.headers).some(k => k.startsWith('x-forwarded-'))) {
        throw new ClientError(403,'Invalid pilot host.');
      }
      limit('all',300,10_000);
      const path = req.url;
      if (req.method === 'GET' && served.has(path)) {
        const file = served.get(path);
        res.writeHead(200,{'Content-Type':file.type});
        res.end(file.body);
        return;
      }
      const mutating = req.method === 'POST';
      if (mutating && req.headers.origin !== `http://${host}`) throw new ClientError(403,'Invalid pilot origin.');
      if (mutating && path === '/api/login') {
        limit('login',8,60_000);
        const input = await json(req);
        exact(input,['secret']);
        if (typeof input.secret !== 'string' || !timingSafeEqual(expected,digest(input.secret))) {
          throw new ClientError(401,'Pilot authentication required.');
        }
        if (sessions.size >= 8) throw new ClientError(503,'Spectator capacity reached.');
        const id = opaque();
        const session = {csrf:opaque(),expires:now()+sessionLife,idle:now()+sessionIdle,mutations:new Map()};
        sessions.set(id,session);
        res.setHeader('Set-Cookie',`clydie=${id}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${sessionLife/1000}`);
        reply(200,{ok:true});
        return;
      }
      const cookie = /(?:^|;\s*)clydie=([A-Za-z0-9_-]{43})(?:;|$)/.exec(req.headers.cookie ?? '');
      const id = cookie?.[1];
      const session = sessions.get(id);
      if (!session) throw new ClientError(401,'Pilot authentication required.');
      limit(id,40,10_000);
      session.idle = now()+sessionIdle;
      if (req.method === 'GET' && path === '/api/state') {
        reply(200,{...turns.publicState(id),csrf:session.csrf});
        return;
      }
      const motorPage = req.method === 'GET' && /^\/api\/scene\/([a-f0-9-]{36})\/(\d{1,5})$/.exec(path);
      if (motorPage) {
        reply(200,turns.scene(motorPage[1], Number(motorPage[2])));
        return;
      }
      if (req.method === 'GET' && /^\/api\/result\/[a-f0-9-]{36}$/.test(path)) {
        const result = turns.result(path.split('/').at(-1));
        reply(result ? 200 : 404,result ?? {error:'Unknown or unresolved request.'});
        return;
      }
      if (!mutating || !['/api/invite','/api/gesture','/api/relinquish'].includes(path)) {
        throw new ClientError(404,'Unknown pilot route.');
      }
      if (req.headers['x-clydie-csrf'] !== session.csrf) throw new ClientError(403,'Invalid session token.');
      limit(`${id}:mutation`,16,10_000);
      const data = await json(req);
      if (path === '/api/gesture') {
        reply(202,turns.submit(id,data));
        return;
      }
      exact(data,path === '/api/invite' ? ['id','episode','revision'] : ['id','lease','episode','revision']);
      if (typeof data.id !== 'string' || !/^[a-f0-9-]{36}$/.test(data.id)) throw new ClientError(400,'Invalid request ID.');
      if (session.mutations.has(data.id)) {
        reply(202,session.mutations.get(data.id));
        return;
      }
      const state = turns.publicState(id);
      const expectedRevision = path === '/api/invite' ? state.inviteRevision : state.leaseRevision;
      if (!expectedRevision || data.episode !== state.episode || data.revision !== expectedRevision) {
        throw new ClientError(409,'The sheet revision has changed.');
      }
      let result;
      if (path === '/api/invite') result = turns.invite(id);
      else { turns.relinquish(id,{episode:data.episode,revision:data.revision,lease:data.lease}); result = {status:'relinquishing'}; }
      if (session.mutations.size >= 64) session.mutations.delete(session.mutations.keys().next().value);
      session.mutations.set(data.id,result);
      reply(202,result);
    } catch (error) {
      if (res.destroyed) return;
      reply(error instanceof ClientError ? error.status : 503,
        {error:error instanceof ClientError ? error.message : 'The pilot request could not be completed.'});
    } finally {
      outstanding--;
    }
  });
  server.maxConnections = 24;
  server.listen({host:'127.0.0.1',port});
  await once(server,'listening');
  return {address:server.address(),close:() => new Promise(resolveClose => server.close(resolveClose))};
}
