import {mkdtempSync,rmSync,statSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {test} from 'vitest';
import {gesture,rules,SocialTurns} from './social-turns.mjs';
import {bindingConstraint} from './social-storage.mjs';

test('bounded path compilation keeps endpoints and accepts a single legal action', () => {
  const points = Array.from({length:128},(_,i) => ({x:i/128,y:1}));
  const actual=gesture({kind:'drag',points});
  assert.equal(actual.length,32);
  assert.deepEqual(actual[0],{action:'beginDrag',at:points[0]});
  assert.deepEqual(actual.at(-2),{action:'move',at:points.at(-1)});
  assert.deepEqual(actual.at(-1),{action:'release'});
  assert.deepEqual(gesture({kind:'markAt',at:{x:.5,y:0}}), [{action:'beginTrace',at:{x:.5,y:0}},{action:'mark'}]);
  assert.throws(() => gesture({kind:'move',at:{x:NaN,y:0}}));
  assert.throws(() => gesture({kind:'flip',script:'anything'}));
  assert.throws(() => gesture({kind:'drag',points:[...points,points[0]]}));
});

test('a late invitation defers, claims only the next sheet and expires without a reset', async () => {
  const scratch = mkdtempSync(join(tmpdir(),'social-turns-'));
  const turns = new SocialTurns(scratch,'fixture',{limits:{...rules,idleMs:10}});
  turns.hasCapacity = () => true;
  try {
    const disk={};
    const state={paper:[],motor:{x:0,y:0},handMode:'dragging',commandBudget:4000,physical:220,autonomous:220};
    turns.begin(1,0,disk);
    turns.invite('owner');
    await turns.before({...state,remaining:30},new AbortController().signal);
    const waiting=turns.publicState('owner');
    assert.equal(waiting.deferred,true);
    assert.equal(waiting.lease,undefined);
    turns.end('decision-limit');
    turns.begin(2,250,disk);
    await turns.before({...state,remaining:250,physical:0,autonomous:0},new AbortController().signal);
    const shown=turns.publicState('owner');
    assert.equal(shown.episode,2);
    assert.equal(shown.lease,undefined);
    const pause=turns.before({...state,remaining:249,physical:1,autonomous:1},new AbortController().signal);
    const owned=turns.publicState('owner');
    assert.equal(owned.episode,2);
    assert.equal(owned.turn,'human');
    assert.equal(owned.handMode,'dragging');
    assert.equal(turns.publicState('spectator').lease,undefined);
    assert.throws(() => turns.relinquish('spectator',{lease:owned.lease,episode:2,revision:owned.revision}));
    await pause;
    assert.equal(turns.publicState('owner').lastEnd.reason,'idle-timeout');
    assert.equal(turns.publicState('owner').revision,owned.revision);
  } finally { turns.db.close(); rmSync(scratch,{recursive:true,force:true}); }
});

test('scene pages are epoch-scoped and stop at the published motor boundary', () => {
  const scratch = mkdtempSync(join(tmpdir(),'social-scene-'));
  const turns = new SocialTurns(scratch,'fixture',{presenting:true});
  try {
    turns.begin(1,0,{});
    const entries = Array.from({length:1030},(_,i) => i);
    turns.publishBoundary({physical:4,autonomous:4,motor:{x:0,y:0},handMode:'dragging',
      scene:{initial:{},entries,end:1029,material:{layers:2},step:.01,pixelsPerUnit:400,sensoryVersion:3}});
    const epoch = turns.publicState('viewer').inviteRevision;
    const head = turns.scene(epoch,0);
    assert.equal(head.entries.length,1024);
    assert.deepEqual(head.initial,{});
    assert.equal(head.material,undefined);
    const tail = turns.scene(epoch,1024);
    assert.deepEqual(tail.entries,[1024,1025,1026,1027,1028]);
    assert.deepEqual(tail.material,{layers:2});
    assert.equal(tail.handMode,'dragging');
    assert.throws(() => turns.scene(epoch,1030),{status:400});
    turns.begin(2,250,{});
    assert.throws(() => turns.scene(epoch,0),{status:409});
  } finally { turns.db.close(); rmSync(scratch,{recursive:true,force:true}); }
});

test('the social, lifetime, free-space and working-space limits bind independently', () => {
  const mib = 1024 ** 2;
  const normal = {used:900*mib, limit:4096*mib, social:20*mib, socialLimit:4096*mib, free:5000*mib, minimum:1024*mib};
  assert.equal(bindingConstraint(normal), null);
  assert.equal(bindingConstraint({...normal,socialLimit:80*mib}), 'social');
  assert.equal(bindingConstraint({...normal,limit:1100*mib}), 'lifetime');
  assert.equal(bindingConstraint({...normal,free:1080*mib}), 'filesystem');
  assert.equal(bindingConstraint({...normal,free:1100*mib}), 'working-space');
});

test('invitation counts only social SQLite pages and refreshes them after admission', () => {
  const root = mkdtempSync(join(tmpdir(),'capacity-'));
  const turns = new SocialTurns(root,'fixture');
  try {
    const db = turns.db;
    db.exec('CREATE TABLE ledger (data BLOB); INSERT INTO ledger VALUES (zeroblob(1048576)); CREATE TABLE social_primitives (data BLOB)');
    const bytes = statSync(join(root,'lifetime.sqlite3')).size;
    const mib = 1024 ** 2;
    turns.begin(5,1000,{usedBytes:bytes, limitBytes:4096*mib, minFreeBytes:0, social:{
      pinnedEvidenceBytes:0, detailedSpecimenBytes:0, databaseAndSidecarsBytes:bytes, limitBytes:64*mib+8192,
    }});
    assert.equal(turns.invite('first').status, 'pending');
    turns.pending = undefined;
    db.exec('INSERT INTO social_primitives VALUES (zeroblob(32768))');
    assert.throws(() => turns.invite('second'), error => error.status === 507 && /archive is full/.test(error.message));
    assert.equal(turns.publicState('second').canInvite, false);
  } finally {
    turns.db.close();
    rmSync(root,{recursive:true,force:true});
  }
});
