import {createHash, randomUUID} from 'node:crypto';
import {join} from 'node:path';
import {DatabaseSync} from 'node:sqlite';
import {capacityMessages, currentCapacity} from './social-storage.mjs';
import {gestureActions, MAX_GESTURE_COMMANDS, MAX_POINTER_SAMPLES} from '../src/social/gesture-plan.ts';

export const rules = Object.freeze({autonomousBout: 5, gestures: 10, primitives: MAX_GESTURE_COMMANDS, idleMs: 120_000,
  encounterMs: 600_000, pendingMs: 120_000});
const uuid = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const positioned = new Set(['beginTrace', 'beginDrag', 'move']);
const single = new Set([...positioned, 'release', 'mark', 'flip', 'unfold']);
const hash = value => createHash('sha256').update(value).digest('hex');

export class ClientError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export function exact(value, names) {
  if (!value || typeof value !== 'object' || Array.isArray(value) ||
      Object.keys(value).length !== names.length || names.some(name => !Object.hasOwn(value, name))) {
    throw new ClientError(400, 'Invalid request fields.');
  }
}

function point(value) {
  exact(value, ['x','y']);
  if (![value.x,value.y].every(n => typeof n === 'number' && Number.isFinite(n) && n >= -1 && n <= 2)) {
    throw new ClientError(400, 'The point is outside the motor workspace.');
  }
  return {x:value.x,y:value.y};
}

export function gesture(value) {
  if (value?.kind === 'markAt') {
    exact(value,['kind','at']);
    return gestureActions({kind:'markAt',at:point(value.at)});
  }
  if (single.has(value?.kind)) {
    const at = positioned.has(value.kind);
    exact(value, at ? ['kind','at'] : ['kind']);
    return gestureActions({kind:value.kind, ...(at && {at:point(value.at)})});
  }
  exact(value,['kind','points']);
  if (!['drag','trace'].includes(value.kind) || !Array.isArray(value.points) ||
      !value.points.length || value.points.length > MAX_POINTER_SAMPLES) throw new ClientError(400, 'Invalid pointer gesture.');
  return gestureActions({kind:value.kind,points:value.points.map(point)});
}

export class SocialTurns {
  constructor(root, lineage, {enabled = true, clock = Date.now, limits = rules, presenting = false} = {}) {
    this.root = root;
    this.lineage = lineage;
    this.clock = clock;
    this.rules = limits;
    this.enabled = enabled;
    this.presenting = presenting;
    this.phase = 'unavailable';
    this.db = new DatabaseSync(join(root,'lifetime.sqlite3'));
    this.db.exec('PRAGMA synchronous=FULL; PRAGMA busy_timeout=3000');
  }

  begin(index, start, disk, paper) {
    this.closeEncounter('episode-boundary');
    this.episode = {index, start, nonce: randomUUID(), gestures: 0, encounters: []};
    this.snapshot = undefined;
    this.boundaryState = undefined;
    this.response = undefined;
    this.revision = undefined;
    this.disk = disk;
    this.paper = paper && {age:start-paper.start, decisions:start-paper.start+paper.remaining};
    this.capacityMessage = capacityMessages[disk?.social?.bindingConstraint];
    this.phase = 'clydie';
  }

  publicState(session) {
    const details = this.snapshot ?? {};
    const owner = this.lease?.owner === session && this.lease;
    const pending = this.pending?.owner === session;
    if (pending && this.snapshot) this.pending.observedEpisode = this.episode.index;
    return {lineage:this.lineage, episode:this.episode?.index ?? null, revision:this.revision,
      inviteRevision:this.episode?.nonce ?? null, phase:this.phase, pending:Boolean(this.pending), deferred:Boolean(pending && this.pending.deferred),
      busy:Boolean(this.lease), canInvite:this.enabled && this.phase === 'clydie' && !this.pending && !this.lease && !this.capacityMessage,
      invitationMessage:this.capacityMessage ?? null,
      ...(this.paper && {sheet:{age:this.paper.age + (this.snapshot?.autonomous ?? 0), decisions:this.paper.decisions}}),
      ...(owner ? {lease:owner.secret, leaseRevision:owner.id, remainingGestures:this.rules.gestures-owner.gestures, encounter:owner.id} : {}),
      turn:owner && this.phase === 'human' && !this.active ? 'human' : 'read-only',
      lastEnd:this.lastEnd ?? null, response:this.response ?? null, ...details};
  }

  scene(episode, offset) {
    const boundary = this.boundaryState;
    const scene = boundary?.scene;
    if (!scene || episode !== this.episode.nonce) throw new ClientError(409,'The sheet has changed.');
    if (!Number.isSafeInteger(offset) || offset < 0 || offset > scene.end) throw new ClientError(400,'Invalid motor cursor.');
    const next = Math.min(offset + 1024, scene.end);
    return {episode, revision:this.revision, offset, next, end:scene.end, entries:scene.entries.slice(offset,next),
      ...(offset === 0 && {initial:scene.initial, origin:scene.origin, step:scene.step, pixelsPerUnit:scene.pixelsPerUnit,
        sensoryVersion:scene.sensoryVersion, ...(scene.mechanics && {mechanics:scene.mechanics}),
        ...(scene.mechanicsVersion && {mechanicsVersion:scene.mechanicsVersion})}),
      ...(scene.openingRelaxations && {openingRelaxations:scene.openingRelaxations.filter(i => i >= offset && i <= next)}),
      ...(next === scene.end && {material:scene.material, motor:boundary.motor, handMode:boundary.handMode,
        ...(boundary.underTension !== undefined && {underTension:boundary.underTension})})};
  }

  invite(owner) {
    if (!this.enabled || this.phase !== 'clydie' || this.pending || this.lease) {
      throw new ClientError(409,'Clydie is unavailable or playing with another visitor.');
    }
    if (!this.hasCapacity()) throw new ClientError(507,this.capacityMessage ?? 'Shared play storage is unavailable.');
    this.pending = {owner, expires:this.clock()+this.rules.pendingMs, observedEpisode:this.episode.index};
    return {status:'pending'};
  }

  hasCapacity() {
    if (!this.disk?.social) return false;
    this.capacityMessage = capacityMessages[currentCapacity(this.root,this.db,this.disk)];
    return !this.capacityMessage;
  }

  checkLease(owner, value, moving = true) {
    if (!this.lease || this.lease.owner !== owner || this.lease.secret !== value.lease ||
        value.episode !== this.episode.index || value.revision !== (moving ? this.revision : this.lease.id)) {
      throw new ClientError(409,'This turn or sheet revision has expired.');
    }
  }

  submit(owner, value) {
    exact(value,['id','lease','episode','revision','gesture']);
    if (typeof value.id !== 'string' || !uuid.test(value.id)) throw new ClientError(400,'Invalid request ID.');
    const previous = this.result(value.id);
    if (previous) return previous;
    this.checkLease(owner,value);
    if (this.phase !== 'human' || this.active || this.lease.gestures >= this.rules.gestures) {
      throw new ClientError(409,'Wait for an available human turn.');
    }
    const actions = gesture(value.gesture);
    if (process.env.CLYDIE_TEST_SOCIAL_EXIT === 'before-intent') process.exit(92);
    this.db.prepare('INSERT INTO social_requests VALUES (?,?,?,?,?,?,?,?,?,?)').run(
      value.id,this.lineage,this.lease.id,this.episode.nonce,this.episode.index,value.revision,
      JSON.stringify(actions),'pending','staged',null);
    if (process.env.CLYDIE_TEST_SOCIAL_EXIT === 'after-intent') process.exit(93);
    this.active = {id:value.id, actions, offset:0};
    this.lease.gestures++;
    this.episode.gestures++;
    this.wake?.();
    return this.result(value.id);
  }

  result(id) {
    if (typeof id !== 'string' || !uuid.test(id)) return null;
    const record = this.db.prepare(`SELECT status,disposition,result,
      (SELECT count(*) FROM social_primitives WHERE request_id=social_requests.id) AS primitives
      FROM social_requests WHERE id=? AND lineage=?`).get(id,this.lineage);
    return record ? {id,status:record.status,disposition:record.disposition,primitives:record.primitives,
      outcome:record.result ? JSON.parse(record.result) : null} : null;
  }

  relinquish(owner, value) {
    exact(value,['lease','episode','revision']);
    this.checkLease(owner,value,false);
    this.lease.closing = 'relinquished';
    this.wake?.();
  }

  disable(reason = 'worker-stop') {
    this.enabled = false;
    this.pending = undefined;
    if (this.lease) this.lease.closing = reason;
    this.wake?.();
  }

  closeEncounter(reason) {
    if (!this.lease) return;
    if (this.active) {
      const outcome = JSON.stringify({reason});
      this.db.prepare('UPDATE social_requests SET status=?,result=? WHERE id=?').run(
        this.active.offset ? 'partial' : 'aborted',outcome,this.active.id);
      this.active = undefined;
    }
    this.lastEnd = {encounter:this.lease.id,reason};
    this.finishResponse();
    this.episode.encounters.push({id:this.lease.id,reason,gestures:this.lease.gestures,
      autonomousSinceInvite:(this.boundaryState?.autonomous ?? this.lease.start) - this.lease.start,
      elapsedMs:this.clock()-this.lease.opened});
    this.lease = undefined;
    this.phase = 'clydie';
    this.wake?.();
  }

  finishResponse() {
    if (this.response && this.response.end === undefined) {
      this.response.end = this.boundaryState.scene.end;
    }
  }

  stopReason(signal) {
    if (signal.aborted) return 'host-limit';
    if (this.lease?.closing) return this.lease.closing;
    if (this.clock() >= this.lease.hard) return 'hard-timeout';
    if (this.phase === 'human' && !this.active && this.clock() >= this.lease.idle) return 'idle-timeout';
  }

  publishBoundary(boundary) {
    const {paper, creases, motor, handMode, remaining, physical, autonomous, scene, underTension} = boundary;
    this.boundaryState = boundary;
    this.revision = `${this.episode.nonce}:${physical}`;
    this.snapshot = {motor,handMode,remainingAutonomous:remaining,physical,autonomous,faces:paper ?? null,creases,
      ...(underTension !== undefined && {underTension}),
      ...(scene && {motorCursor:scene.end})};
  }

  async before(boundary, signal, relaxOpening) {
    const {remaining, commandBudget, autonomous} = boundary;
    this.publishBoundary(boundary);
    if (this.pending && this.clock() >= this.pending.expires) this.pending = undefined;
    if (this.pending && !this.lease) {
      this.pending.deferred = this.pending.observedEpisode !== this.episode.index ||
        remaining < this.rules.autonomousBout * this.rules.gestures || commandBudget < 1024;
      if (!this.pending.deferred && !this.hasCapacity()) this.pending = undefined;
      if (this.pending && !this.pending.deferred) {
        const opened = this.clock();
        this.lease = {id:randomUUID(),secret:randomUUID(),owner:this.pending.owner,gestures:0,
          start:autonomous,opened,hard:opened+this.rules.encounterMs, idle:opened+this.rules.idleMs};
        this.pending = undefined;
        this.phase = 'human';
        if (relaxOpening) this.publishBoundary(relaxOpening());
      }
    }
    while (this.lease) {
      const reason = this.stopReason(signal);
      if (reason) {
        if (this.phase === 'human' && relaxOpening) this.publishBoundary(relaxOpening());
        this.closeEncounter(reason);
        break;
      }
      if (this.phase === 'clydie' && autonomous >= this.lease.turnAt) {
        this.finishResponse();
        if (this.lease.gestures >= this.rules.gestures) { this.closeEncounter('quota'); break; }
        this.phase = 'human';
        if (relaxOpening) this.publishBoundary(relaxOpening());
        this.lease.idle = this.clock()+this.rules.idleMs;
      }
      if (this.phase !== 'human') break;
      if (this.active) {
        this.db.prepare("UPDATE social_requests SET status='executing' WHERE id=?").run(this.active.id);
        return this.active.actions[this.active.offset];
      }
      await this.wait(Math.min(this.lease.hard,this.lease.idle)-this.clock(),signal);
    }
  }

  wait(ms, signal) {
    return new Promise(resolve => {
      const release = () => {
        clearTimeout(timer);
        signal.removeEventListener('abort',release);
        this.wake = undefined;
        resolve();
      };
      const timer = setTimeout(release,Math.max(ms,0));
      this.wake = release;
      signal.addEventListener('abort',release,{once:true});
      if (signal.aborted) release();
    });
  }

  primitive(evidence) {
    const active = this.active;
    if (!active) throw new Error('Human feedback has no durable request.');
    const {retinalBefore, retinalAfter, ...canonical} = evidence;
    const frameHash = frame => frame == null ? null : hash(Buffer.from(frame,'base64'));
    const raw = JSON.stringify({schema:2, ...canonical, retinalBeforeSha256:frameHash(retinalBefore),
      retinalAfterSha256:frameHash(retinalAfter), lineage:this.lineage, nonce:this.episode.nonce,
      episode:this.episode.index, encounter:this.lease.id, gesture:active.id,
      beforeRevision:this.revision, afterRevision:`${this.episode.nonce}:${evidence.physicalIndex+1}`});
    const more = evidence.complete && active.offset+1 < active.actions.length;
    const status = more ? 'executing' : evidence.complete ? 'executed' : 'partial';
    this.db.exec('BEGIN IMMEDIATE');
    try {
      this.db.prepare('INSERT INTO social_primitives VALUES (?,?,?,?)').run(active.id,active.offset,raw,hash(raw));
      this.db.prepare('UPDATE social_requests SET status=?,result=? WHERE id=?').run(status,
        JSON.stringify({complete:evidence.complete, handMode:evidence.observation.handMode, outcome:evidence.outcome}),active.id);
      this.db.exec('COMMIT');
    } catch (error) {
      this.db.exec('ROLLBACK');
      throw error;
    }
    if (process.env.CLYDIE_TEST_SOCIAL_EXIT === 'after-primitive') process.exit(94);
    active.offset++;
    if (!more) {
      this.active = undefined;
      if (evidence.complete && evidence.motor.at(-1)?.feedback.opening?.phase === 'pull'
          && this.lease.gestures < this.rules.gestures) {
        this.lease.idle = this.clock() + this.rules.idleMs;
        return;
      }
      this.phase = 'clydie';
      this.lease.turnAt = this.boundaryState.autonomous + this.rules.autonomousBout;
      if (this.boundaryState.scene) {
        this.response = {gesture:this.episode.gestures, start:this.boundaryState.scene.end + evidence.motor.length};
      }
    }
  }

  end(reason) {
    this.closeEncounter(reason);
    this.phase = 'unavailable';
    return {episodeNonce:this.episode.nonce,gestures:this.episode.gestures,encounters:this.episode.encounters};
  }
}
