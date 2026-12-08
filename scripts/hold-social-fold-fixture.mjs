/** Preload only for the disposable fold fixture. Keep the invitation boundary reproducible. */
import {setTimeout as sleep} from 'node:timers/promises';
import {SocialTurns} from './social-turns.mjs';

const before = SocialTurns.prototype.before;
SocialTurns.prototype.before = async function (boundary, signal) {
  if (this.episode.index !== 5 || this.episode.start !== 1000 || !this.enabled) {
    throw new Error('The fold preloader requires the private disposable episode at decisions 1000–1250.');
  }
  const action = await before.call(this, boundary, signal);
  if (boundary.physical !== 24 || boundary.autonomous !== 24 || action || this.lease) return action;

  // Publish the same physical boundary until the ordinary browser invite arrives.
  const wait = AbortSignal.any([signal, AbortSignal.timeout(45_000)]);
  while (!this.pending) await sleep(25, undefined, {signal: wait});
  return before.call(this, boundary, signal);
};
