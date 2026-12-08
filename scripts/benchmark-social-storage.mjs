/** Pilot workload for a disposable fork of the pinned 1,000-decision smoke ancestor. */
import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {rules, SocialTurns} from './social-turns.mjs';
import {createPlayer} from './worldmodel-bridge.mjs';

const keys = ['output', 'python', 'foundation', 'bayes', 'temporal', 'cache'];
const {values} = parseArgs({options: Object.fromEntries(keys.map(key => [key, {type:'string'}]))});
for (const key of keys) assert(values[key], `Provide --${key}.`);
const root = resolve(values.output);
const {lineageId, anchor} = JSON.parse(readFileSync(resolve(root,'lineage.json')));
assert.equal(anchor.decisions, 1000, 'Use a disposable smoke fork, never a production lifetime.');
const turns = new SocialTurns(root, lineageId, {limits:{...rules,gestures:2}});
const args = ['--output', root, '--node', process.execPath, '--run-target', '3400', '--skip-diagnostics', '--social',
  ...keys.slice(2).flatMap(key => [`--${key}`, resolve(values[key])])];
const lifetime = {args, social:turns};
const player = await createPlayer({visuotactile:true, seed:17, output:resolve(root,'_capture'),
  model:resolve(values.foundation), bayes:resolve(values.bayes), maxDecisions:250,
  maxCommands:32768, python:values.python, threads:2, lifetime});
const trace = {kind:'trace',points:[{x:.2,y:.2},{x:.2,y:.22},{x:.22,y:.22}]};
const failed = {kind:'drag',points:[{x:.5,y:.5},{x:.52,y:.52}]};
const fold = {kind:'drag',points:[{x:1,y:0},{x:.008,y:.005}]};
const layers = {kind:'drag',points:[{x:0,y:0},{x:1,y:0}]};
const unfold = {kind:'unfold'};
const scripts = [
  [[fold,unfold],[trace]], [[failed,trace],[fold]], [[fold,layers],[unfold]], [[trace,failed],[trace]],
];
const owner = 'disposable-visitor';
let encounters, gestures;
const before = turns.before.bind(turns);
turns.before = (boundary, signal) => {
  if (!turns.lease && !turns.pending && encounters.length && boundary.remaining >= 10 && boundary.commandBudget >= 1024) {
    turns.invite(owner);
    gestures = encounters.shift().slice();
  }
  return before(boundary, signal);
};
turns.wait = async () => {
  const state = turns.publicState(owner);
  if (gestures.length) {
    turns.submit(owner,{id:randomUUID(),lease:state.lease,episode:state.episode,revision:state.revision,gesture:gestures.shift()});
  } else {
    turns.relinquish(owner,{lease:state.lease,episode:state.episode,revision:state.leaseRevision});
  }
};
try {
  let {status} = await player.lifetimeStatus();
  assert(status.decisions >= 1000 && status.decisions <= 3400 && (status.decisions - 1000) % 24 === 0);
  while (status.decisions < 3400) {
    const start = status.decisions;
    encounters = scripts[((start - 1000) / 24) % scripts.length].slice();
    turns.begin(status.episodes+1, start, status.disk);
    const episode = await player.playEpisode(undefined, undefined, 'compact', {
      episodeIndex:status.episodes, start, maxDecisions:24,
    });
    ({status} = await player.commitEpisode(episode.directory));
    assert.equal(status.decisions, start + 24);
    console.log(JSON.stringify({decisions:status.decisions, generation:status.episodes, disk:status.disk,
      workerPeakResidentBytes:status.workerPeakResidentBytes, hostPeakResidentBytes:process.resourceUsage().maxRSS * 1024}));
  }
} finally {
  await player.close();
  turns.db.close();
}
