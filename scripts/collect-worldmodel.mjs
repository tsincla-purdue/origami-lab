import {mkdir, mkdtemp, stat, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {execFileSync} from 'node:child_process';
import {
  TACTILE_VERSION, babblingController, createExperiment, executed, experience, randomController,
  replayEpisode, runEpisode, seededDraw, version,
} from '../.worldmodel-build/index.js';

const {values} = parseArgs({options: {
  episodes: {type: 'string', default: '200'},
  decisions: {type: 'string', default: '100'},
  seed: {type: 'string', default: '17'},
  policy: {type: 'string', default: 'babbling'},
  output: {type: 'string', default: 'runs/worldmodel/dataset'},
  'max-commands': {type: 'string', default: '2048'},
}});

const episodes = Number(values.episodes), maxDecisions = Number(values.decisions);
const maxCommands = Number(values['max-commands']), seed = Number(values.seed);
if (!Number.isSafeInteger(episodes) || episodes < 3) throw new Error('Collect at least three episodes for whole-episode splits.');
if (!['random', 'babbling'].includes(values.policy)) throw new Error('Choose random or babbling.');
const draw = seededDraw(seed);
randomController(seed); // Validate the experiment seed using the baseline's existing bounds.
const output = resolve(values.output);
await mkdir(output, {recursive: true});
const target = join(output, 'dataset.json');
if (await stat(target, {throwIfNoEntry: false})) throw new Error(`Dataset already exists at ${target}. Choose another --output.`);
const records = await mkdtemp(join(output, 'host-'));
let sourceRevision = null;
try { sourceRevision = execFileSync('git', ['rev-parse', 'HEAD'], {encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore']}).trim(); }
catch { /* A distributed source archive need not have Git metadata. */ }
const agentEpisodes = [];
let transitionCount = 0;
let policy;
const initial = createExperiment();
for (let index = 0; index < episodes; index++) {
  const id = `episode-${String(index + 1).padStart(4, '0')}`;
  const episodeSeed = Math.floor(draw() * 0x80000000);
  const {controller, observe} = values.policy === 'random' ? {controller: randomController(episodeSeed)} :
    babblingController(episodeSeed);
  const transitions = [];
  const episode = await runEpisode(controller, {maxDecisions, maxCommands}, undefined, undefined, result => {
    const step = executed(result);
    if (!step) return;
    transitions.push(step);
    observe?.(step.next);
  });
  await writeFile(join(records, `${id}.json`), JSON.stringify(episode));
  if (replayEpisode(episode).status !== 'verified' ||
      !['decision-limit', 'motor-limit'].includes(episode.ending) || episode.decisions.some(d => d.error)) {
    throw new Error(`Unverified or failed collection. Inspect ${join(records, id + '.json')}.`);
  }
  if (!transitions.length) throw new Error(`${id} has no fully executed decisions.`);
  agentEpisodes.push(experience(episode, id, episodeSeed, transitions));
  transitionCount += transitions.length;
  policy = controller.metadata.policy;
}

const ids = agentEpisodes.map(e => e.id);
for (let i = ids.length - 1; i > 0; i--) {
  const j = Math.floor(draw() * (i + 1));
  [ids[i], ids[j]] = [ids[j], ids[i]];
}
const heldOut = Math.max(1, Math.round(ids.length * .1));
const splits = {train: ids.slice(2 * heldOut), validation: ids.slice(0, heldOut), test: ids.slice(heldOut, 2 * heldOut)};
await writeFile(target, JSON.stringify({
  schemaVersion: version, sensoryVersion: TACTILE_VERSION, engineRevision: initial.engine.revision,
  sourceRevision, seed, policy, settings: {maxDecisions, maxCommands},
  splits, episodes: agentEpisodes,
}), {flag: 'wx'});
console.log(`${transitionCount} transitions from ${episodes} verified episodes in ${target}`);
console.log(`Host replay records in ${records}`);
