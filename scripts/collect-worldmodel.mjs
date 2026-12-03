import {mkdir, mkdtemp, readFile, stat, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {
  TACTILE_VERSION, babblingController, createExperiment, developmentalController, diagnosticController, executed, experience, randomController,
  replayEpisode, runEpisode, seededDraw, version,
} from '../.worldmodel-build/index.js';

const {values} = parseArgs({options: {
  episodes: {type: 'string', default: '200'},
  decisions: {type: 'string', default: '100'},
  seed: {type: 'string', default: '17'},
  policy: {type: 'string', default: 'babbling'},
  output: {type: 'string', default: 'runs/worldmodel/dataset'},
  'max-commands': {type: 'string', default: '2048'},
  step: {type: 'string'},
}});

const episodes = Number(values.episodes), maxDecisions = Number(values.decisions);
const maxCommands = Number(values['max-commands']), seed = Number(values.seed);
const step = values.step === undefined ? undefined : Number(values.step);
const trajectoryLimit = Math.max(2048, maxCommands);
const started = performance.now();
if (!Number.isSafeInteger(episodes) || episodes < 3) throw new Error('Collect at least three episodes for whole-episode splits.');
if (!['random', 'babbling', 'developmental-babbling', 'diagnostic'].includes(values.policy)) throw new Error('Unknown collection policy.');
const draw = seededDraw(seed);
randomController(seed); // Validate the experiment seed using the baseline's existing bounds.
const output = resolve(values.output);
await mkdir(output, {recursive: true});
const target = join(output, 'dataset.json');
if (await stat(target, {throwIfNoEntry: false})) throw new Error(`Dataset already exists at ${target}. Choose another --output.`);
const records = await mkdtemp(join(output, 'host-'));
let sourceRevision = null, sourceDirty = null;
try {
  const git = args => execFileSync('git', args, {encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore']}).trim();
  sourceRevision = git(['rev-parse', 'HEAD']);
  sourceDirty = Boolean(git(['status', '--porcelain']));
}
catch { /* A distributed source archive need not have Git metadata. */ }
const agentEpisodes = [];
const guidedRanges = {};
let transitionCount = 0;
let motorCommands = 0, maxEpisodeCommands = 0, pathLength = 0;
let policy;
const initial = createExperiment();
for (let index = 0; index < episodes; index++) {
  const id = `episode-${String(index + 1).padStart(4, '0')}`;
  const episodeSeed = Math.floor(draw() * 0x80000000);
  const {controller, observe, guidedFrom} = {
    random: () => ({controller: randomController(episodeSeed)}),
    babbling: () => babblingController(episodeSeed),
    'developmental-babbling': () => developmentalController(episodeSeed, maxDecisions),
    diagnostic: () => ({controller: diagnosticController(episodeSeed, maxDecisions)}),
  }[values.policy]();
  const transitions = [];
  const episode = await runEpisode(controller, {maxDecisions, maxCommands, trajectoryLimit,
    ...(step !== undefined && {step})}, undefined, undefined, result => {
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
  if (!transitions.length || (guidedFrom !== undefined && transitions.length !== maxDecisions)) {
    throw new Error(`${id} did not complete its planned transitions.`);
  }
  const motors = episode.trajectory.entries;
  motorCommands += motors.length;
  maxEpisodeCommands = Math.max(maxEpisodeCommands, motors.length);
  let previous = {x: 0, y: 0};
  for (const {command, feedback: {motor}} of motors) {
    if (command.kind === 'move') pathLength += Math.hypot(motor.x - previous.x, motor.y - previous.y);
    previous = motor;
  }
  if (guidedFrom !== undefined) guidedRanges[id] = [guidedFrom, transitions.length];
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
const dataset = JSON.stringify({
  schemaVersion: version, sensoryVersion: TACTILE_VERSION, engineRevision: initial.engine.revision,
  sourceRevision, seed, policy, settings: {maxDecisions, maxCommands, ...(step !== undefined && {step, trajectoryLimit})},
  splits, episodes: agentEpisodes,
});
await writeFile(target, dataset, {flag: 'wx'});
const digest = value => createHash('sha256').update(value).digest('hex');
if (values.policy === 'developmental-babbling') {
  const datasetSha256 = digest(dataset);
  await writeFile(join(output, 'guided-ranges.json'), JSON.stringify({version, datasetSha256, ranges: guidedRanges}), {flag: 'wx'});
}
if (values.policy === 'developmental-babbling' || values.policy === 'diagnostic') {
  const implementation = values.policy === 'developmental-babbling' ? 'developmental.ts' : 'diagnostic.ts';
  const policySource = await readFile(new URL(`../src/worldmodel/${implementation}`, import.meta.url));
  await writeFile(join(output, 'collection.json'), JSON.stringify({
    version, seed, policy, sourceRevision, sourceDirty, datasetSha256: digest(dataset),
    policySourceSha256: digest(policySource), episodes, maxDecisions, maxCommands,
    step: step ?? .125, trajectoryLimit, motorCommands, maxEpisodeCommands, pathLength,
    elapsedSeconds: (performance.now() - started) / 1000, projectedBytes: Buffer.byteLength(dataset),
  }, null, 2), {flag: 'wx'});
}
console.log(`${transitionCount} transitions from ${episodes} verified episodes in ${target}`);
console.log(`Host replay records in ${records}`);
