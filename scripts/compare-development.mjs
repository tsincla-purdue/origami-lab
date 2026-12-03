import {execFileSync, spawnSync} from 'node:child_process';
import {mkdir, mkdtemp, open, readFile, rename, rm, writeFile} from 'node:fs/promises';
import {join, relative, resolve, sep} from 'node:path';
import {parseArgs} from 'node:util';
import {fingerprint, stagedPlayer} from './worldmodel-lifetime.mjs';

const optionNames = ['seeds', 'episodes', 'decisions', 'candidates', 'epsilon', 'original', 'guided', 'diagnostic',
  'assets', 'epochs', 'head-epochs', 'motor-epochs', 'motor-eval-episodes', 'max-bout', 'mechanism', 'python',
  'output', 'resume', 'lifetime', 'episodes-this-run', 'detailed-episodes', 'jobs', 'threads'];
const {values} = parseArgs({options: {
  ...Object.fromEntries(optionNames.map(key => [key, {type: 'string'}])),
  continual: {type: 'boolean'},
}});
const integer = (value, lo, hi) => Number.isInteger(value) && value >= lo && value <= hi;
const jobs = Number(values.jobs ?? 1), episodeLimit = Number(values['episodes-this-run'] ?? 1000);
if (!integer(jobs, 1, 16) || !integer(episodeLimit, 1, 1000) || (values.resume && values.output)) {
  throw new Error('Invalid worker count, pause budget or output selection.');
}
const python = values.python ?? process.env.WORLDMODEL_PYTHON ?? 'python';
const pythonRun = (...args) => {
  const result = spawnSync(python, ['-m', ...args], {stdio: 'inherit'});
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`Python stage ${args[0]} failed.`);
};

const root = 'runs/worldmodel';
await mkdir(root, {recursive: true});
const directory = resolve(values.resume ?? values.output ?? await mkdtemp(join(root, 'development-')));
if (values.output) await mkdir(directory, {recursive: false});
const manifestPath = join(directory, 'manifest.json');
const lockPath = join(directory, '.lock');
const lock = await open(lockPath, 'wx');
const abort = new AbortController();
function interrupt() { abort.abort(new Error('Factorial comparison interrupted.')); }
process.once('SIGINT', interrupt);

const initialPlan = join(directory, 'plan.json');
let manifest, writing = Promise.resolve();
function publish(path = manifestPath, value = manifest) {
  const content = JSON.stringify(value, null, 2) + '\n';
  writing = writing.then(async () => {
    const temporary = path + '.next';
    await writeFile(temporary, content);
    await rename(temporary, path);
  });
  return writing;
}
const pathInRun = path => relative(directory, path).split(sep).join('/');

async function configure() {
  const episodes = Number(values.episodes ?? 11), decisions = Number(values.decisions ?? 250);
  const config = {
    seeds: (values.seeds ?? '17,18,19').split(',').map(Number),
    episodes, decisions, maxCommands: 2048, candidates: Number(values.candidates ?? 64), epsilon: Number(values.epsilon ?? .15),
    epochs: Number(values.epochs ?? 20), headEpochs: Number(values['head-epochs'] ?? 20),
    motorEpochs: Number(values['motor-epochs'] ?? 12), motorEvalEpisodes: Number(values['motor-eval-episodes'] ?? 3),
    maxBout: Number(values['max-bout'] ?? 4), threads: Number(values.threads ?? 2),
    mechanism: values.mechanism ?? 'habituated-information-gain', continual: Boolean(values.continual),
    detailedEpisodes: [...new Set((values['detailed-episodes'] ?? `1,${episodes}`).split(',').filter(Boolean).map(Number))],
    original: resolve(values.original ?? join(root, 'dataset', 'dataset.json')),
    guided: resolve(values.guided ?? join(root, 'developmental-dataset', 'dataset.json')),
    diagnostic: resolve(values.diagnostic ?? join(root, 'development-diagnostic', 'dataset.json')),
    assetsDirectory: resolve(values.assets ?? join(directory, 'assets')),
    prepared: Boolean(values.assets),
  };
  if (!integer(episodes, 1, 1000) || !integer(decisions, 1, 2048) || !integer(config.candidates, 2, 4096)
      || config.candidates % 2 !== 0 || !integer(config.maxBout, 1, 4) || !integer(config.threads, 1, 64)
      || !integer(config.motorEvalEpisodes, 1, 1000) || [config.epochs, config.headEpochs, config.motorEpochs].some(n => !integer(n, 1, 1000))
      || config.seeds.some(n => !integer(n, 0, 0x7fffffff)) || new Set(config.seeds).size !== config.seeds.length
      || !(0 <= config.epsilon && config.epsilon <= 1) || config.detailedEpisodes.some(n => !integer(n, 1, episodes))
      || !['disagreement', 'information-gain', 'learning-progress', 'habituated-information-gain'].includes(config.mechanism)
      || (config.continual && config.mechanism !== 'disagreement')) {
    throw new Error('Invalid factorial configuration.');
  }
  return config;
}

async function initialize(config) {
  const diagnostic = JSON.parse(await readFile(config.diagnostic, 'utf8'));
  if (diagnostic.policy !== 'instrumented-sensory-encounters-v1') throw new Error('Use the separate diagnostic corpus.');
  if (!config.prepared) {
    pythonRun('worldmodel.prepare_development', '--original', config.original, '--guided', config.guided,
      '--output', config.assetsDirectory, '--seeds', config.seeds.join(','), '--epochs', String(config.epochs),
      '--head-epochs', String(config.headEpochs), '--motor-epochs', String(config.motorEpochs),
      '--threads', String(config.threads), '--jobs', String(jobs));
  }
  const assets = JSON.parse(await readFile(join(config.assetsDirectory, 'assets.json'), 'utf8'));
  if (assets.version !== 1 || await fingerprint(config.original) !== assets.plan.corpora.original.sha256
      || await fingerprint(config.guided) !== assets.plan.corpora.guided.sha256
      || !config.seeds.every(seed => assets.blocks.some(block => block.seed === seed))) {
    throw new Error('Prepared checkpoints must use the planned seeds and the corresponding corpora.');
  }
  const training = Object.fromEntries(['epochs', 'headEpochs', 'motorEpochs', 'threads'].map(key => [key, assets.plan[key]]));
  const diagnosticFingerprint = await fingerprint(config.diagnostic);
  if (Object.values(assets.plan.corpora).some(corpus => corpus.sha256 === diagnosticFingerprint)) {
    throw new Error('Training and diagnostic evidence must be separate.');
  }
  let revision = null, sourceDirty = null;
  try {
    const git = args => execFileSync('git', args, {encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore']}).trim();
    revision = git(['rev-parse', 'HEAD']);
    sourceDirty = Boolean(git(['status', '--porcelain']));
  } catch { /* Source archives can run without Git. */ }
  return {
    version: 1, kind: 'clydie-wm-development', revision, sourceDirty, config, training, diagnosticFingerprint, assets,
    lifetimes: config.seeds.flatMap(seed => [
      ...['curiosity', 'random'].flatMap(selection => ['P0', 'P1'].flatMap(perception => ['M0', 'M1'].map(motor =>
        ({id: `${perception}${motor}-${selection}-${seed}`, seed, selection, perception, motor, episodes: []})))),
      {id: `motor-only-${seed}`, seed, selection: 'motor-only', perception: 'P0', motor: 'M1', episodes: []},
    ]),
  };
}

async function verifyInputs() {
  const {assets, config} = manifest;
  const inputs = [...Object.values(assets.plan.corpora), {path: config.diagnostic, sha256: manifest.diagnosticFingerprint}];
  for (const block of assets.blocks) {
    inputs.push(block.motor, ...Object.values(block.perception).flatMap(value => [value.model, value.bayes]));
  }
  for (const {path, sha256} of inputs) {
    if (await fingerprint(path) !== sha256) throw new Error(`Changed factorial input: ${path}.`);
  }
}

async function live(lifetime) {
  const {id, perception, motor, selection, seed, episodes} = lifetime;
  const {config} = manifest;
  const isolated = selection === 'motor-only';
  const end = Math.min(isolated ? config.motorEvalEpisodes : config.episodes, episodes.length + episodeLimit);
  if (episodes.length >= end) return;
  const block = manifest.assets.blocks.find(block => block.seed === seed);
  const weights = block.perception[perception];
  const output = join(directory, id);
  await mkdir(output, {recursive: true});
  const player = await stagedPlayer(directory, output, episodes.at(-1), {
    python, seed, threads: config.threads, control: selection, model: weights.model.path, bayes: weights.bayes.path,
    curiosityScore: isolated ? 'disagreement' : config.mechanism, continual: !isolated && config.continual,
    motorModel: motor === 'M1' ? block.motor.path : undefined, maxBout: config.maxBout,
    candidates: config.candidates, epsilon: config.epsilon, maxDecisions: config.decisions,
    maxCommands: config.maxCommands, recordProjection: true,
  });
  try {
    for (let i = episodes.length; i < end; i++) {
      abort.signal.throwIfAborted();
      const number = i + 1;
      const logMode = config.detailedEpisodes.includes(number) ? 'full' : 'compact';
      const {directory: path, episode, final} = await player.playEpisode(undefined, abort.signal, logMode);
      const previous = episodes.at(-1)?.cumulativeExperienceCount ?? 0;
      const completed = final.executed - previous;
      abort.signal.throwIfAborted();
      if (!['decision-limit', 'motor-limit'].includes(episode.ending) || !integer(completed, 1, config.decisions)) {
        throw new Error(`Unexpected episode completion in ${path}.`);
      }
      const archive = await player.archive(path);
      episodes.push({number, seed, directory: pathInRun(path), ending: episode.ending,
        loggedDecisions: episode.decisions.length, completedDecisions: completed,
        motorCommands: episode.trajectory.entries.length, elapsedMs: episode.elapsedMs, logMode,
        cumulativeExperienceCount: final.executed, posteriorObservationCount: final.posteriorObservationCount ?? null,
        checkpoint: pathInRun(archive.path), checkpointFingerprint: archive.fingerprint});
      await publish();
    }
    console.log(`${id}: ${episodes.at(-1).cumulativeExperienceCount} primitive decisions committed`);
  } finally {
    await player.close();
  }
}

try {
  await lock.writeFile(String(process.pid));
  if (values.resume) {
    const runtime = new Set(['resume', 'lifetime', 'episodes-this-run', 'python', 'jobs']);
    if (Object.keys(values).some(key => !runtime.has(key))) throw new Error('Resume uses the recorded experimental plan.');
    try { manifest = JSON.parse(await readFile(manifestPath, 'utf8')); }
    catch (error) {
      if (error.code !== 'ENOENT') throw error;
      manifest = await initialize(JSON.parse(await readFile(initialPlan, 'utf8')));
      await publish();
    }
  } else {
    const config = await configure();
    await publish(initialPlan, config);
    manifest = await initialize(config);
    await publish();
  }
  if (manifest.version !== 1 || manifest.kind !== 'clydie-wm-development') throw new Error('Invalid factorial manifest.');
  await verifyInputs();
  const selected = values.lifetime ? manifest.lifetimes.filter(life => life.id === values.lifetime) : manifest.lifetimes;
  if (!selected.length) throw new Error('No matching lifetime.');
  let index = 0;
  const workers = await Promise.allSettled(Array.from({length: Math.min(jobs, selected.length)}, async () => {
    try {
      while (!abort.signal.aborted && index < selected.length) await live(selected[index++]);
    } catch (error) {
      abort.abort(error);
      throw error;
    }
  }));
  await writing;
  if (abort.signal.aborted) throw abort.signal.reason;
  for (const result of workers) if (result.status === 'rejected') throw result.reason;
  pythonRun('worldmodel.evaluate_development', '--manifest', manifestPath);
  console.log(directory);
} finally {
  process.off('SIGINT', interrupt);
  await lock.close();
  await rm(lockPath);
}
