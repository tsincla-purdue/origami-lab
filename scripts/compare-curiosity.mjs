import {createHash} from 'node:crypto';
import {execFileSync, spawnSync} from 'node:child_process';
import {copyFile, mkdir, mkdtemp, open, readFile, rename, rm, writeFile} from 'node:fs/promises';
import {join, relative, resolve, sep} from 'node:path';
import {parseArgs} from 'node:util';
import {babblingController, executed, randomController, runEpisode, seededDraw} from '../.worldmodel-build/index.js';
import {createPlayer, writeEpisode} from './worldmodel-bridge.mjs';

const policies = ['random', 'babbling', 'frozen-disagreement', 'continual-disagreement',
  'bayesian-random', 'information-gain', 'learning-progress', 'habituated-information-gain'];
const optionNames = ['seeds', 'episodes', 'decisions', 'candidates', 'epsilon', 'model', 'dataset', 'bayes', 'python',
  'output', 'resume', 'lifetime', 'episodes-this-run', 'detailed-episodes', 'jobs', 'threads', 'motor-bin',
  'intensity-bin', 'habituation-alpha'];
const {values: cli} = parseArgs({options: Object.fromEntries(optionNames.map(key => [key, {type: 'string'}]))});
if (cli.resume && cli.output) throw new Error('Use --resume DIR or --output DIR.');
const integer = (value, min, max) => Number.isSafeInteger(value) && value >= min && value <= max;
const episodeLimit = Number(cli['episodes-this-run'] ?? 1000);
if (!integer(episodeLimit, 1, 1000)) throw new Error('Invalid --episodes-this-run.');
const jobs = Number(cli.jobs ?? 1);
if (!integer(jobs, 1, 16)) throw new Error('Choose between one and 16 parallel lifetimes.');
const fingerprint = async file => createHash('sha256').update(await readFile(file)).digest('hex');
const root = 'runs/worldmodel';
await mkdir(root, {recursive: true});
let directory;
if (cli.resume || cli.output) {
  directory = resolve(cli.resume ?? cli.output);
  if (cli.output) await mkdir(directory, {recursive: false});
} else directory = resolve(await mkdtemp(join(root, 'curiosity-')));
const manifestPath = join(directory, 'manifest.json');
const lockPath = join(directory, '.lock');
const lock = await open(lockPath, 'wx');
const abort = new AbortController();
function interrupt() { abort.abort(new Error('Comparison interrupted.')); }
process.once('SIGINT', interrupt);
const python = cli.python ?? process.env.WORLDMODEL_PYTHON ?? 'python';
let manifest, writing = Promise.resolve();
function publish() {
  const body = JSON.stringify(manifest, null, 2) + '\n';
  writing = writing.then(async () => {
    const temporary = manifestPath + '.next';
    await writeFile(temporary, body);
    await rename(temporary, manifestPath);
  });
  return writing;
}
const pathInRun = path => relative(directory, path).split(sep).join('/');

async function runLifetime(lifetime) {
  const {policy, seed, episodes} = lifetime;
  const {config} = manifest;
  if (episodes.length >= config.episodes) return;
  const top = join(directory, lifetime.id);
  await mkdir(top, {recursive: true});
  const baseline = policy === 'random' || policy === 'babbling';
  const draw = seededDraw(seed);
  const episodeSeeds = Array.from({length: config.episodes}, (_, i) => i ? Math.floor(draw() * 0x80000000) : seed);
  const stage = baseline ? null : await mkdtemp(join(top, '.stage-'));
  const resume = stage && join(stage, 'state.pt');
  let player;
  try {
    if (!baseline) {
      const last = episodes.at(-1);
      if (last) {
        const saved = join(directory, last.checkpoint);
        if (await fingerprint(saved) !== last.checkpointFingerprint) throw new Error(`Checkpoint hash mismatch for ${lifetime.id}.`);
        await copyFile(saved, resume);
      }
      const disagreement = policy.endsWith('-disagreement');
      player = await createPlayer({
        python, seed, output: top, resume, durable: true,
        model: config.model, bayes: config.bayes, maxDecisions: config.decisions, maxCommands: config.maxCommands,
        candidates: config.candidates, epsilon: config.epsilon, threads: config.threads,
        motorBin: config.motorBin, intensityBin: config.intensityBin, habituationAlpha: config.habituationAlpha,
        control: policy === 'bayesian-random' ? 'random' : 'curiosity',
        curiosityScore: disagreement ? 'disagreement' : policy === 'bayesian-random' ? 'information-gain' : policy,
        continual: policy === 'continual-disagreement',
      });
    }
    const end = Math.min(config.episodes, episodes.length + episodeLimit);
    for (let index = episodes.length; index < end; index++) {
      abort.signal.throwIfAborted();
      const number = index + 1;
      const logMode = config.detailedEpisodes.includes(number) ? 'full' : 'compact';
      const previous = episodes.at(-1)?.cumulativeExperienceCount ?? 0;
      let episode, path, final, complete = 0;
      if (baseline) {
        const {controller, observe} = policy === 'random' ? {controller: randomController(episodeSeeds[index])} :
          babblingController(episodeSeeds[index]);
        path = await mkdtemp(join(top, 'episode-'));
        episode = await runEpisode(controller, {maxDecisions: config.decisions, maxCommands: config.maxCommands},
          undefined, abort.signal, result => {
            const transition = executed(result);
            if (transition) {
              complete++;
              observe?.(transition.next);
            }
          });
        if (await writeEpisode(path, episode, logMode) !== 'verified') throw new Error(`Incomplete replay in ${path}.`);
      } else {
        ({episode, directory: path, final} = await player.playEpisode(undefined, abort.signal, logMode));
        complete = final.executed - previous;
      }
      abort.signal.throwIfAborted();
      if (!['decision-limit', 'motor-limit'].includes(episode.ending) || complete <= 0 || complete > config.decisions) {
        throw new Error(`Unexpected episode completion in ${path}.`);
      }
      let saved = null, savedFingerprint = null;
      if (resume) {
        const archive = join(path, 'checkpoint.pt');
        await copyFile(resume, archive);
        savedFingerprint = await fingerprint(archive);
        saved = pathInRun(archive);
      }
      // The manifest is the commit point. Resume always reads its immutable snapshot.
      episodes.push({
        number, seed, episodeSeed: baseline ? episodeSeeds[index] : null, directory: pathInRun(path),
        ending: episode.ending, loggedDecisions: episode.decisions.length, completedDecisions: complete,
        elapsedMs: episode.elapsedMs,
        cumulativeExperienceCount: previous + complete, posteriorObservationCount: final?.posteriorObservationCount ?? null,
        checkpoint: saved, checkpointFingerprint: savedFingerprint, logMode,
      });
      await publish();
      if (number === end) console.log(`${lifetime.id}: ${previous + complete} completed decisions`);
    }
  } finally {
    try { await player?.close(); }
    finally { if (stage) await rm(stage, {recursive: true, force: true}); }
  }
}

try {
  await lock.writeFile(String(process.pid));
  if (cli.resume) {
    const runtimeOptions = new Set(['resume', 'lifetime', 'episodes-this-run', 'python', 'jobs']);
    if (Object.keys(cli).some(key => !runtimeOptions.has(key))) throw new Error('Resume uses the configuration recorded in the manifest.');
    manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
    if (manifest.version !== 1) throw new Error('Unsupported comparison manifest.');
  } else {
    const episodes = Number(cli.episodes ?? 11);
    const config = {
      seeds: (cli.seeds ?? '17,18,19').split(',').map(Number),
      episodes, decisions: Number(cli.decisions ?? 250), maxCommands: 2048,
      candidates: Number(cli.candidates ?? 64), epsilon: Number(cli.epsilon ?? .15),
      threads: Number(cli.threads ?? 2), motorBin: Number(cli['motor-bin'] ?? .25),
      intensityBin: Number(cli['intensity-bin'] ?? .1), habituationAlpha: Number(cli['habituation-alpha'] ?? 1),
      detailedEpisodes: [...new Set((cli['detailed-episodes'] ?? `1,${episodes}`).split(',').filter(Boolean).map(Number))],
      model: resolve(cli.model ?? join(root, 'model.pt')),
      dataset: resolve(cli.dataset ?? join(root, 'dataset', 'dataset.json')),
      bayes: resolve(cli.bayes ?? join(root, 'bayes.pt')),
    };
    if (!integer(episodes, 1, 1000) || !integer(config.decisions, 1, 2048) ||
        !integer(config.candidates, 1, 4096) || !integer(config.threads, 1, 64) ||
        config.seeds.some(seed => !integer(seed, 0, 0x7fffffff)) || new Set(config.seeds).size !== config.seeds.length ||
        !(config.epsilon >= 0 && config.epsilon <= 1) ||
        config.detailedEpisodes.some(index => !integer(index, 1, episodes)) ||
        [config.motorBin, config.intensityBin].some(x => !Number.isFinite(x) || x < 1e-6) ||
        !Number.isFinite(config.habituationAlpha) || config.habituationAlpha < 0) {
      throw new Error('Invalid comparison configuration.');
    }
    let revision = null, sourceDirty = null;
    try {
      const git = args => execFileSync('git', args, {encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore']}).trim();
      revision = git(['rev-parse', 'HEAD']);
      sourceDirty = Boolean(git(['status', '--porcelain']));
    }
    catch { /* Source archives can be used without Git. */ }
    const fingerprints = Object.fromEntries(await Promise.all(['model', 'dataset', 'bayes'].map(async key =>
      [key, await fingerprint(config[key])])));
    const runtime = {platform: process.platform, architecture: process.arch, node: process.version, initialJobs: jobs};
    manifest = {version: 1, revision, sourceDirty, runtime, config, fingerprints, lifetimes: config.seeds.flatMap(seed =>
      policies.map(policy => ({id: `${policy}-${seed}`, policy, seed, episodes: []})))};
    await publish();
  }
  for (const key of ['model', 'dataset', 'bayes']) {
    if (await fingerprint(manifest.config[key]) !== manifest.fingerprints[key]) throw new Error(`Changed comparison input: ${key}.`);
  }
  const selected = cli.lifetime ? manifest.lifetimes.filter(life => life.id === cli.lifetime) : manifest.lifetimes;
  if (!selected.length) throw new Error(`Unknown lifetime ${cli.lifetime}.`);
  let cursor = 0;
  const workers = await Promise.allSettled(Array.from({length: Math.min(jobs, selected.length)}, async () => {
    try {
      while (!abort.signal.aborted && cursor < selected.length) await runLifetime(selected[cursor++]);
    } catch (error) {
      abort.abort(error);
      throw error;
    }
  }));
  await writing;
  if (abort.signal.aborted) throw abort.signal.reason;
  for (const worker of workers) if (worker.status === 'rejected') throw worker.reason;
  const evaluation = spawnSync(python, ['-m', 'worldmodel.evaluate_curiosity', '--manifest', manifestPath], {stdio: 'inherit'});
  if (evaluation.error) throw evaluation.error;
  if (evaluation.status !== 0) throw new Error(`Evaluation failed. Resume from ${directory}.`);
  console.log(directory);
} finally {
  process.off('SIGINT', interrupt);
  await lock.close();
  await rm(lockPath);
}
