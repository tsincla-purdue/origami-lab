import {spawnSync} from 'node:child_process';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, relative, resolve, sep} from 'node:path';
import {parseArgs} from 'node:util';
import {fingerprint, stagedPlayer} from './worldmodel-lifetime.mjs';

const {values} = parseArgs({options: Object.fromEntries(
  ['root', 'seed', 'episodes', 'decisions', 'max-commands', 'python', 'threads'].map(key => [key, {type: 'string'}]))});
const root = resolve(values.root ?? 'runs/worldmodel/spatial-stage1');
const output = join(root, 'play');
const python = values.python ?? process.env.WORLDMODEL_PYTHON ?? 'python';
const episodes = Number(values.episodes ?? 3), maxDecisions = Number(values.decisions ?? 250);
const maxCommands = Number(values['max-commands'] ?? 32768), seed = Number(values.seed ?? 17);
const threads = Number(values.threads ?? 2);
if (![episodes, maxDecisions, maxCommands, threads].every(n => Number.isInteger(n) && n >= 1)) {
  throw new Error('Specify positive integer episode, decision, motor and CPU budgets.');
}
const model = join(root, 'spatial-model.pt'), bayes = join(root, 'spatial-bayes.pt');
const training = JSON.parse(await readFile(join(root, 'training.json'), 'utf8'));
const diagnosticPath = join(root, 'diagnostic', 'evaluation.json');
const diagnostic = JSON.parse(await readFile(diagnosticPath, 'utf8'));
const modelSha256 = await fingerprint(model);
if (diagnostic.provenance.modelSha256 !== modelSha256) throw new Error('Evaluate the same spatial checkpoint before play.');
await mkdir(output);
const abort = new AbortController();
process.once('SIGINT', () => abort.abort(new Error('Spatial smoke test interrupted.')));
const step = training.spatial.step;
const manifest = {version: 1, phase: 'spatial-stage1', modelSha256, bayesSha256: await fingerprint(bayes),
  diagnosticSha256: await fingerprint(diagnosticPath), seed, step, maxDecisions, maxCommands, threads, episodes, controls: {}};
const local = path => relative(root, path).split(sep).join('/');
for (const control of ['curiosity', 'random']) {
  const directory = join(output, control);
  await mkdir(directory);
  const player = await stagedPlayer(root, directory, null, {
    spatial: true, model, bayes, seed, python, control, step, maxDecisions, maxCommands, threads,
  });
  manifest.controls[control] = [];
  try {
    for (let i = 1; i <= episodes; i++) {
      const {directory: played, episode, final} = await player.playEpisode(undefined, abort.signal);
      abort.signal.throwIfAborted();
      if (!['decision-limit', 'motor-limit'].includes(episode.ending)) throw new Error(`Unexpected ending: ${episode.ending}`);
      const archive = await player.archive(played);
      const prior = manifest.controls[control].at(-1)?.cumulativeExperience ?? 0;
      manifest.controls[control].push({
        episode: i, directory: local(played), checkpoint: local(archive.path), checkpointSha256: archive.fingerprint,
        completed: final.executed - prior, cumulativeExperience: final.executed,
        posteriorObservations: final.posteriorObservationCount, commands: episode.trajectory.entries.length,
        elapsedMs: episode.elapsedMs, ending: episode.ending,
      });
      await writeFile(join(output, 'manifest.json'), JSON.stringify(manifest, null, 2));
      console.log(`${control} episode ${i}: ${final.executed - prior} decisions, ${episode.trajectory.entries.length} motor commands`);
    }
  } finally {
    await player.close();
  }
}
const result = spawnSync(python, ['-m', 'worldmodel.spatial_report', '--root', root], {stdio: 'inherit'});
if (result.error) throw result.error;
if (result.status !== 0) throw new Error('Failed to summarize spatial play.');
