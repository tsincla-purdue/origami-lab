import {resolve} from 'node:path';
import {readFile} from 'node:fs/promises';
import {parseArgs} from 'node:util';
import {createPlayer} from './worldmodel-bridge.mjs';

const numbers = {
  threads: '2', seed: '17', 'episode-decisions': '250', 'max-commands': '32768',
  'train-every': '4', 'optimizer-steps': '8', 'learning-rate': '0.0001', 'self-weight': '0.5',
  'replay-decisions': '50000', 'trace-every': '40', 'retain-traces': '20', 'retain-diagnostics': '10',
  'storage-mib': '4096', 'min-free-mib': '1024',
};
const strings = ['output', 'foundation', 'bayes', 'temporal', 'cache', 'stage15-cases', 'python', 'decisions'];
const {values} = parseArgs({options: {
  ...Object.fromEntries(Object.entries(numbers).map(([name, fallback]) => [name, {type: 'string', default: fallback}])),
  ...Object.fromEntries(strings.map(name => [name, {type: 'string'}])),
  milestones: {type: 'string', default: '10000,50000,100000'},
  indefinite: {type: 'boolean'}, 'skip-diagnostics': {type: 'boolean'}, inspect: {type: 'boolean'},
}});
if (values.inspect) {
  if (!values.output) throw new Error('Provide --output.');
  console.log(await readFile(resolve(values.output, 'status.json'), 'utf8'));
  process.exit(0);
}
for (const name of ['output', 'foundation', 'bayes', 'temporal', 'cache']) {
  if (!values[name]) throw new Error(`Provide --${name}.`);
}
const target = values.indefinite ? Infinity : Number(values.decisions);
if (values.indefinite ? values.decisions !== undefined : !Number.isSafeInteger(target) || target < 1) {
  throw new Error('Provide a positive --decisions lifetime total or explicitly pass --indefinite.');
}
if (!values['skip-diagnostics'] && !values['stage15-cases']) {
  throw new Error('Provide --stage15-cases for the retention battery.');
}
const root = resolve(values.output);
const args = ['--output', root, '--node', process.execPath];
for (const name of ['foundation', 'bayes', 'temporal', 'cache', 'stage15-cases']) {
  if (values[name]) args.push(`--${name}`, resolve(values[name]));
}
for (const name of [...Object.keys(numbers), 'milestones']) args.push(`--${name}`, values[name]);
if (values['skip-diagnostics']) args.push('--skip-diagnostics');
let stop = false;
for (const event of ['SIGINT', 'SIGTERM']) process.on(event, () => { stop = true; });
const allowed = Number(values['episode-decisions']);
const player = await createPlayer({
  visuotactile: true, seed: Number(values.seed), output: resolve(root, '_capture'),
  model: resolve(values.foundation), bayes: resolve(values.bayes),
  maxDecisions: allowed, maxCommands: Number(values['max-commands']),
  python: values.python, threads: Number(values.threads), lifetime: {args},
});
try {
  let {status} = await player.lifetimeStatus();
  while (!stop && status.decisions < target) {
    const cap = Math.min(allowed, target - status.decisions);
    const episode = await player.playEpisode(undefined, undefined, 'compact', {
      episodeIndex: status.episodes, start: status.decisions, maxDecisions: cap,
    });
    ({status} = await player.commitEpisode(episode.directory));
    console.log(JSON.stringify({episodes: status.episodes, decisions: status.decisions,
      optimizerSteps: status.optimizerSteps, report: resolve(root, 'report.html')}));
    if (!stop && status.decisions < target) ({status} = await player.lifetimeStatus());
  }
  console.log(JSON.stringify({episodes: status.episodes, decisions: status.decisions,
    optimizerSteps: status.optimizerSteps, status: resolve(root, 'status.json')}));
} finally {
  await player.close();
}
