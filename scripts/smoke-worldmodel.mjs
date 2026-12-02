import {spawnSync} from 'node:child_process';
import {mkdir, mkdtemp, readFile, readdir} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {parseArgs} from 'node:util';

const {values} = parseArgs({options: {python: {type: 'string'}, output: {type: 'string'}}});
const python = values.python ?? process.env.WORLDMODEL_PYTHON ?? 'python';
const root = resolve(values.output ?? 'runs/worldmodel');
await mkdir(root, {recursive: true});
const output = await mkdtemp(join(root, 'smoke-'));
const dataset = join(output, 'dataset.json'), model = join(output, 'model.pt'), resume = join(output, 'continual.pt');
const evaluation = join(output, 'evaluation.json');
function run(executable, ...args) {
  const result = spawnSync(executable, args, {stdio: 'inherit'});
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`Smoke step failed. Inspect ${output}.`);
}
async function session(path) {
  const entries = await readdir(path);
  if (entries.length !== 1) throw new Error('Expected one smoke play session.');
  return join(path, entries[0]);
}
const node = process.execPath;
run(node, 'scripts/collect-worldmodel.mjs', '--episodes', '10', '--decisions', '24', '--seed', '17', '--output', output);
run(python, '-m', 'worldmodel.train', '--dataset', dataset, '--output', model, '--epochs', '2', '--head-epochs', '3');
const comparison = join(output, 'compare');
run(node, 'scripts/compare-worldmodel.mjs', '--seeds', '17', '--decisions', '24', '--model', model, '--python', python,
  '--output', comparison);
const options = ['--continual', '--seed', '18', '--model', model, '--resume', resume, '--max-decisions', '24',
  '--python', python, '--update-interval', '8', '--updates', '2'];
const first = join(output, 'continual-first'), resumed = join(output, 'continual-resumed');
run(node, 'scripts/play-worldmodel.mjs', ...options, '--fresh-start', '--output', first);
run(node, 'scripts/play-worldmodel.mjs', ...options, '--output', resumed);
const final = await session(resumed);
run(node, 'scripts/audit-worldmodel.mjs', final, '--research');
run(python, '-m', 'worldmodel.evaluate', '--dataset', dataset, '--model', model, '--continual', resume,
  '--behavior-root', comparison, '--behavior-root', first, '--behavior-root', resumed, '--output', evaluation);
const log = JSON.parse(await readFile(join(final, 'worldmodel.json'), 'utf8'));
const report = JSON.parse(await readFile(evaluation, 'utf8'));
if (log.final.executed !== 48 || log.final.updateSteps !== 12 ||
    !report.prediction.actionShuffled.matchedExamples || report.behavior.length !== 7) {
  throw new Error('Smoke results are missing restored updates or evaluation controls.');
}
console.log(`Smoke test passed. Artifacts in ${output}`);
