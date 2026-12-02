import {mkdir, mkdtemp} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {babblingController, executed, randomController, runEpisode} from '../.worldmodel-build/index.js';
import {play, writeEpisode} from './worldmodel-bridge.mjs';

const {values} = parseArgs({options: {
  seeds: {type: 'string', default: '17,18,19'},
  decisions: {type: 'string', default: '100'},
  model: {type: 'string'},
  python: {type: 'string'},
  output: {type: 'string', default: 'runs/worldmodel/compare'},
}});
const maxDecisions = Number(values.decisions), maxCommands = 2048;
const seeds = values.seeds.split(',').map(Number);
const root = resolve(values.output);
await mkdir(root, {recursive: true});
const output = await mkdtemp(join(root, 'comparison-'));
for (const seed of seeds) {
  const options = {seed, maxDecisions, maxCommands, output, model: values.model, python: values.python};
  for (const [policy, {controller, observe}] of [
    ['random', {controller: randomController(seed)}], ['babbling', babblingController(seed)],
  ]) {
    const directory = await mkdtemp(join(output, `${policy}-${seed}-`));
    const episode = await runEpisode(controller, {maxDecisions, maxCommands}, undefined, undefined, result => {
      const step = executed(result);
      if (step) observe?.(step.next);
    });
    if (await writeEpisode(directory, episode) !== 'verified') throw new Error(`Incomplete replay in ${directory}.`);
  }
  for (const control of ['untrained', 'random', 'curiosity']) {
    await play({...options, control});
  }
}
console.log(output);
