import {readFile} from 'node:fs/promises';
import {parseArgs} from 'node:util';
import {importExperiment} from '../.worldmodel-build/index.js';
import {play} from './worldmodel-bridge.mjs';

const numeric = ['seed', 'max-decisions', 'max-commands', 'candidates', 'epsilon', 'replay-capacity', 'update-interval', 'updates', 'threads', 'motor-bin', 'intensity-bin', 'habituation-alpha', 'max-bout', 'step'];
const strings = ['control', 'model', 'python', 'output', 'resume', 'initial', 'curiosity-score', 'bayes', 'log-mode', 'motor-model'];
const {values} = parseArgs({options: {
  ...Object.fromEntries([...numeric, ...strings].map(key => [key, {type: 'string'}])),
  continual: {type: 'boolean'}, 'fresh-start': {type: 'boolean'}, spatial: {type: 'boolean'}, visuotactile: {type: 'boolean'},
}});
const abort = new AbortController();
process.once('SIGINT', () => abort.abort());
const initial = values.initial ? importExperiment(await readFile(values.initial, 'utf8')) : undefined;
const options = Object.fromEntries([...numeric, ...strings, 'continual', 'fresh-start', 'spatial', 'visuotactile']
  .filter(key => values[key] !== undefined && key !== 'initial')
  .map(key => [
    ({'replay-capacity': 'capacity', 'update-interval': 'interval'})[key] ??
      key.replace(/-([a-z])/g, (_, char) => char.toUpperCase()),
    numeric.includes(key) ? Number(values[key]) : values[key],
  ]));
console.log(await play(options, initial, abort.signal));
