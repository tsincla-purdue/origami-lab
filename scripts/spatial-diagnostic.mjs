import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {executed, initialObservation, replayEpisode, runEpisode, seededDraw} from '../.worldmodel-build/index.js';
import {digest, packFrame, recordBytes, visualEpisode} from './retinal-replay.mjs';

const {values} = parseArgs({options: {
  output: {type: 'string'}, step: {type: 'string'}, model: {type: 'string'}, python: {type: 'string'},
  'visual-model': {type: 'string'}, 'visual-bayes': {type: 'string'}, 'reference-bayes': {type: 'string'},
}});
const multi = Boolean(values['visual-model']);
if (multi && (!values['visual-bayes'] || !values['reference-bayes'] || !values.model)) {
  throw new Error('Provide both JEPA checkpoints and their frozen Bayesian checkpoints.');
}
const root = resolve(values.output ?? 'runs/worldmodel/spatial-stage1/diagnostic');
const step = Number(values.step ?? .01);
const maxCommands = 12000;
await mkdir(root, {recursive: true});
await mkdir(join(root, 'host'));
if (multi) await mkdir(join(root, 'retina'));
const init = initialObservation();
const turn = (rotation, x, y) => [{x, y}, {x: 1-y, y: x}, {x: 1-x, y: 1-y}, {x: y, y: 1-x}][rotation];
const positional = rotation => (action, x, y) => ({action, at: turn(rotation, x, y)});
const release = {action: 'release'};
const requests = {}, pending = [];

async function collect(id, actions, appearanceSeed) {
  const rows = [];
  let position = 0;
  const controller = {
    metadata: {type: 'spatial-diagnostic-script', id},
    async decide() { return {raw: JSON.stringify(actions[position++])}; },
  };
  const episode = await runEpisode(controller, {step, maxCommands, trajectoryLimit: maxCommands, maxDecisions: actions.length},
    undefined, undefined, readings => {
      const row = executed(readings);
      if (row) rows.push(row);
    });
  assert.equal(rows.length, actions.length);
  assert.equal(replayEpisode(episode).status, 'verified');
  const relative = `host/${id}.json`;
  await writeFile(join(root, relative), JSON.stringify(episode), {flag: 'wx'});
  let retinal, retinalBytes;
  if (multi) {
    const frames = [];
    const stats = visualEpisode(episode, appearanceSeed, (frame, i, row) => {
      if (i) assert.deepEqual(row, rows[i - 1]);
      frames.push(packFrame(frame));
    });
    assert.equal(stats.count, rows.length + 1);
    retinalBytes = Buffer.concat(frames);
    const file = `retina/${id}.bin`;
    retinal = {file, sha256: digest(retinalBytes), seed: appearanceSeed, count: frames.length};
    await writeFile(join(root, file), retinalBytes, {flag: 'wx'});
  }
  return {rows, episode, relative, retinal, retinalBytes};
}

async function pair(id, prefix, choices, seed) {
  const first = await collect(`${id}-a`, [...prefix, choices[0]], seed);
  const second = await collect(`${id}-b`, [...prefix, choices[1]], seed);
  assert.deepEqual(first.rows.slice(0, -1), second.rows.slice(0, -1));
  if (multi) {
    const bytes = first.retinalBytes.length - recordBytes;
    assert.ok(first.retinalBytes.subarray(0, bytes).equals(second.retinalBytes.subarray(0, bytes)));
    assert.ok(first.retinalBytes.subarray(bytes + 1, bytes + 33).equals(second.retinalBytes.subarray(bytes + 1, bytes + 33)));
  }
  return {history: first.rows.slice(0, -1), results: [first.rows.at(-1), second.rows.at(-1)],
    host: [first.relative, second.relative], ...(multi && {retinal: [first.retinal, second.retinal]})};
}

async function instrument(split, id, history, actions, execute) {
  const seed = Number.parseInt(digest(id).slice(0, 8), 16) >>> 1;
  if (split === 'calibration') return execute(seed);
  const prefix = await collect(`${id}-prefix`, history, seed);
  requests[id] = {history: prefix.rows, actions, ...(multi && {retinal: prefix.retinal})};
  const result = {forecastId: id};
  pending.push(async () => {
    const completed = await execute(seed);
    assert.deepEqual(completed.history, prefix.rows, 'The forecast prefix must match the executed prefix.');
    if (multi) {
      for (const {file} of Array.isArray(completed.retinal) ? completed.retinal : [completed.retinal]) {
        const data = await readFile(join(root, file));
        assert.ok(data.subarray(0, -recordBytes).equals(prefix.retinalBytes), 'The retinal forecast prefix must match execution.');
      }
    }
    Object.assign(result, completed);
  });
  return result;
}

async function single(split, id, history, action) {
  return instrument(split, id, history, [action], async seed => {
    const run = await collect(id, [...history, action], seed);
    return {history: run.rows.slice(0, -1), result: run.rows.at(-1), host: run.relative,
      ...(multi && {retinal: run.retinal}),
      folded: run.episode.experiment.attempts.some(attempt => !attempt.operation && attempt.validation.status === 'accepted')};
  });
}

const pairFamilies = ['edge', 'contact', 'landmark', 'snap'];
const corpora = {};
for (const [split, seed] of [['calibration', 719], ['test', 1281]]) {
  const draw = seededDraw(seed);
  const paired = [], stationary = [], revision = [];
  for (let i = 0; i < 12; i++) {
    const rotation = i % 4, at = positional(rotation);
    const y = .30 + .38 * draw();
    const jitter = (draw() - .5) * .004;
    const caseid = `${split}-${i + 1}`;
    for (const family of pairFamilies) {
      let history, actions;
      if (family === 'edge') {
        const x = .965 + jitter;
        history = [at('beginTrace', .90, y), at('move', .986, y), at('move', x, y)];
        actions = [at('move', x + .022, y), at('move', x - .022, y)];
      } else if (family === 'contact') {
        const x = .988 + jitter;
        history = [at('beginTrace', .93, y), at('move', .996, y), at('move', x, y)];
        actions = [at('move', x - .022, y), at('move', x + .022, y)];
      } else if (family === 'landmark') {
        const x = .025 + jitter;
        history = [at('beginTrace', .08, .064), at('move', .008, .008), at('move', x, .025)];
        actions = [at('move', x - .012, .013), at('move', x + .012, .037)];
      } else {
        const x = .059 + jitter;
        history = [at('beginTrace', .006, .007), release, at('beginDrag', 1, 0),
          at('move', .12, .032), at('move', x, .014)];
        actions = [at('move', x - .030, .008), at('move', x + .030, .020)];
      }
      const id = `${caseid}-${family}`;
      paired.push({id, family, trial: await instrument(split, id, history, actions, seed => pair(id, history, actions, seed))});
    }

    const folded = i % 3 !== 0;
    const boundary = folded ? .5 : 1;
    const start = at('beginTrace', boundary - .11, .47);
    // Map an old feature on the intact sheet before committing the test fold.
    const transform = folded ? [
      at('beginTrace', .98, .22), at('move', .98, .68), release,
      at('beginDrag', 1, 0), at('move', 0, 0), release,
    ] : [];
    if (folded) {
      const probe = at('beginTrace', .98, .42);
      revision.push({id: caseid,
        before: await single(split, `${caseid}-revision-before`, transform.slice(0, 3), probe),
        after: await single(split, `${caseid}-revision-after`, transform, probe)});
    }
    const early = [...transform, start];
    const mapped = [...early, at('move', boundary - .015, .25), at('move', boundary - .015, .07),
      at('move', boundary - .015, .01), at('move', boundary - .015, .25), at('move', boundary - .015, .45), at('move', boundary - .015, .65), start];
    const locations = [
      ['visited', boundary - .015, .45],
      ['nearUnvisited', boundary - .028, .18 + jitter],
      ['farUnvisited', i % 2 ? boundary + .2 : boundary * .36, .78],
      ['boundaryLandmark', boundary - .004, .008 + jitter],
    ];
    for (const [category, x, yValue] of locations) {
      const id = `${caseid}-${category}`;
      const action = at('beginTrace', x, yValue);
      stationary.push({id, configuration: folded ? 'folded' : 'blank', category,
        early: await single(split, `${id}-early`, early, action),
        mapped: await single(split, `${id}-mapped`, mapped, action)});
    }
  }
  corpora[split] = {seed, paired, stationary, revision};
}
const transfer = [], transformations = [];
if (multi) {
  const draw = seededDraw(4319);
  for (let i = 0; i < 12; i++) {
    const rotation = i % 4, at = positional(rotation);
    const cut = .32 + .24 * draw();
    const mapped = [at('beginTrace', .1, .55 + .25 * draw()), at('move', .1, .35), release];
    const fold = [...mapped, at('beginDrag', 1, 1), at('move', 1 - cut, 1 - cut), release];
    const line = 2 - cut;
    const x = .97 - cut * (.26 + .34 * draw());
    const y = line - x;
    const location = at('beginTrace', x + (i % 2 ? .021 : -.013), y);
    transfer.push({id: `dog-ear-${i}`, trial: await single('test', `dog-ear-${i}`, fold, location)});
  }
  for (let i = 0; i < 6; i++) {
    const y = .2 + .6 * draw();
    const old = [{action: 'beginTrace', at: {x: .99, y}}, {action: 'move', at: {x: .99, y: y + .02}}, release];
    const fold = [...old, {action: 'beginDrag', at: {x: 1, y: 0}}, {action: 'move', at: {x: 0, y: 0}}, release];
    const traceFold = [{action: 'beginTrace', at: {x: .5, y}}, {action: 'move', at: {x: .5, y: y + .02}}, release];
    const dogEar = [...old, {action: 'beginDrag', at: {x: 1, y: 1}}, {action: 'move', at: {x: .56, y: .56}}, release];
    const traceDogEar = [{action: 'beginTrace', at: {x: .97, y: .9}}, release];
    for (const [operation, prefix, action, target] of [
      ['fold', [...old, ...fold.slice(old.length, -1)], release, {x: .99, y}],
      ['unfold', [...fold, ...traceFold], {action: 'unfold'}, {x: .99, y}],
      ['flip', [...dogEar, ...traceDogEar], {action: 'flip'}, {x: .97, y: .9}],
    ]) {
      const probe = {action: 'beginTrace', at: target};
      const id = `transformation-${operation}-${i}`;
      // Compare the same touch from a released pre-transformation state in the fold case.
      const before = operation === 'fold' ? old : prefix;
      transformations.push({id, operation,
        before: await single('test', id + '-before', before, probe),
        after: await single('test', id + '-after', [...prefix, action], probe)});
    }
  }
}
// The forecast process receives only prefixes and proposed actions. The held-out
// alternatives are executed on fresh replays only after its predictions are sealed.
const forecastInput = join(root, 'forecast-input.json');
const forecasts = join(root, 'forecasts.json');
await writeFile(forecastInput, JSON.stringify({version: 1, step, initial: init, requests}), {flag: 'wx'});
const python = values.python ?? process.env.WORLDMODEL_PYTHON ?? 'python';
const model = values.model ?? join(root, '..', 'spatial-model.pt');
const forecast = spawnSync(python, multi
  ? ['-m', 'worldmodel.evaluate_visuotactile', '--reference', model, '--reference-bayes', values['reference-bayes'],
    '--model', values['visual-model'], '--bayes', values['visual-bayes'], '--forecast-input', forecastInput, '--seal', forecasts]
  : ['-m', 'worldmodel.evaluate_spatial', '--model', model, '--forecast-input', forecastInput, '--forecast-output', forecasts],
{stdio: 'inherit'});
if (forecast.error) throw forecast.error;
if (forecast.status !== 0) throw new Error('Spatial forecasting failed. Held-out alternatives have not been executed.');
for (const execute of pending) await execute();
for (const split of Object.values(corpora)) {
  for (const item of split.stationary) {
    if (item.configuration === 'folded') assert.ok(item.mapped.folded, 'The diagnostic transformation must fold.');
    assert.deepEqual(item.early.history, item.mapped.history.slice(0, item.early.history.length));
  }
  for (const item of split.revision) {
    assert.notEqual(item.before.result.next.readings[0].sense.contact, item.after.result.next.readings[0].sense.contact);
  }
}
if (multi) {
  assert.ok(transfer.every(item => item.trial.folded), 'Every independent transfer silhouette must be physically realized.');
  assert.ok(transformations.every(({after}) => after.history.at(-1).next.readings.at(-1).sense.outcome === 'accepted'),
    'Every evaluated transformation must be accepted.');
}
await writeFile(join(root, 'cases.json'), JSON.stringify({version: 1, step, maxCommands, initial: init, ...corpora,
  ...(multi && {transfer, transformations})}),
  {flag: 'wx'});
console.log(`48 held-out pairs and 48 stationary locations from replay-verified motor commands in ${root}`);
