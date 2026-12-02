import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {mkdir, mkdtemp, open, rm, writeFile} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {TACTILE_VERSION, explorationMetrics, initialObservation, object, parseChoice, replayEpisode, runEpisode,
  serializeExperiment, version}
  from '../.worldmodel-build/index.js';

function connect(python, args) {
  const child = spawn(python, ['-u', '-m', 'worldmodel.agent', ...args], {stdio: ['pipe', 'pipe', 'inherit']});
  const lines = createInterface({input: child.stdout});
  let pending, failure, nextId = 0;
  const fail = error => {
    failure ??= error;
    pending?.reject(failure);
  };
  child.on('error', fail);
  child.stdin.on('error', fail);
  const done = new Promise(resolve => child.once('close', code => {
    fail(new Error(`World-model process exited with code ${code}.`));
    resolve();
  }));
  lines.on('line', line => {
    try {
      const reply = JSON.parse(line);
      if (!pending || !object(reply) || reply.version !== version ||
          reply.id !== pending.id || reply.kind !== pending.kind) {
        throw new Error('Unexpected world-model reply.');
      }
      pending.resolve(reply);
    } catch (error) {
      fail(error);
    }
  });
  async function request(kind, payload, signal = AbortSignal.timeout(60_000)) {
    if (failure) throw failure;
    if (pending) throw new Error('Only one world-model request may be outstanding.');
    signal.throwIfAborted();
    const id = nextId++;
    const cancel = () => fail(new Error('World-model request interrupted.'));
    try {
      return await new Promise((resolve, reject) => {
        pending = {id, kind, resolve, reject};
        signal.addEventListener('abort', cancel, {once: true});
        child.stdin.write(JSON.stringify({version, id, kind, ...payload}) + '\n');
      });
    } finally {
      signal.removeEventListener('abort', cancel);
      pending = undefined;
    }
  }
  async function close() {
    child.stdin.end();
    if (failure) child.kill();
    const timer = setTimeout(() => child.kill('SIGKILL'), 3000);
    try { await done; }
    finally { clearTimeout(timer); lines.close(); }
  }
  return {request, close};
}

export async function writeEpisode(directory, episode) {
  const status = replayEpisode(episode).status;
  const record = status === 'verified' ? {...episode, worldmodelBehavior: explorationMetrics(episode)} : episode;
  await writeFile(join(directory, 'episode.json'), JSON.stringify(record, null, 2));
  await writeFile(join(directory, 'experiment.json'), serializeExperiment(episode.experiment));
  return status;
}

export async function play(options, initial, signal) {
  const {
    seed = 17, maxDecisions = 250, maxCommands = 2048, control = 'curiosity', model = 'runs/worldmodel/model.pt',
    python = process.env.WORLDMODEL_PYTHON ?? 'python', output = 'runs/worldmodel/play',
    continual = false, freshStart = false, resume = 'runs/worldmodel/continual.pt',
    candidates = 64, epsilon = .15, capacity = 50_000, interval = 32, updates = 8, threads = 2,
  } = options;
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0x7fffffff) throw new Error('Invalid play seed.');
  if (freshStart && !continual) throw new Error('--fresh-start applies to continual play.');
  const root = resolve(output);
  await mkdir(root, {recursive: true});
  const directory = await mkdtemp(join(root, `${control}-${seed}-`));
  const args = ['--model', model, '--seed', seed, '--control', control, '--candidates', candidates,
    '--epsilon', epsilon, '--threads', threads, '--resume', resume, '--replay-capacity', capacity,
    '--update-interval', interval, '--updates', updates].map(String);
  if (continual) args.push('--continual');
  if (freshStart) args.push('--fresh-start');
  const lockPath = resolve(resume + '.lock');
  let lock;
  if (continual) {
    await mkdir(dirname(lockPath), {recursive: true});
    lock = await open(lockPath, 'wx');
  }
  const bridge = connect(python, args);
  const logs = [];
  let episode, final, error, awaiting;
  async function pushFeedback(signal) {
    if (!awaiting) return;
    const {decisionIndex, action, readings, complete} = awaiting;
    awaiting = undefined;
    const last = readings.at(-1);
    const {log} = await bridge.request('observe', {
      action, complete, observation: {motor: last.sense.motor, handMode: last.handMode, readings},
    }, signal);
    Object.assign(logs[decisionIndex], log);
  }
  try {
    await bridge.request('reset', {sensoryVersion: TACTILE_VERSION, observation: initialObservation()},
      signal ? AbortSignal.any([signal, AbortSignal.timeout(60_000)]) : undefined);
    episode = await runEpisode({
      metadata: {type: 'worldmodel', policy: control, seed, continual},
      async decide(_view, request) {
        await pushFeedback(request);
        const {action, log} = await bridge.request('choose', {}, request);
        const raw = JSON.stringify(action);
        const choice = parseChoice(raw);
        if (choice.action === 'stop' || choice.note !== undefined || !object(log)) {
          throw new Error('Expected one motor choice and its score log.');
        }
        logs.push({decision: logs.length, ...log});
        return {raw};
      },
    }, {maxDecisions, maxCommands}, initial, signal, result => { awaiting = result; });
    await pushFeedback();
    final = await bridge.request('finish', {});
  } catch (failure) {
    error = failure;
  } finally {
    await bridge.close();
    if (lock) {
      await lock.close();
      await rm(lockPath);
    }
  }
  const motorReplay = episode ? await writeEpisode(directory, episode) : null;
  await writeFile(join(directory, 'worldmodel.json'), JSON.stringify({
    version, sensoryVersion: TACTILE_VERSION, engineRevision: episode?.experiment.engine.revision,
    seed, control, continual, freshStart, model, resume: continual ? resume : null,
    motorReplay, ending: episode?.ending ?? 'bridge-error',
    decisions: logs, final, error: error?.message ?? episode?.decisions.find(d => d.error)?.error,
  }, null, 2));
  if (error || motorReplay !== 'verified' || episode.decisions.some(d => d.error)) {
    throw new Error(`Play failed. Inspect ${directory}.`, {cause: error});
  }
  return directory;
}
