import {spawn} from 'node:child_process';
import assert from 'node:assert/strict';
import {createInterface} from 'node:readline';
import {mkdir, mkdtemp, open, rm, writeFile} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {MECHANICS_VERSION, TACTILE_VERSION, camera, compactExperiment, createExperiment, importExperiment, explorationMetrics, initialObservation, object, parseChoice, replayEpisode, retinalFrame,
  retinalSchedule, runEpisode, surfaces,
  serializeExperiment, version}
  from '../.worldmodel-build/index.js';
import {digest, packFrame, recordBytes, retinalSeed, visualEpisode} from './retinal-replay.mjs';
import {constructionObservations} from './construction-observations.mjs';

function connect(python, args, module = 'worldmodel.agent') {
  const child = spawn(python, ['-u', '-m', module, ...args], {stdio: ['pipe', 'pipe', 'inherit']});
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

function canonicalCapture(episode) {
  if (!episode.material) return episode;
  return {...episode, initial:compactExperiment(episode.initial),
    experiment:compactExperiment(episode.experiment, episode.initial.attempts.length)};
}

export async function writeEpisode(directory, episode, logMode = 'full') {
  const mixed = episode.decisions.some(decision => decision.source === 'human');
  const materialAttemptsAfter = [];
  let record = canonicalCapture(episode);
  const status = replayEpisode(record, mixed ? (index, experiment) => {
    materialAttemptsAfter[index] = experiment.attempts.length;
  } : undefined).status;
  if (status === 'verified') {
    const {decisionDetails, ...metrics} = explorationMetrics(episode);
    record = {...record, worldmodelBehavior: metrics, worldmodelDecisionMetrics: decisionDetails,
      ...(mixed ? {materialAttemptsAfter} : {})};
  }
  await writeFile(join(directory, 'episode.json'), JSON.stringify(record, null, logMode === 'compact' ? 0 : 2));
  const experiment = episode.material ? JSON.stringify(compactExperiment(episode.experiment)) : serializeExperiment(episode.experiment);
  await writeFile(join(directory, 'experiment.json'), experiment);
  return status;
}

export async function createPlayer(options) {
  const lifetime = options.lifetime;
  const visuotactile = options.visuotactile ?? false;
  const spatial = visuotactile || (options.spatial ?? false);
  const stage = visuotactile ? 'runs/worldmodel/visuotactile-stage15' : 'runs/worldmodel/spatial-stage1';
  const {
    seed = 17, maxDecisions = 250, maxCommands = spatial ? 32768 : 2048, control = 'curiosity',
    model = spatial ? join(stage, visuotactile ? 'visuotactile-model.pt' : 'spatial-model.pt') : 'runs/worldmodel/model.pt',
    python = process.env.WORLDMODEL_PYTHON ?? 'python', output = spatial ? join(stage, 'play') : 'runs/worldmodel/play',
    continual = false, freshStart = false, durable = false,
    bayes = spatial ? join(stage, visuotactile ? 'visuotactile-bayes.pt' : 'spatial-bayes.pt') : 'runs/worldmodel/bayes.pt', step = spatial ? .01 : undefined,
    motorModel, maxBout = 4, recordProjection = false,
    curiosityScore = spatial ? 'habituated-information-gain' : 'disagreement', motorBin = .25, intensityBin = .1, habituationAlpha = 1,
    candidates = 64, epsilon = .15, capacity = 50_000, interval = 32, updates = 8, threads = 2,
  } = options;
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0x7fffffff) throw new Error('Invalid play seed.');
  if (!['curiosity', 'random', 'untrained', 'motor-only'].includes(control) ||
      !['disagreement', 'information-gain', 'learning-progress', 'habituated-information-gain'].includes(curiosityScore)) {
    throw new Error('Unknown world-model control or curiosity score.');
  }
  const bayesian = curiosityScore !== 'disagreement';
  const persistent = continual || bayesian || durable;
  const resume = options.resume ?? (bayesian
    ? join(spatial ? stage : 'runs/worldmodel', `${curiosityScore}-${seed}-${control}${motorModel ? '-motor' : ''}.pt`)
    : join('runs/worldmodel', 'continual.pt'));
  if (freshStart && !persistent) throw new Error('--fresh-start applies to persistent play.');
  const root = resolve(output);
  await mkdir(root, {recursive: true});
  const args = ['--model', model, '--seed', seed, '--control', control, '--candidates', candidates,
    '--epsilon', epsilon, '--threads', threads, '--resume', resume, '--replay-capacity', capacity,
    '--update-interval', interval, '--updates', updates, '--curiosity-score', curiosityScore, '--bayes', bayes,
    '--motor-bin', motorBin, '--intensity-bin', intensityBin, '--habituation-alpha', habituationAlpha].map(String);
  if (continual) args.push('--continual');
  if (freshStart) args.push('--fresh-start');
  if (durable) args.push('--durable');
  if (spatial) args.push('--spatial', '--movement-step', String(step));
  if (visuotactile) args.push('--visuotactile');
  if (motorModel) args.push('--motor-model', motorModel, '--max-bout', String(maxBout));
  const lockPath = resolve(resume + '.lock');
  let lock, bridge;
  async function close() {
    try { await bridge?.close(); }
    finally {
      if (lock) {
        await lock.close();
        await rm(lockPath);
      }
    }
  }
  try {
    if (persistent && !lifetime) {
      await mkdir(dirname(lockPath), {recursive: true});
      lock = await open(lockPath, 'wx');
    }
    bridge = lifetime
      ? connect(python, lifetime.args, 'worldmodel.continual_lifetime')
      : connect(python, args);
  } catch (failure) {
    await close();
    throw failure;
  }

  let episodeNumber = 0;
  async function playEpisode(initial, signal, logMode = 'full', boundary = {}) {
    const directory = await mkdtemp(join(root, `${control}-${seed}-`));
    const logs = [], projected = [], retinal = [];
    const paper = boundary.paper;
    const origin = paper?.carry?.hand;
    const initialTouch = initialObservation(origin);
    if (paper) initial = paper.carry ? importExperiment(JSON.stringify(paper.carry.experiment)) : createExperiment(undefined, true);
    const appearanceSeed = (seed ^ retinalSeed ^ 0x2b745c ^ (boundary.episodeIndex ?? episodeNumber++)) >>> 0;
    const visual = i => ({visual: retinal[i].toString('base64')});
    let episode, final, error, awaiting, socialRecord;
    const social = lifetime?.social;
    const displayBoundary = state => ({...state, paper:state.paper ? surfaces(state.paper) : undefined});
    let lastBoundary;
    let resetDone = false;
    const eye = boundary.eye35;
    let pose = initialTouch.motor, mode = initialTouch.handMode, tension = false, scene35;
    let switches = 0, inspecting = Boolean(eye?.active), physical = 0;
    const checks = [];
    function closeFrame(scene, motor, tick) {
      const extent = camera.extent / 8;
      return packFrame(retinalFrame(scene, retinalSchedule(350017 ^ 0x35c105e, tick), true,
        {extent, minX: motor.x - extent / 2, maxY: motor.y + extent / 2}));
    }
    async function sample35(checkOnly = false) {
      const tick = eye.B + physical + switches;
      const frame = closeFrame(scene35, pose, tick);
      const hash = digest(frame);
      checks.push({index: physical, tick, pose: {...pose}, hash});
      if (checkOnly) assert.equal(hash, eye.hash, 'Retained optical frame disagrees with the restored sheet');
      else await bridge.request('crop35', {frame: frame.toString('base64')});
    }
    async function pushFeedback(signal) {
      if (!awaiting) return;
      const {decisionIndex, action, readings, complete, motorEvidence} = awaiting;
      awaiting = undefined;
      const last = readings.at(-1);
      const observation = {motor: last.sense.motor, handMode: last.handMode, readings};
      const before = projected.at(-1)?.next ?? initialTouch;
      if (spatial || recordProjection || motorModel) projected.push({decision: decisionIndex, action, complete, next: observation});
      const {log} = await bridge.request('observe', {action, complete, observation,
        ...(visuotactile && complete && visual(decisionIndex + 1))}, signal);
      if (eye) {
        if (complete) physical++;
        pose = observation.motor;
        mode = observation.handMode;
        if (!complete || action.action === 'release' || action.action === 'beginDrag') inspecting = false;
        if (inspecting) await sample35();
      }
      const choice = logs[decisionIndex];
      Object.assign(choice, log);
      if (social && choice.source === 'human') {
        choice.motorExecuted = true;
        social.primitive({physicalIndex:decisionIndex, autonomousIndex:boundary.start+social.boundaryState.autonomous,
          action, complete, motor:motorEvidence, priorObservation:before, observation, context:choice.context,
          postContext:log.postContext ?? null, learningBoundary:log.learningBoundary, forecastSha256:choice.forecastSha256,
          retinalBefore:visual(decisionIndex).visual, retinalAfter:complete ? visual(decisionIndex+1).visual : null,
          visionAvailableBefore:Boolean(retinal[decisionIndex][0]),
          visionAvailableAfter:complete ? Boolean(retinal[decisionIndex+1][0]) : null,
          outcome:readings.map(r => r.sense.outcome).filter(Boolean).at(-1) ?? null});
      }
    }
    try {
      const reset = () => bridge.request('reset', {sensoryVersion: TACTILE_VERSION, observation: initialTouch, logMode,
        ...(visuotactile && visual(0))}, signal ? AbortSignal.any([signal, AbortSignal.timeout(60_000)]) : undefined);
      if (!visuotactile) await reset();
      async function feedback(request) {
        if (visuotactile && !resetDone) {
          await reset();
          resetDone = true;
          if (inspecting) await sample35(true);
        }
        await pushFeedback(request);
      }
      episode = await runEpisode({
        metadata: {type: 'worldmodel', policy: control, seed, continual, curiosityScore,
          ...(motorModel && {motorRepertoire: 'learned', maxBout}), ...(spatial && {spatial: true}),
          ...(visuotactile && {visuotactile, appearanceSeed}),
          ...(lifetime?.materialEdges && {optics: 'material-edges-v1'}),
          ...(lifetime?.visualPredictor && {visualPredictor: lifetime.visualPredictor}),
          ...(lifetime?.mechanics && {mechanics: lifetime.mechanics, mechanicsVersion: MECHANICS_VERSION}),
          ...(lifetime && {lifetimeEpisode: boundary.episodeIndex, lifetimeStart: boundary.start})},
        async decide(_view, request) {
          if (!social) await feedback(request);
          if (eye) {
            for (;;) {
              const remaining = boundary.maxDecisions - physical - switches;
              assert(remaining > 0);
              const legal = tension || mode === 'dragging' || remaining === 1 ? null :
                inspecting ? 'endInspect' : 'beginInspect';
              const reply = await bridge.request('inspect35', {legal, remaining}, request);
              if (reply.switch === null) break;
              assert(legal && reply.switch === legal);
              switches++;
              inspecting = !inspecting;
              if (inspecting) await sample35();
            }
          }
          const {action, log} = await bridge.request('choose', {}, request);
          const raw = JSON.stringify(action);
          const choice = parseChoice(raw);
          if (choice.action === 'stop' || choice.note !== undefined || !object(log)) {
            throw new Error('Expected one motor choice and its score log.');
          }
          logs.push({decision: logs.length, ...log});
          if (lifetime && logs.length === 2
              && process.env.CLYDIE_TEST_INTERRUPT_CAPTURE === String(boundary.episodeIndex + 1)) {
            process.exit(89);
          }
          return {raw};
        },
      }, {maxDecisions: boundary.maxDecisions ?? maxDecisions, maxCommands,
        trajectoryLimit: Math.max(2048, maxCommands), ...(step !== undefined && {step})},
      initial, signal, result => { awaiting = result; }, visuotactile ? (paper, result) => {
        if (eye) scene35 = paper;
        const i = result ? result.decisionIndex + 1 : 0;
        if (i !== retinal.length) throw new Error('Noncontiguous live retinal observations.');
        retinal.push(packFrame(retinalFrame(paper, retinalSchedule(appearanceSeed, i), lifetime?.materialEdges)));
      } : undefined, social && {
        ...(eye && {extraChoicesSpent: () => switches}),
        async before(state, request, relaxOpening) {
          if (eye) tension = Boolean(state.underTension);
          await feedback();
          return social.before(displayBoundary(state), request, relaxOpening && (() => displayBoundary(relaxOpening())));
        },
        ...(social.presenting && {present:state => { lastBoundary = state; }}),
        async forecast(action, request) {
          const {log} = await bridge.request('human', {action}, request);
          logs.push({decision:logs.length, ...log});
        },
      }, paper && {origin});
      await pushFeedback();
      if (lastBoundary) social.publishBoundary(displayBoundary(lastBoundary));
      socialRecord = social?.end(episode.ending);
      final = await bridge.request('finish', {});
    } catch (failure) {
      error = failure;
      socialRecord = social?.end('error');
    }
    const motorReplay = episode ? await writeEpisode(directory, episode, logMode) : null;
    if (visuotactile && motorReplay === 'verified') {
      const independent = [], scenes = [];
      const canonical = canonicalCapture(episode);
      const construction = lifetime?.mechanics && constructionObservations(canonical, lifetime.constructionGallery, Boolean(lifetime.stage31));
      const replay = visualEpisode(canonical, appearanceSeed, (frame, i, transition, scene) => {
        if (!packFrame(frame).equals(retinal[i])) throw new Error('Retinal replay disagrees with live play.');
        if (lifetime) {
          if (transition) independent.push(transition);
          scenes.push(scene ?? null);
        }
        if (construction) construction.onFrame(transition);
      }, construction ? construction.onDecision : undefined);
      if (eye) {
        let next = 0;
        const check = replayEpisode(canonical, undefined, (scene, result) => {
          const index = result ? result.decisionIndex + 1 : 0;
          while (next < checks.length && checks[next].index === index) {
            const c = checks[next++];
            assert.equal(digest(closeFrame(scene, c.pose, c.tick)), c.hash, 'Close-up replay mismatch');
          }
        });
        assert.equal(check.status, 'verified');
        assert.equal(next, checks.length);
        assert(physical + switches <= boundary.maxDecisions);
      }
      if (construction) await construction.write(directory);
      const data = Buffer.concat(retinal);
      if (replay.count !== retinal.length) throw new Error('Visual replay length disagrees with live play.');
      await writeFile(join(directory, 'retina.bin'), data);
      await writeFile(join(directory, 'retina.json'), JSON.stringify({
        camera, seed: appearanceSeed, recordBytes, count: replay.count, sha256: digest(data), ...replay.available,
      }));
      if (lifetime) {
        assert.deepEqual(independent, projected.filter(row => row.complete).map(({complete, ...row}) => row));
        await writeFile(join(directory, 'experience-verified.json'), JSON.stringify({
          initial: initialTouch, transitions: independent, scenes, transforms: replay.transformations,
        }));
      }
    }
    if (paper && episode?.material) {
      await writeFile(join(directory, 'paper.json'), JSON.stringify({
        start:paper.start, policySequence:paper.policySequence,
        carry:{experiment:compactExperiment(episode.experiment), hand:episode.material.end},
      }));
    }
    if (spatial || recordProjection || motorModel) await writeFile(join(directory, 'projected.json'), JSON.stringify(projected));
    await writeFile(join(directory, 'worldmodel.json'), JSON.stringify({
      version, sensoryVersion: TACTILE_VERSION, engineRevision: episode?.experiment.engine.revision,
      seed, control, continual, freshStart, model, resume: persistent && !durable ? resume : null,
      curiosityScore, ...(motorModel && {motorModel, maxBout}), ...(step !== undefined && {step, maxCommands}),
      ...(lifetime?.visualPredictor && {visualPredictor: lifetime.visualPredictor}),
      ...(spatial && {spatial}), ...(visuotactile && {visuotactile}), logMode, motorReplay, ending: episode?.ending ?? 'bridge-error',
      decisions: logs, final, ...(socialRecord && {social:socialRecord}), error: error?.message ?? episode?.decisions.find(d => d.error)?.error,
    }, null, logMode === 'compact' ? 0 : 2));
    if (error || motorReplay !== 'verified' || episode.decisions.some(d => d.error)) {
      throw new Error(`Play failed. Inspect ${directory}.`, {cause: error});
    }
    return {directory, episode, final};
  }
  return {playEpisode, close, ...(lifetime && {
    lifetimeStatus: () => bridge.request('status', {}, AbortSignal.timeout(1_200_000)),
    commitEpisode: directory => bridge.request('commit', {directory}, AbortSignal.timeout(1_200_000)),
  })};
}

export async function play(options, initial, signal) {
  const player = await createPlayer(options);
  try { return (await player.playEpisode(initial, signal, options.logMode)).directory; }
  finally { await player.close(); }
}
