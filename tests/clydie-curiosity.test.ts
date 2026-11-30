import {afterEach, expect, it, vi} from 'vitest';
import {boredomPolicy, createBoredomTracker, createCuriosity, curiosityConfig} from '../src/clydie/curiosity';
import {clydieController, lmstudioController, replayEpisode, runEpisode} from '../src/clydie/episode';
import {standingObjective, type Choice, type ExplorationMode, type View} from '../src/clydie/protocol';

const view: View = {handMode: 'idle', motor: {x: 0, y: 0}, nextMotorIndex: 0, recent: [], sensoryMemory: [],
  inquiryNotebook: [], omittedInquiryNotes: 0};
const quiet = {motor: view.motor, snapped: false, outcome: null, contact: null, proximity: 0, events: [], omittedEvents: 0};
const flip = {action: 'flip'} as const;
const objectivePrefix = `${standingObjective}\n\nHand-state snapshot (host observation, not a user request):\n`;
function objectiveSnapshot(content: string) {
  expect(content.startsWith(objectivePrefix)).toBe(true);
  return JSON.parse(content.slice(objectivePrefix.length));
}

it('computes posterior-to-prior Dirichlet KL and its predictive expectation in bits', () => {
  const model = createCuriosity();
  const first = model.predict(view, flip);
  const h10 = 7381 / 2520;
  const firstGain = (Math.log(10) + 1 - h10) / Math.LN2;
  expect(first.probabilities).toEqual(Array(10).fill(.1));
  expect(first.expectedInformationGainBits).toBeCloseTo(firstGain, 12);
  expect(model.update(first, [quiet])).toMatchObject({outcome: 'no-event', priorObservations: 0,
    realizedInformationGainBits: expect.closeTo(firstGain, 12)});

  const second = model.predict(view, flip);
  const h11 = h10 + 1 / 11;
  const repeatGain = (Math.log(11 / 2) + 1.5 - h11) / Math.LN2;
  const rareGain = (Math.log(11) + 1 - h11) / Math.LN2;
  expect(second.probabilities[curiosityConfig.outcomes.indexOf('no-event')]).toBe(2 / 11);
  expect(second.expectedInformationGainBits).toBeCloseTo((2 * repeatGain + 9 * rareGain) / 11, 12);
  const rejection = model.update(second, [{...quiet, outcome: 'rejected'}]);
  expect(rejection.outcome).toBe('rejected');
  expect(rejection.realizedInformationGainBits).toBeCloseTo(rareGain, 12);
});

it.each([false, true])('loses epistemic interest with repeated evidence (alternating outcomes %s)', alternate => {
  const model = createCuriosity();
  let previous = Infinity;
  for (let i = 0; i < 300; i++) {
    const p = model.predict(view, flip);
    if (!alternate) expect(p.expectedInformationGainBits).toBeLessThan(previous);
    model.update(p, [alternate && i % 2 ? {...quiet, outcome: 'accepted'} : quiet]);
    previous = p.expectedInformationGainBits;
  }
  const last = model.predict(view, flip);
  expect(last.priorObservations).toBe(300);
  expect(last.expectedInformationGainBits).toBeGreaterThan(0);
  expect(last.expectedInformationGainBits).toBeLessThan(.025);
  if (alternate) expect(last.probabilities[curiosityConfig.outcomes.indexOf('accepted')]).toBeGreaterThan(.48);
});

it('generalizes across nearby destinations while distinguishing displacement and hand state', () => {
  const model = createCuriosity();
  const move = (x: number) => ({action: 'move', at: {x, y: .02}} as const);
  model.update(model.predict(view, move(.1)), [quiet]);
  expect(model.predict(view, move(.11)).priorObservations).toBe(1);
  expect(model.predict(view, move(.9)).priorObservations).toBe(0);
  expect(model.predict({...view, handMode: 'tracing'}, move(.1)).priorObservations).toBe(0);
});

it('flags the third low score and resets at exactly 0.05 bits', () => {
  const isBoring = createBoredomTracker();
  const scores = [.04, .03, .02, .01, .05, .04, .03, .02];
  expect(scores.map(isBoring)).toEqual([false, false, true, true, false, false, false, true]);
});

afterEach(() => vi.unstubAllGlobals());
async function simulate(choices: (Choice | 'invalid')[], explorationMode?: ExplorationMode | 'live' | 'bare-flag' | 'explained-flag',
  maxCommands = 100, recentLimit = 1) {
  let i = 0;
  const requests: {messages: {role: string; content: string}[]; tools: object[]}[] = [];
  vi.stubGlobal('fetch', async (_url: URL, init: RequestInit) => {
    requests.push(JSON.parse(init.body as string));
    const choice = choices[i++];
    if (!choice) throw new Error('Unexpected inference');
    const calls = choice === 'invalid' ? [] : [{id: 'call' + i, type: 'function', function: {name: choice.action,
      arguments: JSON.stringify('at' in choice ? choice.at : {})}}];
    return Response.json({choices: [{message: {role: 'assistant', tool_calls: calls}}]});
  });
  const live = explorationMode === 'live';
  const bareFlag = explorationMode === 'bare-flag';
  const explainedFlag = explorationMode === 'explained-flag';
  const archived = bareFlag || explainedFlag;
  const model = live ? clydieController('mock', {seed: 17}) :
    lmstudioController('mock', {interaction: 'native-tools', context: 8192,
      explorationMode: archived ? 'bayesian' : explorationMode,
      ...(archived && {seed: 17, cueAfterToolResult: true, hostOnlyRetries: true, confirmStop: true, explainBoredom: explainedFlag})});
  if (bareFlag) model.metadata.boredomPolicy = boredomPolicy;
  const r = await runEpisode(model, {recentLimit, maxCommands, ...((live || archived) && {maxDecisions: choices.length})});
  return {r, requests};
}

it('keeps the task in one user message through compaction and learns once per executed choice', async () => {
  const badGrip: Choice = {action: 'beginDrag', at: {x: .5, y: .5}};
  const choices: (Choice | 'invalid')[] = [badGrip, badGrip, 'invalid', {action: 'move', at: {x: .937, y: .5}}, {action: 'stop'}];
  const baseline = await simulate(choices);
  const explicit = await simulate(choices, 'baseline');
  expect(explicit.requests).toEqual(baseline.requests);
  expect(explicit.r.controller).toEqual(baseline.r.controller);
  expect(baseline.r.version).toBe(6);
  expect(JSON.stringify(baseline.requests)).not.toContain(standingObjective);
  for (const mode of ['task', 'bayesian'] as const) {
    const {r, requests} = await simulate(choices, mode);
    expect(r.ending).toBe('agent-stop');
    expect(r.version).toBe(6);
    expect(r.trajectory).toEqual(baseline.r.trajectory);
    expect(r.experiment).toEqual(baseline.r.experiment);
    expect(r.decisions[3].motorCount).toBeGreaterThan(1);
    expect(requests).toHaveLength(5);
    for (const [i, {messages}] of requests.entries()) {
      expect(messages.filter(m => m.content?.includes(standingObjective))).toHaveLength(1);
      expect(messages[1].role).toBe('user');
      expect(objectiveSnapshot(messages[1].content)).not.toHaveProperty('correction');
      expect(messages.filter(m => m.role !== 'user').some(m => m.content?.includes(standingObjective))).toBe(false);
      if (i) expect(messages.at(-1)?.role).toBe(i === 3 ? 'user' : 'tool');
    }
    expect(objectiveSnapshot(requests[0].messages[1].content)).toMatchObject({nextMotorIndex: 0, motor: {x: 0, y: 0}});
    expect(requests[3].messages.at(-1)).toMatchObject({role: 'user',
      content: expect.stringContaining('[Host protocol notice — not a human request]\nRequest exactly one motor function.')});
    expect(objectiveSnapshot(requests[4].messages[1].content).nextMotorIndex).toBeGreaterThan(0);
    expect(replayEpisode(JSON.parse(JSON.stringify(r))).status).toBe('verified');
    if (mode === 'task') {
      expect(r.curiosity).toBeUndefined();
      expect(r.decisions.every(d => !d.prediction)).toBe(true);
      expect(JSON.stringify(requests)).not.toContain('realizedInformationGainBits');
      continue;
    }
    expect(r.curiosity).toEqual(curiosityConfig);
    const reports = r.decisions.map(d => d.tool && JSON.parse(d.tool.result.content));
    expect(reports.filter(report => report?.learning)).toHaveLength(3);
    expect(reports[0].learning).toMatchObject({outcome: 'grip-failed', priorObservations: 0});
    expect(reports[3].positions).toHaveLength(r.decisions[3].motorCount);
    expect(reports[3].positions.at(-1)).toEqual([.937, .5]);
    expect(JSON.parse(requests.at(-1)!.messages.at(-1)!.content).learning).toEqual(reports[3].learning);
    expect(r.decisions[4].prediction).toBeUndefined();
    expect(reports[4].learning).toBeUndefined();
    for (const change of [
      (copy: typeof r) => { copy.decisions[0].prediction!.expectedInformationGainBits++; },
      (copy: typeof r) => { copy.decisions[0].prediction!.probabilities[0] = 0; },
      (copy: typeof r) => {
        const result = copy.decisions[3].tool!.result;
        const report = JSON.parse(result.content);
        report.learning.realizedInformationGainBits++;
        result.content = JSON.stringify(report);
      },
    ]) {
      const copy = structuredClone(r);
      change(copy);
      expect(() => replayEpisode(copy)).toThrow(/disagrees/);
    }
  }
});

it('keeps task and Bayesian instructions identical before feedback', async () => {
  const choice: Choice[] = [{action: 'stop'}];
  const task = await simulate(choice, 'task');
  const bayesian = await simulate(choice, 'bayesian');
  expect(task.requests[0].messages).toEqual(bayesian.requests[0].messages);
  expect(task.r.controller.instructions).toBe(bayesian.r.controller.instructions);
  expect(replayEpisode(task.r).status).toBe('verified');
  expect(replayEpisode(bayesian.r).status).toBe('verified');
});

it('keeps a first-choice protocol correction out of the standing user instruction', async () => {
  const {r, requests} = await simulate(['invalid', {action: 'stop'}], 'task');
  const messages = requests[1].messages;
  expect(messages.map(m => m.role)).toEqual(['system', 'user', 'assistant', 'user']);
  expect(objectiveSnapshot(messages[1].content).correction).toBeUndefined();
  expect(messages[3].content).toContain('[Host protocol notice — not a human request]');
  expect(replayEpisode(r).status).toBe('verified');
});

it('scores only the executed prefix of an interrupted move and starts fresh each episode', async () => {
  const choices: Choice[] = [{action: 'move', at: {x: 1, y: 0}}];
  const a = (await simulate(choices, 'bayesian', 2)).r;
  const b = (await simulate(choices, 'bayesian', 2)).r;
  expect(a.ending).toBe('motor-limit');
  expect(a.decisions[0].prediction).toEqual(b.decisions[0].prediction);
  expect(a.decisions[0].tool).toEqual(b.decisions[0].tool);
  expect(JSON.parse(a.decisions[0].tool!.result.content)).toMatchObject({
    positions: [[.125, 0], [.25, 0]], learning: {priorObservations: 0},
  });
  expect(replayEpisode(a).status).toBe('verified');
});

it('counts multi-sample moves as single observations when the experiment is repeated', async () => {
  const trace: Choice = {action: 'beginTrace', at: {x: .2, y: .2}};
  const move: Choice = {action: 'move', at: {x: .937, y: .2}};
  const {r} = await simulate([trace, move, trace, move, {action: 'stop'}], 'bayesian');
  expect(r.ending).toBe('agent-stop');
  const [first, repeat] = [r.decisions[1], r.decisions[3]];
  expect(first.motorCount).toBeGreaterThan(1);
  expect(repeat.motorCount).toBe(first.motorCount);
  expect(first.prediction?.priorObservations).toBe(0);
  expect(repeat.prediction?.context).toBe(first.prediction?.context);
  expect(repeat.prediction?.priorObservations).toBe(1);
  expect(replayEpisode(r).status).toBe('verified');
});

it('records diminishing information gain for a repeated failed grip', async () => {
  const grip: Choice = {action: 'beginDrag', at: {x: .5, y: .5}};
  const {r} = await simulate([...Array(12).fill(grip), {action: 'stop'}], 'bayesian');
  expect(r.ending).toBe('agent-stop');
  const gains = r.decisions.slice(1, -1).map(d => JSON.parse(d.tool!.result.content).learning);
  for (const [i, gain] of gains.entries()) {
    expect(gain.outcome).toBe('grip-failed');
    expect(gain).not.toHaveProperty('boring');
    if (i) {
      expect(gain.priorObservations).toBe(gains[i - 1].priorObservations + 1);
      expect(gain.expectedInformationGainBits).toBeLessThan(gains[i - 1].expectedInformationGainBits);
    }
  }
  expect(replayEpisode(r).status).toBe('verified');
});

it('counts one score per multi-step call across contexts and unscored decisions', async () => {
  const left: Choice = {action: 'move', at: {x: -1, y: -.5}};
  const right: Choice = {action: 'move', at: {x: -.5, y: -.5}};
  const warmup = Array.from({length: 16}, (_, i) => i % 2 === 0 ? right : left);
  const choices: (Choice | 'invalid')[] = [
    {action: 'beginTrace', at: left.at}, ...warmup, 'invalid', left, {action: 'stop'}, right, right, left,
  ];
  const {r, requests} = await simulate(choices, 'live');
  expect(r.ending).toBe('decision-limit');
  expect(r.settings.recentLimit).toBe(1);
  const [first, second, invalid, beforeFlag, stop, third, afterFlag, fourth] = r.decisions.slice(15);
  expect(first.prediction?.context).not.toBe(second.prediction?.context);
  expect(third.prediction?.context).toBe(first.prediction?.context);
  expect(fourth.prediction?.context).toBe(second.prediction?.context);
  expect(r.decisions.slice(15).map(d => d.motorCount)).toEqual([4, 4, 0, 0, 0, 4, 0, 4]);
  expect(invalid.error).toBeDefined();
  expect(invalid.tool).toBeUndefined();
  expect([beforeFlag.noOpReason, afterFlag.noOpReason]).toEqual(['stationary-move', 'stationary-move']);
  expect(JSON.parse(stop.tool!.result.content)).toMatchObject({stopStatus: 'pending'});
  expect(JSON.parse(stop.tool!.result.content)).not.toHaveProperty('learning');
  const scores = [first, second, third, fourth].map(d => JSON.parse(d.tool!.result.content).learning);
  expect(scores.map(score => score.priorObservations)).toEqual([7, 7, 8, 8]);
  expect(scores.every(score => score.realizedInformationGainBits < .05)).toBe(true);
  for (const score of scores.slice(0, 2)) expect(score).not.toHaveProperty('boring');
  for (const score of scores.slice(2)) expect(score.boring).toBe(true);
  const retry = requests.at(-1)!.messages.slice(-2);
  expect(retry).toEqual([third.tool!.result, hostNotice(
    'Action rejected (decision 22). The hand did not move. Your hand is already at (-0.5, -0.5). Move takes an absolute destination. ' +
    `Choose another destination or a different motor action. ${explainBoredom} Call exactly one motor function.`)]);
  expect(replayEpisode(JSON.parse(JSON.stringify(r))).status).toBe('verified');
});

const corner = {x: 1, y: 1};
const stationary: Choice = {action: 'move', at: corner};
const tinyChoices: Choice[] = [{action: 'beginTrace', at: corner}, ...Array<Choice>(29).fill(stationary)];
const hostNotice = (instruction: string) => ({role: 'user', content: `[Host protocol notice — not a human request]\n${instruction}`});
const explainBoredom = '`boring: true` means each of your last three scored actions added little information to the predictor. ' +
  'Consider a different action that could teach you something new.';
const actionCue = 'Request exactly one motor function.';
const stopCue = 'Call `stop` again to end this episode, or choose another motor function to continue exploring.';

it('replays the PR #50 Tiny actions with the original explanatory notices', async () => {
  const {r, requests} = await simulate(tinyChoices, 'explained-flag', 1024, 6);
  expect(r.controller.boredomPolicy).toBe('three-low-gains-v1');
  expect(r.controller.boredomCuePolicy).toBe('explain-latest-flag-v1');
  expect(r.controller.noOpPolicy).toBeUndefined();
  expect(r.ending).toBe('decision-limit');
  expect(r.decisions).toHaveLength(30);
  expect(r.decisions.slice(1).map(d => d.motorCount)).toEqual(Array(29).fill(1));
  const learning = r.decisions.map(d => JSON.parse(d.tool!.result.content).learning);
  expect(learning.slice(0, 10).every(result => !Object.hasOwn(result, 'boring'))).toBe(true);
  expect(learning.slice(10).every(result => result.boring === true)).toBe(true);
  expect(learning[7].realizedInformationGainBits).toBeGreaterThanOrEqual(.05);
  for (const result of learning.slice(8, 11)) expect(result.realizedInformationGainBits).toBeLessThan(.05);

  const exchange = r.decisions[10].tool!;
  const {messages} = requests[11];
  expect(requests.slice(0, 11).every(request => !JSON.stringify(request).includes('boring'))).toBe(true);
  expect(messages.slice(-3)).toEqual([
    {role: 'assistant', content: null, tool_calls: [exchange.call]},
    exchange.result,
    hostNotice(`${explainBoredom} ${actionCue}`),
  ]);
  expect(messages.filter(m => m.content?.includes('"boring"'))).toEqual([exchange.result]);
  expect(messages.length).toBeLessThan(2 + 6 * 2 + 1);
  for (const [i, request] of requests.entries()) {
    const inputBytes = new TextEncoder().encode(JSON.stringify(request.messages) + JSON.stringify(request.tools)).length;
    expect(r.decisions[i].responseMetadata?.inputBytes).toBe(inputBytes);
    expect(inputBytes).toBeLessThanOrEqual(Number(r.controller.inputBudget));
    if (!i) {
      expect(request.messages.map(m => m.role)).toEqual(['system', 'user']);
      continue;
    }
    expect(request.messages.at(-2)).toEqual(r.decisions[i - 1].tool!.result);
    expect(request.messages.at(-1)).toEqual(hostNotice(i >= 11 ? `${explainBoredom} ${actionCue}` : actionCue));
    expect(request.messages.filter(m => m.content?.startsWith('[Host protocol notice'))).toHaveLength(1);
  }
  expect(r.decisions[11].responseMetadata?.messages).toEqual(messages);
  expect(replayEpisode(JSON.parse(JSON.stringify(r))).status).toBe('verified');

  const changedExplanation = structuredClone(r);
  (changedExplanation.decisions[11].responseMetadata!.messages as typeof messages).at(-1)!.content =
    hostNotice(`Try somewhere else. ${actionCue}`).content;
  expect(() => replayEpisode(changedExplanation)).toThrow(/recorded model input/);

  const removeFlag = (message: {content: string}) => {
    const report = JSON.parse(message.content);
    delete report.learning.boring;
    message.content = JSON.stringify(report);
  };
  const withoutFlag = structuredClone(r);
  removeFlag(withoutFlag.decisions[10].tool!.result);
  expect(() => replayEpisode(withoutFlag)).toThrow(/recorded tool call or host result/);
  const changedFlag = structuredClone(r);
  const result = changedFlag.decisions[10].tool!.result;
  const report = JSON.parse(result.content);
  report.learning.boring = false;
  result.content = JSON.stringify(report);
  expect(() => replayEpisode(changedFlag)).toThrow(/recorded tool call or host result/);
  const changedRequest = structuredClone(r);
  removeFlag((changedRequest.decisions[11].responseMetadata!.messages as typeof messages).at(-2)!);
  expect(() => replayEpisode(changedRequest)).toThrow(/recorded model input/);
});

it('replays the PR #49 conversation with bare flags and the original notices', async () => {
  const {r, requests} = await simulate([...tinyChoices.slice(0, 12), 'invalid', stationary], 'bare-flag', 1024, 6);
  expect(r.controller.boredomPolicy).toBe('three-low-gains-v1');
  expect(r.controller.boredomCuePolicy).toBeUndefined();
  const flagged = requests[11].messages.at(-2)!;
  expect(JSON.parse(flagged.content).learning.boring).toBe(true);
  expect(requests[11].messages.at(-1)).toEqual(hostNotice(actionCue));
  expect(requests[13].messages.at(-1)).toEqual(
    hostNotice('Action rejected (decision 13). The hand did not move. Call exactly one motor function.'));
  expect(replayEpisode(JSON.parse(JSON.stringify(r))).status).toBe('verified');
});

it.each([
  {choice: {action: 'move', at: {x: .5, y: 1}} as Choice, cue: actionCue},
  {choice: {action: 'stop'} as Choice, cue: stopCue},
])('uses the latest result after a flagged retry and $choice.action', async ({choice, cue}) => {
  const {r, requests} = await simulate([...tinyChoices.slice(0, 11), 'invalid', choice, {action: 'stop'}], 'explained-flag', 1024, 6);
  const flagged = r.decisions[10].tool!;
  const retry = requests[12].messages;
  expect(r.decisions[11]).toMatchObject({error: actionCue, motorCount: 0});
  expect(retry).toEqual([...requests[11].messages.slice(0, -1),
    hostNotice(`Action rejected (decision 12). The hand did not move. ${explainBoredom} Call exactly one motor function.`)]);
  expect(retry.at(-2)).toEqual(flagged.result);

  const latest = r.decisions[12].tool!;
  expect(JSON.parse(latest.result.content).learning?.boring).toBeUndefined();
  const next = requests[13].messages;
  expect(next).toContainEqual(flagged.result);
  expect(next.slice(-3)).toEqual([
    {role: 'assistant', content: null, tool_calls: [latest.call]}, latest.result, hostNotice(cue),
  ]);
  expect(next.some(m => m.content?.includes(explainBoredom))).toBe(false);
  expect(replayEpisode(JSON.parse(JSON.stringify(r))).status).toBe('verified');
});
