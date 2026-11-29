import {afterEach, expect, it, vi} from 'vitest';
import {createCuriosity, curiosityConfig} from '../src/clydie/curiosity';
import {lmstudioController, replayEpisode, runEpisode} from '../src/clydie/episode';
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

afterEach(() => vi.unstubAllGlobals());
async function simulate(choices: (Choice | 'invalid')[], explorationMode?: ExplorationMode, maxCommands = 100) {
  let i = 0;
  const requests: {messages: {role: string; content: string}[]}[] = [];
  vi.stubGlobal('fetch', async (_url: URL, init: RequestInit) => {
    requests.push(JSON.parse(init.body as string));
    const choice = choices[i++];
    if (!choice) throw new Error('Unexpected inference');
    const calls = choice === 'invalid' ? [] : [{id: 'call' + i, type: 'function', function: {name: choice.action,
      arguments: JSON.stringify('at' in choice ? choice.at : {})}}];
    return Response.json({choices: [{message: {role: 'assistant', tool_calls: calls}}]});
  });
  const model = lmstudioController('mock', {interaction: 'native-tools', explorationMode, context: 8192});
  const r = await runEpisode(model, {recentLimit: 1, maxCommands});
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
    if (i) {
      expect(gain.priorObservations).toBe(gains[i - 1].priorObservations + 1);
      expect(gain.expectedInformationGainBits).toBeLessThan(gains[i - 1].expectedInformationGainBits);
    }
  }
  expect(replayEpisode(r).status).toBe('verified');
});
