import {afterEach, expect, it, vi} from 'vitest';
import {createExperiment, recordMove, recordUnfold} from '../src/lab';
import {clydieController, lmstudioController, replayEpisode, runEpisode} from '../src/clydie/episode';
import {actions, invitation, observe, type Action, type Interaction} from '../src/clydie/protocol';

afterEach(() => vi.unstubAllGlobals());
function call(name: string, args: string, id = 'a') {
  return {type: 'function', id, function: {name, arguments: args}};
}
function response(...calls: object[]) {
  return {role: 'assistant', content: 'diagnostic prose', tool_calls: calls};
}
function mock(messages: object[]) {
  const requests: Record<string, any>[] = [];
  vi.stubGlobal('fetch', async (_url: URL, init: RequestInit) => {
    requests.push(JSON.parse(init.body as string));
    if (!messages.length) throw new Error('Unexpected extra inference');
    return Response.json({model: 'mock', choices: [{message: messages.shift()}]});
  });
  return requests;
}
const controller = (interaction: Interaction) => lmstudioController('mock', {interaction});
const native = (a: Action, i: number) => response(call(a.action, JSON.stringify('at' in a ? a.at : {}), String(i)));
const json = (a: object) => ({role: 'assistant', content: JSON.stringify(a)});

it.each([
  {from: .3, to: .7, crossingSample: .5},
  {from: .3125, to: .6875, crossingSample: .5625},
])('localizes the crossing at hand sample $crossingSample across the same three motor paths', async ({from, to, crossingSample}) => {
  const initial = recordUnfold(recordMove(createExperiment(), {line: [[.5, 0], [.5, 1]], side: -1}));
  const choices: Action[] = [{action: 'beginTrace', at: {x: from, y: 0}}, {action: 'move', at: {x: to, y: 0}},
    {action: 'release'}, {action: 'beginDrag', at: {x: .5, y: .5}}, {action: 'stop'}];
  const runs = [];
  for (const mode of ['structured', 'motor-json', 'native-tools'] as const) {
    const requests = mock(mode === 'native-tools' ? choices.map(native) : choices.map(json));
    const r = await runEpisode(controller(mode), {step: .125}, initial);
    expect(r.ending, r.decisions.at(-1)?.error).toBe('agent-stop');
    expect(requests).toHaveLength(choices.length);
    expect(r.controller.instructions).toEqual(requests[0].messages[0].content);
    expect(requests[0].messages[0].content.startsWith(invitation + '\n\n')).toBe(true);
    expect(replayEpisode(JSON.parse(JSON.stringify(r))).status).toBe('verified');
    runs.push(r);
    if (mode === 'structured') continue;
    for (const req of requests) expect(JSON.stringify(req.messages)).not.toMatch(/inquiryNotebook|diagnostic prose/);
    if (mode === 'motor-json') {
      expect(JSON.stringify(requests[0].response_format)).not.toContain('"note"');
      continue;
    }
    expect(requests[0]).toMatchObject({tool_choice: 'required', parallel_tool_calls: false});
    expect(requests[0]).not.toHaveProperty('response_format');
    expect(requests[0].tools.map((t: any) => t.function.name)).toEqual(actions);
    const move = r.decisions[1];
    const result = requests[2].messages.at(-1);
    expect(result).toEqual(move.tool?.result);
    expect(requests[2].messages.at(-2)).toEqual({role: 'assistant', content: null, tool_calls: [move.tool?.call]});
    expect(result.tool_call_id).toBe('1');
    const report = JSON.parse(result.content);
    let previous: Record<string, unknown> = {};
    const readings = report.readings.flatMap((r: any) => {
      previous = r.sense ?? {...previous, ...r.changes};
      if (previous.landmark === null) delete previous.landmark;
      return Array(r.count).fill(previous);
    });
    expect(readings).toEqual(r.trajectory.entries.slice(1, 1 + move.motorCount).map(({command, feedback}) => {
      const {motor, ...reading} = observe(feedback, command);
      return reading;
    }));
    const moveEntries = r.trajectory.entries.slice(move.motorStart, move.motorStart + move.motorCount);
    expect(report.positions).toEqual(moveEntries.map(({feedback: {motor}}) => [motor.x, motor.y]));
    const crossing = readings.findIndex((s: any) => s.events.some((e: any) => e.contact === 'intersection'));
    expect(crossing).toBeGreaterThan(0);
    expect(crossing).toBeLessThan(move.motorCount - 1);
    expect(report.positions[crossing]).toEqual([crossingSample, 0]);
    expect(readings[crossing].events).toContainEqual({kind: 'contact', contact: 'intersection'});
    expect(JSON.stringify(requests)).not.toMatch(/facetId|no-grab|validation.code|diagnostic prose/);
    expect(r.decisions[0].raw).toContain('diagnostic prose');
    expect(JSON.parse(r.decisions.at(-1)!.tool!.result.content)).toMatchObject({motorCount: 0, positions: []});
  }
  for (const r of runs.slice(1)) {
    expect(r.trajectory).toEqual(runs[0].trajectory);
    expect(r.experiment).toEqual(runs[0].experiment);
  }
});

it('cues the next action after native Bayesian feedback and replays the exact request', async () => {
  const trace = native({action: 'beginTrace', at: {x: 0, y: 1}}, 0);
  const prose = {role: 'assistant', content: 'The hand reached the corner.'};
  const move = native({action: 'move', at: {x: .5, y: 1}}, 2);
  const requests = mock([trace, prose, move, native({action: 'stop'}, 3)]);
  const episode = await runEpisode(lmstudioController('mock', {context: 8192, interaction: 'native-tools',
    explorationMode: 'bayesian', cueAfterToolResult: true}));
  const [first, rejected, next] = episode.decisions;
  const cue = {role: 'user', content: '[Host protocol notice — not a human request]\nRequest exactly one motor function.'};
  expect(episode.controller).toMatchObject({type: 'lmstudio', context: 8192, interaction: 'native-tools',
    explorationMode: 'bayesian', tool_choice: 'required', actionCue: 'after-tool-result'});
  expect(episode.ending, episode.decisions.at(-1)?.error).toBe('agent-stop');
  expect(requests[0].messages.map((message: {role: string}) => message.role)).toEqual(['system', 'user']);
  expect(requests[1].messages).toEqual([...requests[0].messages,
    {role: 'assistant', content: null, tool_calls: [first.tool?.call]}, first.tool?.result, cue]);
  expect(JSON.parse(first.tool!.result.content).learning).toMatchObject({outcome: 'contact'});
  expect(rejected).toMatchObject({motorCount: 0, error: 'Request exactly one motor function.'});
  expect(rejected.tool).toBeUndefined();
  expect(requests[2].messages).toEqual([...requests[1].messages.slice(0, -1), prose, cue]);
  expect(requests[3].messages.slice(-3)).toEqual([
    {role: 'assistant', content: null, tool_calls: [next.tool?.call]}, next.tool?.result, cue,
  ]);

  expect(replayEpisode(JSON.parse(JSON.stringify(episode))).status).toBe('verified');
  const withoutCue = structuredClone(episode);
  delete withoutCue.controller.actionCue;
  expect(() => replayEpisode(withoutCue)).toThrow(/recorded model input/);
  const changedCue = structuredClone(episode);
  (changedCue.decisions[1].responseMetadata!.messages as typeof cue[]).at(-1)!.content = 'Report back.';
  expect(() => replayEpisode(changedCue)).toThrow(/recorded model input/);
  const badPolicy = structuredClone(episode);
  badPolicy.controller.actionCue = 'unknown';
  expect(() => replayEpisode(badPolicy)).toThrow(/action cue policy/);
});

it('keeps the last genuine feedback through repeated rejected replies', async () => {
  const trace = native({action: 'beginTrace', at: {x: 0, y: 1}}, 0);
  const rejectedReplies = Array.from({length: 8}, (_, i) => ({
    role: 'assistant', content: `I moved the hand to x = ${.8 + i / 100}. <function=move></function></tool_call>`,
  }));
  const move = native({action: 'move', at: {x: .5, y: 1}}, 9);
  const requests = mock([trace, ...rejectedReplies, move, native({action: 'stop'}, 10), native({action: 'stop'}, 11)]);
  const episode = await runEpisode(clydieController('mock'), {recentLimit: 2});
  const [first] = episode.decisions;
  const beforeFirstRejection = requests[1].messages;
  expect(episode.controller.retryPolicy).toBe('host-correction-only');
  expect(episode.memoryPolicy).toHaveProperty('rejectedProse', 'log-only');
  expect(beforeFirstRejection.at(-2)).toEqual(first.tool?.result);
  for (const [i, reply] of rejectedReplies.entries()) {
    const rejected = episode.decisions[i + 1];
    expect(rejected).toMatchObject({raw: JSON.stringify(reply), motorCount: 0, view: {motor: {x: 0, y: 1}}});
    const correction = {role: 'user',
      content: `[Host protocol notice — not a human request]\nAction rejected (decision ${i + 2}). The hand did not move. Call exactly one motor function.`};
    expect(requests[i + 2].messages).toEqual([...beforeFirstRejection.slice(0, -1), correction]);
  }
  expect(requests[10].messages.at(-1)?.content).toContain('Request exactly one motor function.');
  expect(episode.ending).toBe('agent-stop');
  expect(replayEpisode(episode).status).toBe('verified');
  const changedRetry = structuredClone(episode);
  (changedRetry.decisions[2].responseMetadata!.messages as {content: string}[]).at(-1)!.content = 'The hand moved.';
  expect(() => replayEpisode(changedRetry)).toThrow(/recorded model input/);
});

const stop: Action = {action: 'stop'};
const move: Action = {action: 'move', at: {x: .25, y: 0}};
const malformed = {role: 'assistant', content: 'Let me pause and see what happens.'};
const confirmCue = 'Call `stop` again to end this episode, or choose another motor function to continue exploring.';
const hostNotice = (instruction: string) => ({role: 'user', content: `[Host protocol notice — not a human request]\n${instruction}`});

it('rejects stationary repeats after tracing an edge and preserves the next probe', async () => {
  const trace: Action = {action: 'beginTrace', at: {x: 1, y: 1}};
  const down: Action = {action: 'move', at: {x: 1, y: 0}};
  const up: Action = {action: 'move', at: {x: 1, y: .5}};
  const replies = [trace, down, down, down, up].map(native);
  const requests = mock([...replies]);
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: replies.length});
  expect(episode.controller.noOpPolicy).toBe('tactile-preflight-v1');
  expect(episode.ending).toBe('decision-limit');
  expect(episode.decisions.map(d => d.motorCount)).toEqual([1, 8, 0, 0, 4]);
  const [, edge, first, second, next] = episode.decisions;
  for (const [i, rejected] of [first, second].entries()) {
    expect(rejected).toMatchObject({noOpReason: 'stationary-move', raw: JSON.stringify(replies[i + 2]), motorStart: 9,
      view: {motor: down.at, handMode: 'tracing'}});
    expect(rejected.choice).toBeUndefined();
    expect(rejected.tool).toBeUndefined();
    expect(rejected.prediction).toBeUndefined();
    expect(requests[i + 3].messages.slice(-3)).toEqual([
      {role: 'assistant', content: null, tool_calls: [edge.tool!.call]},
      edge.tool!.result,
      hostNotice(`Action rejected (decision ${i + 3}). The hand did not move. Your hand is already at (1, 0). Move takes an absolute destination. Choose another destination or a different motor action. Call exactly one motor function.`),
    ]);
    const {messages, tools} = requests[i + 3];
    const bytes = new TextEncoder().encode(JSON.stringify(messages) + JSON.stringify(tools)).length;
    expect(episode.decisions[i + 3].responseMetadata?.inputBytes).toBe(bytes);
    expect(bytes).toBeLessThanOrEqual(Number(episode.controller.inputBudget));
  }
  expect(next.view).toMatchObject({motor: down.at, nextMotorIndex: 9});
  expect(next.view.recent).toEqual(first.view.recent.slice(-next.view.recent.length));
  expect(JSON.parse(next.tool!.result.content).positions).toEqual([[1, .125], [1, .25], [1, .375], [1, .5]]);

  mock([trace, down, up].map(native));
  const direct = await runEpisode(clydieController('mock'), {maxDecisions: 3});
  expect(episode.trajectory).toEqual(direct.trajectory);
  expect(next.prediction).toEqual(direct.decisions[2].prediction);
  expect(JSON.parse(next.tool!.result.content).learning).toEqual(JSON.parse(direct.decisions[2].tool!.result.content).learning);
  expect(replayEpisode(JSON.parse(JSON.stringify(episode))).status).toBe('verified');

  const wrongReason = structuredClone(episode);
  wrongReason.decisions[2].noOpReason = 'stationary-trace';
  expect(() => replayEpisode(wrongReason)).toThrow(/recorded rejection/);
  const wrongNotice = structuredClone(episode);
  const messages = wrongNotice.decisions[3].responseMetadata!.messages as {content: string}[];
  messages.at(-1)!.content = 'The hand moved.';
  expect(() => replayEpisode(wrongNotice)).toThrow(/recorded model input/);
});

it('charges a no-op loop to the decision budget alone', async () => {
  const requests = mock([move, move, move, move].map(native));
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: 4, maxCommands: 3, step: 1});
  expect(episode.ending).toBe('decision-limit');
  expect(requests).toHaveLength(4);
  expect(episode.trajectory.entries).toHaveLength(1);
  expect(episode.decisions.slice(1).map(d => d.noOpReason)).toEqual(Array(3).fill('stationary-move'));
  expect(episode.decisions.slice(1).every(d => !d.prediction && !d.tool)).toBe(true);
  expect(replayEpisode(episode).status).toBe('verified');
});

it('distinguishes idle or trace repeats from tiny motion, grip attempts, and trace release', async () => {
  const origin = {x: 0, y: 0};
  const trace: Action = {action: 'beginTrace', at: origin};
  const tiny: Action = {action: 'move', at: {x: Number.EPSILON, y: 0}};
  const release: Action = {action: 'release'};
  const center = {x: .5, y: .5};
  const choices: Action[] = [{action: 'move', at: origin}, release, trace, trace, tiny, release,
    {action: 'beginTrace', at: center}, {action: 'beginDrag', at: center}, release];
  mock(choices.map(native));
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: choices.length});
  const [idleMove, idleRelease, start, traceRepeat, shortMove, lift, , grip, failedRelease] = episode.decisions;
  expect(episode.decisions.map(d => d.motorCount)).toEqual([0, 0, 1, 0, 1, 1, 1, 1, 0]);
  expect([idleMove, idleRelease, traceRepeat, failedRelease].map(d => d.noOpReason))
    .toEqual(['stationary-move', 'idle-release', 'stationary-trace', 'idle-release']);
  const traced = JSON.parse(start.tool!.result.content);
  const moved = JSON.parse(shortMove.tool!.result.content);
  expect(traced.handMode).toBe('tracing');
  expect(moved.positions).toEqual([[Number.EPSILON, 0]]);
  expect(moved.readings[0].sense.contact).toBe(traced.readings[0].sense.contact);
  expect(JSON.parse(lift.tool!.result.content).handMode).toBe('idle');
  expect(grip.view).toMatchObject({motor: center, handMode: 'tracing'});
  expect(JSON.parse(grip.tool!.result.content)).toMatchObject({handMode: 'idle', learning: {outcome: 'grip-failed'}});
  expect(episode.trajectory.entries.at(-1)?.feedback.validation?.code).toBe('no-grab');
  expect(replayEpisode(episode).status).toBe('verified');
});

it('rejects inert samples of a fresh grip and a settled drag without disturbing the fold', async () => {
  const at = {x: 1, y: 0};
  const grip: Action = {action: 'beginDrag', at};
  const aim: Action = {action: 'move', at: {x: .02, y: .006}};
  const release: Action = {action: 'release'};
  const choices: Action[] = [{action: 'beginTrace', at}, grip, {action: 'move', at}, aim, aim, release];
  mock(choices.map(native));
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: choices.length, step: 1});
  const [, pickedUp, fresh, dragged, settled, dropped] = episode.decisions;
  expect(episode.decisions.map(d => d.motorCount)).toEqual([1, 1, 0, 1, 0, 1]);
  expect(JSON.parse(pickedUp.tool!.result.content).learning.outcome).toBe('grip-acquired');
  expect([fresh.noOpReason, settled.noOpReason]).toEqual(['stationary-move', 'stationary-move']);
  expect(JSON.parse(dragged.tool!.result.content).readings[0].sense.events).toContainEqual({kind: 'snap-acquired', constraint: 'point'});
  expect(JSON.parse(dropped.tool!.result.content).handMode).toBe('idle');
  expect(episode.trajectory.entries.at(-1)?.feedback.validation?.status).toBe('accepted');

  mock([choices[0], grip, aim, release].map(native));
  const direct = await runEpisode(clydieController('mock'), {maxDecisions: 4, step: 1});
  expect(episode.trajectory).toEqual(direct.trajectory);
  expect(episode.experiment).toEqual(direct.experiment);
  expect(replayEpisode(JSON.parse(JSON.stringify(episode))).status).toBe('verified');
});

it('executes a same-position drag that resolves a competing fold draft', async () => {
  const grip: Action = {action: 'beginDrag', at: {x: .625, y: .375}};
  const aim: Action = {action: 'move', at: {x: -.3, y: .82}};
  const waypoints: Action[] = [[-.15, .91], [.16, 1.12], [.02, 1.34]]
    .map(([x, y]) => ({action: 'move', at: {x, y}}));
  const choices: Action[] = [grip, ...waypoints, aim, aim, aim, {action: 'release'}];
  mock(choices.map(native));
  // At this scale the point and axis snap regions overlap.
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: choices.length, step: 1, pixelsPerUnit: 32});
  const [competing, resolved, settled, release] = episode.decisions.slice(4);
  expect(episode.trajectory.entries[competing.motorStart].feedback.validation?.code).toBe('competing-interpretations');
  expect(resolved.view.motor).toEqual(aim.at);
  expect(resolved).toMatchObject({choice: aim, motorCount: 1});
  expect(episode.trajectory.entries[resolved.motorStart].feedback).toMatchObject({motor: aim.at, snapped: true, events: []});
  expect(episode.trajectory.entries[resolved.motorStart].feedback.validation).toBeUndefined();
  expect(settled).toMatchObject({noOpReason: 'stationary-move', motorCount: 0});
  expect(episode.trajectory.entries[release.motorStart].feedback.validation?.status).toBe('accepted');
  expect(replayEpisode(JSON.parse(JSON.stringify(episode))).status).toBe('verified');
});

it('keeps stop confirmation pending through a no-op rejection', async () => {
  const release: Action = {action: 'release'};
  const requests = mock([stop, release, stop].map(native));
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: 3});
  expect(episode.ending).toBe('agent-stop');
  expect(episode.decisions.map(d => d.motorCount)).toEqual([0, 0, 0]);
  const [pending, rejected, confirmed] = episode.decisions;
  expect(rejected.noOpReason).toBe('idle-release');
  expect(requests[2].messages.slice(-2)).toEqual([pending.tool!.result, hostNotice(
    'Action rejected (decision 2). The hand did not move. Your hand is idle and has nothing to release. Choose a different motor action. ' +
    `Call exactly one motor function. ${confirmCue}`)]);
  expect(JSON.parse(confirmed.tool!.result.content).stopStatus).toBe('confirmed');
  expect(replayEpisode(episode).status).toBe('verified');
});

it.each([
  {name: 'stop → stop', replies: [stop, stop], statuses: ['pending', 'confirmed'], motors: [0, 0], ending: 'agent-stop'},
  {name: 'stop → move → stop → stop', replies: [stop, move, stop, stop], statuses: ['pending', undefined, 'pending', 'confirmed'],
    motors: [0, 2, 0, 0], ending: 'agent-stop'},
  {name: 'stop → malformed reply → move', replies: [stop, malformed, move], statuses: ['pending', undefined, undefined],
    motors: [0, 0, 2], ending: 'decision-limit'},
  {name: 'stop → malformed reply → stop', replies: [stop, malformed, stop], statuses: ['pending', undefined, 'confirmed'],
    motors: [0, 0, 0], ending: 'agent-stop'},
  {name: 'stop at the decision limit', replies: [stop], statuses: ['pending'], motors: [0], ending: 'decision-limit'},
])('records and replays $name with the live controller', async ({replies, statuses, motors, ending}) => {
  const requests = mock(replies.map((reply, i) => 'action' in reply ? native(reply, i) : reply));
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: replies.length, recentLimit: 1});
  expect(episode.controller.stopPolicy).toBe('confirm-next-valid-stop');
  expect(episode.ending).toBe(ending);
  expect(episode.decisions).toHaveLength(replies.length);
  expect(requests).toHaveLength(replies.length);
  expect(episode.decisions.map(d => d.motorCount)).toEqual(motors);
  for (const [i, decision] of episode.decisions.entries()) {
    const {messages, tools} = requests[i];
    const bytes = new TextEncoder().encode(JSON.stringify(messages) + JSON.stringify(tools)).length;
    expect(decision.responseMetadata).toMatchObject({messages, inputBytes: bytes});
    expect(bytes).toBeLessThanOrEqual(Number(episode.controller.inputBudget));

    const reply = replies[i];
    const nextRequest = requests[i + 1];
    if (reply === malformed) {
      expect(decision).toMatchObject({raw: JSON.stringify(malformed), error: 'Request exactly one motor function.'});
      expect(decision.choice).toBeUndefined();
      expect(decision.tool).toBeUndefined();
      expect(decision.prediction).toBeUndefined();
      expect(nextRequest.messages).toEqual([...messages.slice(0, -1),
        hostNotice(`Action rejected (decision ${i + 1}). The hand did not move. Call exactly one motor function. ${confirmCue}`)]);
      continue;
    }

    expect(decision.choice).toEqual(reply);
    const feedback = JSON.parse(decision.tool!.result.content);
    expect(feedback.stopStatus).toBe(statuses[i]);
    if (statuses[i]) {
      expect(decision.prediction).toBeUndefined();
      expect(feedback).toEqual({stopStatus: statuses[i], motorStart: decision.motorStart, motorCount: 0,
        motor: decision.view.motor, handMode: decision.view.handMode, readings: [], positions: []});
    } else {
      expect(decision.prediction).toBeDefined();
      expect(feedback.learning).toBeDefined();
    }
    if (nextRequest) {
      expect(nextRequest.messages.slice(-3)).toEqual([
        {role: 'assistant', content: null, tool_calls: [decision.tool!.call]},
        decision.tool!.result,
        hostNotice(statuses[i] === 'pending' ? confirmCue : 'Request exactly one motor function.'),
      ]);
    }
  }
  expect(replayEpisode(JSON.parse(JSON.stringify(episode))).status).toBe('verified');
});

it('keeps the grip and paper through a pending stop and continues along the same tactile path', async () => {
  const initial = recordMove(createExperiment(), {line: [[0, .02], [1, .82]], side: -1});
  const grip: Action = {action: 'beginDrag', at: {x: 1, y: .82}};
  const heldMove: Action = {action: 'move', at: {x: 1, y: 1.16}};
  const release: Action = {action: 'release'};
  const requests = mock([grip, stop, heldMove, release].map(native));
  const episode = await runEpisode(clydieController('mock'), {maxDecisions: 4}, initial);
  const [drag, pending, resume] = episode.decisions;
  expect(JSON.parse(drag.tool!.result.content).readings[0].sense.events).toContainEqual({kind: 'grip-acquired'});
  expect(resume.view).toEqual(pending.view);
  expect(JSON.parse(requests[2].messages.at(-2).content)).toMatchObject({stopStatus: 'pending', handMode: 'dragging', motor: grip.at});
  expect(episode.trajectory.entries.some(({feedback}) => feedback.events.some(event =>
    event.kind === 'resistance' && event.validation.code === 'torn-hinge'))).toBe(true);
  mock([grip, heldMove, release].map(native));
  const uninterrupted = await runEpisode(clydieController('mock'), {maxDecisions: 3}, initial);
  expect(episode.trajectory).toEqual(uninterrupted.trajectory);
  expect(episode.experiment).toEqual(uninterrupted.experiment);
  expect(episode.decisions[2].prediction).toEqual(uninterrupted.decisions[1].prediction);
  expect(replayEpisode(JSON.parse(JSON.stringify(episode))).status).toBe('verified');
});

it('rejects altered confirmation cues and missing confirmations in replay', async () => {
  mock([stop, stop].map(native));
  const episode = await runEpisode(clydieController('mock'));
  const changedCue = structuredClone(episode);
  (changedCue.decisions[1].responseMetadata!.messages as {content: string}[]).at(-1)!.content = 'Continue.';
  expect(() => replayEpisode(changedCue)).toThrow(/recorded model input/);
  const missingConfirmation = structuredClone(episode);
  missingConfirmation.decisions.pop();
  expect(() => replayEpisode(missingConfirmation)).toThrow(/recorded stop decision/);
  missingConfirmation.ending = 'decision-limit';
  expect(() => replayEpisode(missingConfirmation)).toThrow(/recorded host limit/);
});

it('includes the entire confirmation cue in the input budget', async () => {
  mock([stop, stop].map(native));
  const episode = await runEpisode(clydieController('mock'));
  const {inputBytes} = episode.decisions[1].responseMetadata!;
  const requests = mock([native(stop, 0)]);
  const limited = await runEpisode(clydieController('mock', {context: Number(inputBytes) + 128 + 128 - 1}));
  expect(requests).toHaveLength(1);
  expect(limited.ending).toBe('provider-error');
  expect(limited.decisions[1].error).toMatch(/exceeding the .* input budget/);
  expect(JSON.parse(limited.decisions[0].tool!.result.content).stopStatus).toBe('pending');
  expect(replayEpisode(limited).status).toBe('verified');
});

it('preserves a pending stop and records the confirmation request when the host aborts in flight', async () => {
  const abort = new AbortController();
  const requests: unknown[] = [];
  vi.stubGlobal('fetch', async (_url: URL, init: RequestInit) => {
    requests.push(JSON.parse(String(init.body)).messages);
    if (requests.length === 1) return Response.json({choices: [{message: native(stop, 0)}]});
    abort.abort();
    throw init.signal!.reason;
  });
  const episode = await runEpisode(clydieController('mock'), {}, undefined, abort.signal);
  expect(episode.ending).toBe('host-stop');
  expect(episode.decisions).toHaveLength(2);
  expect(episode.decisions[1].choice).toBeUndefined();
  expect(episode.decisions[1].responseMetadata?.messages).toEqual(requests[1]);
  expect(replayEpisode(JSON.parse(JSON.stringify(episode))).status).toBe('verified');
});

it('budgets the live cue and retains the complete latest tool pair during compaction', async () => {
  const count = 20;
  const requests = mock(Array.from({length: count}, (_, i) => native({action: 'beginTrace', at: {x: i % 2 ? .6 : .5, y: .5}}, i)));
  const episode = await runEpisode(clydieController('mock'), {recentLimit: 16, maxDecisions: count});
  expect(episode.ending, episode.decisions.at(-1)?.error).toBe('decision-limit');
  expect(requests).toHaveLength(count);
  for (const [i, req] of requests.entries()) {
    const bytes = new TextEncoder().encode(JSON.stringify(req.messages) + JSON.stringify(req.tools)).length;
    expect(episode.decisions[i].responseMetadata?.inputBytes).toBe(bytes);
    expect(bytes + 128 + req.max_tokens).toBeLessThanOrEqual(8192);
    if (!i) continue;
    const tail = req.messages.slice(-3);
    expect(tail[0].tool_calls[0].id).toBe(String(i - 1));
    expect(tail[1]).toEqual(episode.decisions[i - 1].tool?.result);
    expect(tail[2]).toMatchObject({role: 'user', content: expect.stringContaining('Request exactly one motor function.')});
  }
  expect(requests.at(-1)?.messages.length).toBeLessThan(2 + 16 * 2 + 1);
  expect(replayEpisode(episode).status).toBe('verified');
});

it('gives both motor-only conditions the same sensing contract and motor semantics', () => {
  const shared = (mode: Interaction) => {
    const prompt = String(controller(mode).metadata.instructions);
    return prompt.slice(0, prompt.lastIndexOf('\n\n'));
  };
  const contract = shared('motor-json');
  expect(shared('native-tools')).toBe(contract);
  expect(contract).toContain('The action you choose now has not happened');
  expect(contract).toContain('No reported change describes only the sensors');
  expect(contract).toContain('After failure move moves only the hand');
  expect(contract).toContain('[-1,2]');
});

it('rejects missing, multiple, malformed and unsupported calls, then recovers on a real tool call', async () => {
  const flip = call('flip', '{}');
  const bad = [json({action: 'flip'}), response(), response(flip, flip), response(call('invent', '{}')),
    response(call('beginTrace', '{"x":0}')), response(call('move', '{"x":2.1,"y":0}')), response(call('move', '{"x":1e999,"y":0}')),
    response(call('mark', '{"note":"text"}')), response(call('move', '{}x')), response(call('release', 'null')),
    response({...flip, id: ''}), response({...flip, type: 'custom'}), {...response(flip), role: 'tool'}];
  const requests = mock([...bad, response(call('stop', '{}'))]);
  const r = await runEpisode(controller('native-tools'));
  expect(r.ending).toBe('agent-stop');
  expect(r.trajectory.entries).toEqual([]);
  expect(r.decisions.slice(0, -1).every(d => d.error && !d.choice && !d.tool && d.motorCount === 0)).toBe(true);
  expect(requests).toHaveLength(bad.length + 1);
  for (const req of requests.slice(1)) {
    expect(req.messages.slice(0, 2).map((m: any) => m.role)).toEqual(['system', 'user']);
    for (let j = 2; j < req.messages.length; j += 2) {
      expect(req.messages[j]).toEqual({role: 'assistant', content: expect.any(String)});
      expect(req.messages[j + 1]).toMatchObject({role: 'user', content: expect.stringContaining('Host protocol notice')});
    }
  }
  expect(replayEpisode(r).status).toBe('verified');
});

it('rejects authored notes in motor-json at the host boundary', async () => {
  mock([json({action: 'flip', note: {kind: 'reflection', text: 'fiction'}}), json({action: 'stop'})]);
  const r = await runEpisode(controller('motor-json'));
  expect(r.decisions[0]).toMatchObject({motorCount: 0, error: 'Return only a motor action.'});
  expect(r.inquiryNotebook).toEqual([]);
  expect(replayEpisode(r).status).toBe('verified');
});

it.each([40, 100])('bounds complete native exchanges across %i commands', async count => {
  const requests = mock(Array.from({length: count}, (_, i) => native({action: 'beginTrace', at: {x: .5, y: .5}}, i)));
  const r = await runEpisode(controller('native-tools'), {maxCommands: count});
  expect(r.ending).toBe('motor-limit');
  expect(requests).toHaveLength(count);
  for (const [i, req] of requests.entries()) {
    const bytes = new TextEncoder().encode(JSON.stringify(req.messages) + JSON.stringify(req.tools)).length;
    expect(bytes + 128 + req.max_tokens).toBeLessThanOrEqual(4096);
    expect(r.decisions[i].responseMetadata?.inputBytes).toBe(bytes);
    const turns = req.messages.slice(2);
    expect(turns.length % 2).toBe(0);
    if (i) expect(turns.at(-1).tool_call_id).toBe(String(i - 1));
    for (let j = 0; j < turns.length; j += 2) {
      expect(turns[j].role).toBe('assistant');
      expect(turns[j + 1]).toMatchObject({role: 'tool', tool_call_id: turns[j].tool_calls[0].id});
    }
  }
  expect(replayEpisode(r).status).toBe('verified');
});

it('verifies a budget-interrupted tool move and detects tampered calls, ranges and feedback', async () => {
  mock([native({action: 'move', at: {x: 1, y: 0}}, 0)]);
  const r = await runEpisode(controller('native-tools'), {maxCommands: 2});
  expect(r.ending).toBe('motor-limit');
  expect(JSON.parse(r.decisions[0].tool!.result.content)).toMatchObject({motorStart: 0, motorCount: 2, motor: {x: .25, y: 0}, positions: [[.125, 0], [.25, 0]]});
  expect(replayEpisode(r).status).toBe('verified');
  for (const change of [
    (d: typeof r.decisions[number]) => {d.raw = JSON.stringify(native({action: 'move', at: {x: 0, y: 1}}, 0));},
    (d: typeof r.decisions[number]) => {d.tool!.call.id = 'other';},
    (d: typeof r.decisions[number]) => {d.tool!.result.tool_call_id = 'other';},
    (d: typeof r.decisions[number]) => {d.tool!.result.content = d.tool!.result.content.replace('"motorStart":0', '"motorStart":1');},
    (d: typeof r.decisions[number]) => {
      const report = JSON.parse(d.tool!.result.content);
      report.positions[0][0] = .5;
      d.tool!.result.content = JSON.stringify(report);
    },
  ]) {
    const copy = structuredClone(r);
    change(copy.decisions[0]);
    expect(() => replayEpisode(copy)).toThrow(/disagrees/);
  }
});

it('retains every hand position when a complete tool result is too large for the next request', async () => {
  const requests = mock([native({action: 'move', at: {x: .91, y: .82}}, 0)]);
  const r = await runEpisode(controller('native-tools'), {step: .02});
  expect(r.ending).toBe('provider-error');
  expect(requests).toHaveLength(1);
  expect(r.decisions[1].error).toMatch(/exceeding the 3840-byte input budget/);
  const report = JSON.parse(r.decisions[0].tool!.result.content);
  expect(report.positions).toEqual(r.trajectory.entries.map(({feedback: {motor}}) => [motor.x, motor.y]));
  expect(replayEpisode(r).status).toBe('verified');
});

it('keeps the last host result paired through a correction and preserves dropped-response diagnostics', async () => {
  const requests = mock([native({action: 'release'}, 0), json({action: 'flip'}), response(call('stop', '{}'))]);
  const r = await runEpisode(controller('native-tools'));
  expect(requests[2].messages.map((m: any) => m.role)).toEqual(['system', 'user', 'assistant', 'tool', 'assistant', 'user']);
  expect(requests[2].messages[3]).toEqual(r.decisions[0].tool?.result);
  expect(requests[2].messages[4]).toEqual(json({action: 'flip'}));
  expect(requests[2].messages[5].content).toContain(r.decisions[1].error);
  expect(requests[2].messages[5].content).not.toContain('flip');
  expect(replayEpisode(r).status).toBe('verified');

  vi.stubGlobal('fetch', () => new Response('unsupported tools', {status: 400}));
  const failed = await runEpisode(controller('native-tools'));
  expect(failed.ending).toBe('provider-error');
  expect(failed.decisions).toHaveLength(1);
  expect(failed.decisions[0]).toMatchObject({motorCount: 0, providerResponse: {body: 'unsupported tools'}});
  expect(replayEpisode(failed).status).toBe('verified');
});

it.each([40, 100])('bounds motor-json input over %i commands', async count => {
  const requests = mock(Array.from({length: count}, () => json({action: 'beginTrace', at: {x: .5, y: .5}})));
  const r = await runEpisode(controller('motor-json'), {maxCommands: count});
  expect(r.ending).toBe('motor-limit');
  for (const req of requests) {
    expect(new TextEncoder().encode(JSON.stringify(req.messages) + JSON.stringify(req.response_format.json_schema.schema)).length +
      128 + req.max_tokens).toBeLessThanOrEqual(4096);
    expect(req.tools).toBeUndefined();
  }
});

it('uses the tactile hand as the sole author of tool feedback and verifies the next input', async () => {
  const requests = mock([{...native({action: 'beginDrag', at: {x: .5, y: .5}}, 0),
    tool_result: {contact: 'invented-contact'}}, native({action: 'stop'}, 1)]);
  const r = await runEpisode(controller('native-tools'));
  expect(r.trajectory.entries[0].feedback.validation?.code).toBe('no-grab');
  const result = requests[1].messages.at(-1);
  expect(JSON.parse(result.content)).toMatchObject({handMode: 'idle', readings: [
    {sense: {outcome: 'rejected', events: expect.arrayContaining([{kind: 'grip-failed'}])}},
  ]});
  expect(JSON.stringify(requests[1])).not.toMatch(/no-grab|invented-contact|facetId|diagnostic prose/);
  const messages = r.decisions[1].responseMetadata!.messages as {role: string; content: string}[];
  messages.at(-1)!.content = '{"contact":"invented-contact"}';
  expect(() => replayEpisode(r)).toThrow(/recorded model input/);
});
