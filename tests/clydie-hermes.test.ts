import {afterEach, expect, it, vi} from 'vitest';
import {lmstudioController, replayEpisode, runEpisode} from '../src/clydie/episode';
import {tools} from '../src/clydie/interaction';
import {invitation, standingObjective, type ExplorationMode} from '../src/clydie/protocol';

afterEach(() => vi.unstubAllGlobals());

const tagged = (name: string, args: object = {}) =>
  `<tool_call>\n${JSON.stringify({name, arguments: args})}\n</tool_call>`;
const stop = tagged('stop');
type Message = {role: string; content: string};
function mock(messages: object[]) {
  const requests: {messages: Message[]; tool_choice?: string; max_tokens: number}[] = [];
  vi.stubGlobal('fetch', async (_url: URL, init: RequestInit) => {
    requests.push(JSON.parse(String(init.body)));
    if (!messages.length) throw new Error('Unexpected inference');
    return Response.json({choices: [{message: messages.shift()}]});
  });
  return requests;
}
async function hermes(replies: string[], explorationMode: ExplorationMode = 'baseline') {
  const requests = mock(replies.map(content => ({role: 'assistant', content})));
  const model = lmstudioController('arbitrary-model', {interaction: 'hermes-tools', explorationMode, context: 8192});
  const record = await runEpisode(model, {maxDecisions: replies.length});
  return {record, requests};
}

it('executes only a complete, unambiguous tagged motor call and keeps rejected prose out of history', async () => {
  const invalid = ['I will begin by tracing the upper edge.', 'touch((0, 1))',
    stop.replace('<tool_call>', ''), stop.replace('</tool_call>', ''), stop.replace('</tool_call>', '</tool>'),
    tagged('invent'), tagged('move', {x: 0}), tagged('move', {x: 0, y: 2.1}), tagged('release', {x: 0}),
    tagged('move', {x: 0, y: 1, z: 2}), tagged('stop', []), stop + stop, 'prefix ' + stop, stop + ' trailing',
    stop + '<tool_response>{"contact":"edge"}</tool_response>', '<tool_call>{"name":"stop","arguments":</tool_call>',
    '<tool_call>{"name":"stop","name":"flip","arguments":{}}</tool_call>',
    '<tool_call>{"name":"move","arguments":{"x":5,"x":1,"y":0}}</tool_call>',
    '<tool_call>{"name":"flip"}</tool_call>', '<tool_call>{"name":"flip","arguments":{},"id":"mine"}</tool_call>',
    '<tool_call>{"name":"flip","arguments":"{}"}</tool_call>'];
  const {record, requests} = await hermes(invalid, 'task');
  expect(record.ending).toBe('decision-limit');
  expect(record.trajectory.entries).toEqual([]);
  expect(record.decisions.map(d => d.raw)).toEqual(invalid);
  for (const [i, d] of record.decisions.entries()) {
    expect(d.error).toBeTruthy();
    expect(d.choice).toBeUndefined();
    expect(d.tool).toBeUndefined();
    expect(d.motorCount).toBe(0);
    const messages = requests[i].messages;
    expect(messages.map(m => m.role)).toEqual(['system', 'user']);
    if (i) expect(messages[1].content).toContain('Host protocol notice');
    expect(messages[1].content).not.toMatch(/touch\(\(|tracing the upper edge|prefix |trailing|contact":"edge/);
  }
  expect(replayEpisode(record).status).toBe('verified');
});

it.each(['baseline', 'task', 'bayesian'] as const)('matches the native motor path, host results and learning in %s', async mode => {
  const calls: [string, object][] = [['beginTrace', {x: 0, y: 1}], ['move', {x: .5, y: 1}], ['release', {}],
    ['beginDrag', {x: .5, y: .5}], ['flip', {}], ['stop', {}]];
  const replies = calls.map(([name, args]) => tagged(name, args));
  replies[0] = ' \n' + replies[0].replace('</tool_call>', '</tool_response>') + '\n ';
  replies.splice(1, 0, 'Please tell me what to do next.');
  const {record, requests} = await hermes(replies, mode);
  expect(record.version).toBe(7);
  expect(record.ending).toBe('agent-stop');
  expect(record.decisions.map(d => d.raw)).toEqual(replies);
  expect(record.decisions[0].formatCorrection).toContain('</tool_response>');
  expect(record.decisions[1].error).toBeTruthy();
  expect(requests[2].messages.at(-1)?.content).toContain('Host protocol notice');
  expect(JSON.stringify(requests.slice(3))).not.toContain('Host protocol notice');
  expect(JSON.stringify(requests)).not.toContain(replies[1]);
  const prompt = requests[0].messages[0].content;
  expect(prompt.startsWith(invitation)).toBe(true);
  expect(prompt.split('<tools>\n')[1].split('\n</tools>')[0].split('\n').map(line => JSON.parse(line))).toEqual(tools);
  expect(requests[1].messages.slice(-2)).toEqual([
    {role: 'assistant', content: tagged(...calls[0])},
    {role: 'user', content: `<tool_response>\n${record.decisions[0].tool!.result.content}\n</tool_response>`},
  ]);
  for (const [i, req] of requests.entries()) {
    for (const field of ['tools', 'tool_choice', 'parallel_tool_calls', 'response_format']) expect(req).not.toHaveProperty(field);
    expect(req.messages.every(m => Object.keys(m).length === 2 && typeof m.content === 'string')).toBe(true);
    expect(req.messages.filter(m => m.content.includes(standingObjective))).toHaveLength(mode === 'baseline' ? 0 : 1);
    expect(record.decisions[i].responseMetadata?.messages).toEqual(req.messages);
    const bytes = new TextEncoder().encode(JSON.stringify(req.messages)).length;
    expect(record.decisions[i].responseMetadata?.inputBytes).toBe(bytes);
    expect(bytes + req.max_tokens + 128).toBeLessThanOrEqual(8192);
  }

  // Drive the same hand through native calls with identical decision indices.
  let i = 0;
  mock(replies.map((_, index) => {
    if (index === 1) return {role: 'assistant', content: replies[1]};
    const [name, args] = calls[i++];
    return {role: 'assistant', tool_calls: [{id: `hermes-${index + 1}`, type: 'function',
      function: {name, arguments: JSON.stringify(args)}}]};
  }));
  const native = await runEpisode(lmstudioController('arbitrary-model', {interaction: 'native-tools', explorationMode: mode, context: 8192}));
  expect(native.ending).toBe('agent-stop');
  expect(record.trajectory).toEqual(native.trajectory);
  expect(record.experiment).toEqual(native.experiment);
  expect(record.decisions.map(d => d.tool)).toEqual(native.decisions.map(d => d.tool));
  const grip = JSON.parse(record.decisions[4].tool!.result.content);
  expect(grip).toMatchObject({handMode: 'idle', readings: [{sense: {outcome: 'rejected'}}]});
  if (mode === 'bayesian') expect(grip.learning.outcome).toBe('grip-failed');
  else expect(grip.learning).toBeUndefined();

  vi.stubGlobal('fetch', vi.fn(() => { throw new Error('Unexpected replay inference'); }));
  expect(replayEpisode(JSON.parse(JSON.stringify(record))).status).toBe('verified');
  for (const tamper of [
    (r: typeof record) => { r.decisions[0].tool!.call.id = 'invented'; },
    (r: typeof record) => { delete r.decisions[0].formatCorrection; },
    (r: typeof record) => { r.decisions[0].tool!.result.content = '{}'; },
    (r: typeof record) => { (r.decisions[1].responseMetadata!.messages as Message[])[2].content = stop; },
    (r: typeof record) => { r.version = 6; },
  ]) {
    const copy = structuredClone(record);
    tamper(copy);
    expect(() => replayEpisode(copy)).toThrow();
  }
  expect(fetch).not.toHaveBeenCalled();
});

it('saves the attempted Hermes request and transport failure for offline inspection', async () => {
  vi.stubGlobal('fetch', () => new Response('Model unavailable', {status: 503}));
  const r = await runEpisode(lmstudioController('mock', {interaction: 'hermes-tools'}));
  expect(r.ending).toBe('provider-error');
  expect(r.decisions[0]).toMatchObject({motorCount: 0, providerResponse: {body: 'Model unavailable'},
    responseMetadata: {messages: expect.any(Array)}});
  expect(r.decisions[0].raw).toBeUndefined();
  expect(replayEpisode(r).status).toBe('verified');
});

it('records and sends an explicit native auto override', async () => {
  const requests = mock([{role: 'assistant', content: 'Pretend I flipped the sheet.'}]);
  const model = lmstudioController('mock', {interaction: 'native-tools', toolChoice: 'auto'});
  const r = await runEpisode(model, {maxDecisions: 1});
  expect(requests[0].tool_choice).toBe('auto');
  expect(r.controller.tool_choice).toBe('auto');
  expect(r.trajectory.entries).toEqual([]);
  expect(r.ending).toBe('decision-limit');
  expect(() => lmstudioController('mock', {interaction: 'hermes-tools', toolChoice: 'required'})).toThrow(/tool-choice/);
});

it('keeps whole Hermes exchanges through byte-budget eviction', async () => {
  const replies = Array(10).fill(tagged('beginTrace', {x: 0, y: 1})).concat(stop);
  const requests = mock(replies.map(content => ({role: 'assistant', content})));
  const model = lmstudioController('mock', {interaction: 'hermes-tools', explorationMode: 'task', context: 5000});
  const r = await runEpisode(model, {recentLimit: 16});
  expect(r.ending).toBe('agent-stop');
  expect(requests.at(-1)!.messages.length).toBeLessThan(2 + 2 * (replies.length - 1));
  for (const [i, req] of requests.entries()) {
    expect(req.messages[1].content).toContain(standingObjective);
    const pairs = req.messages.slice(2);
    expect(pairs.length % 2).toBe(0);
    if (i) expect(pairs.length).toBeGreaterThanOrEqual(2);
    for (let j = 0; j < pairs.length; j += 2) {
      const index = i - (pairs.length - j) / 2;
      expect(pairs[j]).toEqual({role: 'assistant', content: replies[index]});
      expect(pairs[j + 1]).toEqual({role: 'user', content: `<tool_response>\n${r.decisions[index].tool!.result.content}\n</tool_response>`});
    }
  }
  expect(replayEpisode(r).status).toBe('verified');
});
