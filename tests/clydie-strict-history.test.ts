import {afterEach, expect, it, vi} from 'vitest';
import {lmstudioController, replayEpisode, runEpisode} from '../src/clydie/episode';
import {standingObjective} from '../src/clydie/protocol';

afterEach(() => vi.unstubAllGlobals());
type Message = {role: string; content?: string | null; tool_calls?: {id: string}[]; tool_call_id?: string};

// Model the template's input grammar. After a tool result the next turn belongs to the assistant.
function compatible(messages: Message[]) {
  if (messages[0]?.role !== 'system' || messages[1]?.role !== 'user') return false;
  for (let i = 2; i < messages.length; i += 2) {
    const assistant = messages[i], reply = messages[i + 1];
    if (assistant.role !== 'assistant' || !reply) return false;
    if (assistant.tool_calls) {
      if (assistant.tool_calls.length !== 1 || reply.role !== 'tool' || reply.tool_call_id !== assistant.tool_calls[0].id) return false;
    } else if (!assistant.content || reply.role !== 'user') return false;
  }
  return true;
}

function call(id: string, name: string, args: object = {}) {
  return {role: 'assistant', tool_calls: [{type: 'function', id, function: {name, arguments: JSON.stringify(args)}}]};
}

it.each(['baseline', 'task', 'bayesian'] as const)('recovers with a strict template in %s', async explorationMode => {
  const invalid = 'What should I do next?';
  const replies = [{role: 'assistant', content: 'Hello'}, call('one', 'flip'), {role: 'assistant', content: invalid}, call('bad', 'invent'),
    call('two', 'release'), call('three', 'stop')];
  const requests: Message[][] = [];
  vi.stubGlobal('fetch', async (_url: URL, init: RequestInit) => {
    const request = JSON.parse(String(init.body));
    requests.push(request.messages);
    if (!compatible(request.messages)) return new Response('Invalid chat-template role sequence', {status: 400});
    expect(request.tool_choice).toBe('required');
    expect(request.parallel_tool_calls).toBe(false);
    return Response.json({choices: [{message: replies.shift()}]});
  });
  const r = await runEpisode(lmstudioController('mock', {interaction: 'native-tools', explorationMode, context: 8192}));
  expect(r.ending, r.decisions.at(-1)?.error).toBe('agent-stop');
  expect(r.decisions.map(d => d.motorCount)).toEqual([0, 1, 0, 0, 1, 0]);
  expect(requests[1].map(m => m.role)).toEqual(['system', 'user', 'assistant', 'user']);
  expect(requests[1][2]).toEqual({role: 'assistant', content: 'Hello'});
  expect(requests[1][3].content).toBe(`[Host protocol notice — not a human request]\n${r.decisions[0].error}`);
  const retained = requests[5];
  expect(retained.slice(0, 4)).toEqual(requests[1]);
  expect(retained.slice(4).map(m => m.role)).toEqual(['assistant', 'tool', 'assistant', 'user', 'assistant', 'user', 'assistant', 'tool']);
  expect(retained[5]).toEqual(r.decisions[1].tool?.result);
  expect(retained[6]).toEqual({role: 'assistant', content: invalid});
  expect(retained[7].content).toContain('Host protocol notice');
  expect(retained[8]).toEqual({role: 'assistant', content: '[Invalid motor response]'});
  expect(retained[9].content).toContain(r.decisions[3].error);
  expect(retained[11]).toEqual(r.decisions[4].tool?.result);
  expect(r.decisions[3].raw).toContain('invent');
  expect(retained[1].content?.includes(standingObjective)).toBe(explorationMode !== 'baseline');
  expect(replayEpisode(JSON.parse(JSON.stringify(r))).status).toBe('verified');
  r.decisions[2].raw = JSON.stringify({role: 'assistant', content: 'Changed in the archive'});
  expect(() => replayEpisode(r)).toThrow(/recorded model input/);
});

it.each([
  {context: 4096, keepSensoryMemory: true},
  {context: 3800, keepSensoryMemory: false},
])('prioritizes tactile evidence over rejected prose in a $context-token context', async ({context, keepSensoryMemory}) => {
  const prose = 'A "fold"? 🌱\n'.repeat(1000);
  const replies = [call('one', 'beginTrace', {x: .5, y: .5}), {role: 'assistant', content: prose}, call('two', 'flip'), call('three', 'stop')];
  const requests: Message[][] = [];
  const sizes: number[] = [];
  vi.stubGlobal('fetch', async (_url: URL, init: RequestInit) => {
    const {messages, tools} = JSON.parse(String(init.body));
    requests.push(messages);
    if (!compatible(messages)) return new Response('Invalid role sequence', {status: 400});
    sizes.push(new TextEncoder().encode(JSON.stringify(messages) + JSON.stringify(tools)).length);
    return Response.json({choices: [{message: replies.shift()}]});
  });
  const r = await runEpisode(lmstudioController('mock', {interaction: 'native-tools', context}));
  expect(r.ending).toBe('agent-stop');
  expect(sizes.every(size => size <= context - 128 - 128)).toBe(true);
  expect(r.decisions.map(d => d.responseMetadata?.inputBytes)).toEqual(sizes);
  expect(requests[2].map(m => m.role)).toEqual(['system', 'user', 'assistant', 'user']);
  const {recent, sensoryMemory} = r.decisions[1].view;
  expect(recent).toMatchObject([{sense: {contact: 'surface'}}]);
  expect(sensoryMemory).toHaveLength(1);
  expect(JSON.parse(requests[2][1].content!)).toMatchObject({recent, sensoryMemory: keepSensoryMemory ? sensoryMemory : []});
  const echoed = requests[2][2].content!;
  const marker = '… [truncated]';
  expect(echoed.endsWith(marker)).toBe(true);
  expect(echoed.length).toBeGreaterThan(marker.length);
  const prefix = echoed.slice(0, -marker.length);
  expect(prose.startsWith(prefix)).toBe(true);
  expect(prefix).not.toMatch(/[\uD800-\uDBFF]$/u);
  expect(requests[2][2].tool_calls).toBeUndefined();
  expect(JSON.parse(r.decisions[1].raw!).content).toBe(prose);
  expect(requests[3].at(-1)).toEqual(r.decisions[2].tool?.result);
  expect(replayEpisode(r).status).toBe('verified');
});
