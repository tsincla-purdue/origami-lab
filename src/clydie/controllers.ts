import {boredomPolicy} from './curiosity';
import {actionCuePolicy, boredomCuePolicy, confirmStopPolicy, groundedRetryPolicy, hermesInstructions, motorFormat, motorMessages, tools} from './interaction';
import {explorationMode, format, instructions, motorInstructions, object,
  type Action, type Controller, type ExplorationMode, type Interaction, type View} from './protocol';

export const noOpPolicy = 'tactile-preflight-v1';

export function integer(name: string, n: number, min: number, max: number) {
  if (!Number.isSafeInteger(n) || n < min || n > max) throw new RangeError(`${name} must be an integer in [${min}, ${max}].`);
  return n;
}

export function randomController(seed: number): Controller {
  integer('seed', seed, 0, 0x7fffffff);
  let state = seed;
  const draw = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const point = () => ({x: draw(), y: draw()});
  return {
    metadata: {type: 'random', policy: 'uniform-bouts-v1', seed},
    async decide(view) {
      let action: Action;
      const last = view.recent.at(-1);
      if (!last) state = seed;
      const p = draw();
      const active = last && ['beginTrace', 'beginDrag', 'move', 'mark'].includes(last.action.action)
        && !(last.action.action === 'beginDrag' && last.sense.outcome === 'rejected');
      if (active) {
        if (last?.sense.contact === 'intersection' && p < .25) action = {action: 'mark'};
        else if (p < .62) action = {action: 'move', at: point()};
        else action = {action: 'release'};
      } else if (p < .88) {
        action = {action: draw() < .5 ? 'beginTrace' : 'beginDrag', at: point()};
      } else action = {action: p < .94 ? 'flip' : 'unfold'};
      return {raw: JSON.stringify(action)};
    },
  };
}

export class ProviderError extends Error {
  constructor(message: string, readonly body: string, readonly truncated = false) { super(message); }
}

// Keep a bounded copy for diagnostics even when a model server sends a broken envelope.
async function readBody(response: Response, provider: string) {
  const reader = response.body?.getReader();
  if (!reader) return '';
  const limit = 65536;
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let size = 0;
  for (;;) {
    const {value, done} = await reader.read();
    if (done) return new Blob(chunks).text();
    chunks.push(new Uint8Array(value.subarray(0, limit - size)));
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel();
      throw new ProviderError(`${provider} reply exceeds 64 KiB.`, await new Blob(chunks).text(), true);
    }
  }
}

function modelURL(model: string, endpoint: string) {
  if (!model.trim()) throw new Error('Choose an installed local model with --model.');
  const url = new URL(endpoint);
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error('Expected an HTTP model endpoint without credentials, query or fragment.');
  }
  return url;
}

function sampling(seed: number, temperature: number, topP: number) {
  if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2 || !Number.isFinite(topP) || topP <= 0 || topP > 1) {
    throw new Error('Expected temperature in [0, 2] and top-p in (0, 1].');
  }
  return {temperature, top_p: topP, seed: integer('seed', seed, 0, 0x7fffffff)};
}

async function chat(provider: string, url: URL, model: string, messages: object[], signal: AbortSignal, parameters: object) {
  const response = await fetch(url, {method: 'POST', signal, redirect: 'error',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify({model, stream: false, messages, ...parameters})});
  const body = await readBody(response, provider);
  if (!response.ok) {
    throw new ProviderError(`${provider} returned HTTP ${response.status} for ${model}. Check the endpoint and installed model.`, body);
  }
  try { return {reply: JSON.parse(body), body}; }
  catch { throw new ProviderError(`${provider} returned invalid JSON.`, body); }
}

function baselineMessages(view: View) {
  return [{role: 'system', content: instructions}, {role: 'user', content: JSON.stringify(view)}];
}

export function ollamaController(model: string, {
  endpoint = 'http://127.0.0.1:11434', seed = 1, temperature = .7, topP = .9, tokens = 128, context = 4096,
} = {}): Controller {
  const url = modelURL(model, endpoint);
  url.pathname = url.pathname.replace(/\/$/, '') + '/api/chat';
  const options = {...sampling(seed, temperature, topP),
    num_predict: integer('tokens', tokens, 1, 512), num_ctx: integer('context', context, 512, 16384)};
  return {
    metadata: {type: 'ollama', model, url: url.href, options, instructions, format},
    async decide(view, signal) {
      const {body, reply} = await chat('Ollama', url, model, baselineMessages(view), signal, {options, format});
      if (typeof reply?.message?.content !== 'string') throw new ProviderError('Ollama returned no message content.', body);
      return {raw: reply.message.content, generatedTokens: reply.eval_count};
    },
  };
}

type StudioInfo = {version?: string; modelConfiguration?: object; toolSupport?: 'native' | 'default' | 'unverified'};
export function lmstudioController(model: string, {
  endpoint = 'http://127.0.0.1:1234', seed = 1, temperature = .7, topP = .9, tokens = 128,
  interaction = 'structured' as Interaction, explorationMode: requestedMode = 'baseline' as ExplorationMode,
  toolChoice = undefined as 'required' | 'auto' | undefined, context = 4096, serverInfo = {} as StudioInfo, cueAfterToolResult = false, hostOnlyRetries = false,
  confirmStop = false, explainBoredom = false,
} = {}): Controller {
  const url = modelURL(model, endpoint);
  const base = url.pathname.replace(/\/$/, '');
  url.pathname = (base.endsWith('/v1') ? base : base + '/v1') + '/chat/completions';
  const options = {...sampling(seed, temperature, topP), max_tokens: integer('tokens', tokens, 1, 512)};
  if (!['structured', 'motor-json', 'native-tools', 'hermes-tools'].includes(interaction)) throw new Error('Unknown LM Studio interaction mode.');
  if (!object(serverInfo) || (serverInfo.version !== undefined && typeof serverInfo.version !== 'string') ||
      (serverInfo.modelConfiguration !== undefined && !object(serverInfo.modelConfiguration)) ||
      (serverInfo.toolSupport !== undefined && !['native', 'default', 'unverified'].includes(serverInfo.toolSupport))) {
    throw new Error('Expected LM Studio version, modelConfiguration object and native, default or unverified toolSupport.');
  }
  const native = interaction === 'native-tools';
  const hermes = interaction === 'hermes-tools';
  if (toolChoice !== undefined && (!native || !['auto', 'required'].includes(toolChoice))) {
    throw new Error('--tool-choice requires native-tools and a value of auto or required.');
  }
  const exploration = explorationMode(requestedMode, interaction);
  if (cueAfterToolResult && (!native || exploration !== 'bayesian' || toolChoice === 'auto')) {
    throw new Error('The action cue requires Bayesian exploration and required native tools.');
  }
  if (hostOnlyRetries && !cueAfterToolResult) throw new Error('Host-only retries require the action cue.');
  if (confirmStop && !hostOnlyRetries) throw new Error('Stop confirmation requires host-only retries.');
  if (explainBoredom && !hostOnlyRetries) throw new Error('The boredom cue requires host-only retries.');
  const baseline = interaction === 'structured';
  // Keep the system prompt identical in task and Bayesian runs; only the returned learning data differs.
  const prompt = baseline ? instructions : hermes ? motorInstructions(true) + '\n' + hermesInstructions : motorInstructions(native, confirmStop);
  const inputBudget = integer('context', context, 512, 16384) - tokens - 128;
  const parameters = native ? {tools, tool_choice: toolChoice ?? 'required', parallel_tool_calls: false} : hermes ? {} :
    {response_format: {type: 'json_schema', json_schema: {name: 'clydie_action', strict: true, schema: baseline ? format : motorFormat}}};
  return {
    metadata: {type: 'lmstudio', model, url: url.href, options, instructions: prompt, interaction, ...parameters,
      ...(exploration !== 'baseline' && {explorationMode: exploration}),
      ...(cueAfterToolResult && {actionCue: actionCuePolicy}),
      ...(hostOnlyRetries && {retryPolicy: groundedRetryPolicy}),
      ...(confirmStop && {stopPolicy: confirmStopPolicy}),
      ...(explainBoredom && {boredomPolicy, boredomCuePolicy}),
      context, inputBudget, serverInfo: {version: serverInfo.version ?? null, modelConfiguration: serverInfo.modelConfiguration ?? null,
        toolSupport: serverInfo.toolSupport ?? 'unverified'}},
    async decide(view, signal, history = [], recordInput) {
      const input = baseline ? {messages: baselineMessages(view), inputBytes: undefined} :
        motorMessages(prompt, view, history, interaction, inputBudget, exploration !== 'baseline',
          hostOnlyRetries ? 'log-only' : undefined, cueAfterToolResult, explainBoredom);
      if ((hermes || confirmStop) && input.inputBytes !== undefined) recordInput?.({messages: input.messages, inputBytes: input.inputBytes});
      const {reply, body} = await chat('LM Studio', url, model, input.messages, signal, {...options, ...parameters});
      const choice = reply?.choices?.[0];
      if (!choice?.message || (!native && typeof choice.message.content !== 'string')) {
        throw new ProviderError('LM Studio returned no message content.', body);
      }
      if (hermes && (choice.message.role !== 'assistant' || choice.message.tool_calls?.length || choice.message.function_call)) {
        throw new ProviderError('Expected an assistant text message from the Hermes transport.', body);
      }
      return {raw: native ? JSON.stringify(choice.message) : choice.message.content, generatedTokens: reply.usage?.completion_tokens,
        responseMetadata: {id: reply.id, model: reply.model, finishReason: choice.finish_reason, usage: reply.usage,
          systemFingerprint: reply.system_fingerprint, inputBytes: input.inputBytes,
          ...(!baseline && {messages: input.messages})}};
    },
  };
}

/** The live Clydie model interface used by the CLI and local integration check. */
export function clydieController(model: string, options: Omit<NonNullable<Parameters<typeof lmstudioController>[1]>,
  'interaction' | 'explorationMode' | 'toolChoice' | 'cueAfterToolResult' | 'hostOnlyRetries' | 'confirmStop' | 'explainBoredom'> = {}) {
  const controller = lmstudioController(model, {
    ...options, context: options.context ?? 8192,
    interaction: 'native-tools', explorationMode: 'bayesian', toolChoice: 'required', cueAfterToolResult: true, hostOnlyRetries: true, confirmStop: true,
    explainBoredom: true,
  });
  controller.metadata.noOpPolicy = noOpPolicy;
  return controller;
}
