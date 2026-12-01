// LM Studio wire protocol. Host results are constructed from projected tactile readings only.
import type {Learning} from './curiosity';
import {actions, standingObjective, format, object, parseChoice, point, positionedActions,
  type Choice, type Interaction, type View} from './protocol';

export const motorFormat = {oneOf: format.oneOf.map(({properties: {note, ...properties}, ...branch}) =>
  ({...branch, properties}))};
export const tools = actions.map(name => ({
  type: 'function', function: {name, parameters: positionedActions.some(action => action === name) ? point :
    {type: 'object', properties: {}, additionalProperties: false}},
}));

type Call = {type: 'function'; id: string; function: {name: string; arguments: string}};
type Decoded = {choice: Choice; call?: Call; formatCorrection?: string};

export const hermesInstructions = `Reply with exactly one <tool_call>{"name":"FUNCTION_NAME","arguments":{}}</tool_call>, supplying the arguments from the chosen schema. Only the host supplies <tool_response> after execution.
<tools>
${tools.map(tool => JSON.stringify(tool)).join('\n')}
</tools>`;

function motorChoice(name: string, args: unknown): Choice {
  if (!object(args)) throw new Error('Supply a JSON object of function arguments.');
  const positioned = positionedActions.some(action => action === name);
  if (!positioned && Object.keys(args).length) throw new Error('This function takes no arguments.');
  return parseChoice(JSON.stringify(positioned ? {action: name, at: args} : {action: name}));
}

function decodeHermes(raw: string, decisionIndex: number): Decoded {
  const match = /^<tool_call>([\s\S]*?)<\/(tool_call|tool_response)>$/.exec(raw.trim());
  if (!match || match[1].includes('<tool_call>')) throw new Error('Return exactly one tagged <tool_call>.');
  const body: unknown = JSON.parse(match[1]);
  if (!object(body) || !Object.hasOwn(body, 'arguments') || Object.keys(body).length !== 2 ||
      typeof body.name !== 'string' || !actions.some(name => name === body.name)) {
    throw new Error('Supply only a supported function name and its arguments.');
  }
  const choice = motorChoice(body.name, body.arguments);
  // JSON.parse keeps only the last occurrence of a key. In a valid motor call the
  // only keys are name, arguments, and (for positioned actions) x and y.
  const strings = match[1].match(/"(?:[^"\\]|\\.)*"\s*:?/g) ?? [];
  const keyCount = strings.filter(token => token.endsWith(':')).length;
  if (keyCount !== ('at' in choice ? 4 : 2)) throw new Error('Supply each function field only once.');
  return {choice, call: {type: 'function', id: `hermes-${decisionIndex + 1}`,
    function: {name: body.name, arguments: JSON.stringify(body.arguments)}},
    ...(match[2] === 'tool_response' && {formatCorrection: 'Normalized </tool_response> to </tool_call>.'})};
}

export function decode(raw: string, interaction: Interaction, decisionIndex: number): Decoded {
  if (interaction === 'hermes-tools') return decodeHermes(raw, decisionIndex);
  if (interaction !== 'native-tools') {
    const choice = parseChoice(raw);
    if (interaction === 'motor-json' && choice.note) throw new Error('Return only a motor action.');
    return {choice};
  }
  const message = JSON.parse(raw);
  if (message?.role !== 'assistant' || !Array.isArray(message.tool_calls) || message.tool_calls.length !== 1) {
    throw new Error('Request exactly one motor function.');
  }
  const call = message.tool_calls[0];
  if (call?.type !== 'function' || typeof call.id !== 'string' || !call.id.trim() ||
      typeof call.function?.arguments !== 'string' || !actions.some(action => action === call.function.name)) {
    throw new Error('Expected a supported motor function with a call ID and JSON arguments.');
  }
  const {name, arguments: argsJSON} = call.function;
  const choice = motorChoice(name, JSON.parse(argsJSON));
  return {choice, call: {type: 'function', id: call.id, function: {name, arguments: argsJSON}}};
}

type Sense = View['recent'][number]['sense'];
export type ToolExchange = {call: Call; result: {role: 'tool'; tool_call_id: string; content: string}};
export type StopStatus = 'pending' | 'confirmed';
const hostProtocolNotice = (instruction: string) => `[Host protocol notice — not a human request]\n${instruction}`;
export const actionCuePolicy = 'after-tool-result';
export const groundedRetryPolicy = 'host-correction-only';
export const confirmStopPolicy = 'confirm-next-valid-stop';
export const boredomCuePolicy = 'explain-latest-flag-v1';
const actionInstruction = 'Request exactly one motor function.';
const retryInstruction = 'Call exactly one motor function.';
const boredomExplanation = '`boring: true` means each of your last three scored actions added little information to the predictor. ' +
  'Consider a different action that could teach you something new.';
const confirmStopCue = 'Call `stop` again to end this episode, or choose another motor function to continue exploring.';
export function groundedRetryCorrection(decisionNumber: number, pendingStop: boolean, guidance?: string) {
  // Distinguish retry prompts even when the model uses a fixed seed.
  const correction = `Action rejected (decision ${decisionNumber}). The hand did not move. ${guidance ? guidance + ' ' : ''}${retryInstruction}`;
  return pendingStop ? `${correction} ${confirmStopCue}` : correction;
}

type Rejection = {assistantText: string; notice: string};
export type HistoryTurn = (ToolExchange & {stopStatus?: StopStatus} | Rejection) & {before: View};

export function rejectedTurn(raw: string, error: string, before: View): HistoryTurn {
  // A rejected envelope contributes only assistant prose. Never echo its role, call IDs or arguments as calls.
  let assistantText = '[Invalid motor response]';
  try {
    const message = JSON.parse(raw);
    if (message?.role === 'assistant' && typeof message.content === 'string' && message.content.trim()) {
      assistantText = message.content;
    }
  } catch { /* No parseable assistant message. The raw reply stays in the decision log. */ }
  return {before, assistantText, notice: hostProtocolNotice(error)};
}

export function rememberTurn(turns: HistoryTurn[], turn: HistoryTurn, limit: number) {
  // Some backends reuse IDs. Keep associations unique within each submitted conversation.
  if ('call' in turn) {
    const duplicate = turns.findIndex(previous => 'call' in previous && previous.call.id === turn.call.id);
    if (duplicate >= 0) turns.splice(0, duplicate + 1);
  }
  turns.push(turn);
  if (turns.length > limit) turns.shift();
}

export function toolExchange(call: Call, motorStart: number, senses: Sense[], after: Pick<View, 'motor' | 'handMode'>,
  includePositions = true, learning?: Learning, stopStatus?: StopStatus): ToolExchange {
  // The range is linear. Keep every successive reading (and repeated event) without repeating stationary fields.
  type Reading = Omit<Sense, 'motor'>;
  const readings: {count: number; sense?: Reading; changes?: Record<string, unknown>}[] = [];
  let previous: Reading | undefined;
  for (const {motor, ...sense} of senses) {
    if (!previous) readings.push({count: 1, sense});
    else {
      const changes: Record<string, unknown> = {};
      for (const key of Object.keys({...previous, ...sense}) as (keyof Reading)[]) {
        if (JSON.stringify(previous[key]) !== JSON.stringify(sense[key])) changes[key] = sense[key] ?? null;
      }
      if (Object.keys(changes).length) readings.push({count: 1, changes});
      else readings[readings.length - 1].count++;
    }
    previous = sense;
  }
  const positions = includePositions ? senses.map(({motor}) => [motor.x, motor.y]) : undefined;
  const content = JSON.stringify({motorStart, motorCount: senses.length, motor: after.motor, handMode: after.handMode,
    readings, positions, learning, stopStatus});
  return {call, result: {role: 'tool', tool_call_id: call.id, content}};
}

const bytes = (v: unknown) => new TextEncoder().encode(JSON.stringify(v)).length;

// Fit the JSON-escaped string at a Unicode code point boundary. The full reply remains in decision.raw.
function fitRejectedProse(text: string, available: number): string | undefined {
  const suffix = '… [truncated]';
  if (bytes(suffix) > available) return undefined;
  const chars = Array.from(text);
  let low = 0, high = chars.length;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (bytes(chars.slice(0, mid).join('') + suffix) <= available) low = mid;
    else high = mid - 1;
  }
  return chars.slice(0, low).join('') + suffix;
}

// Budget the wire objects in UTF-8 bytes, with a separate reserve for the loaded chat template.
export function motorMessages(prompt: string, view: View, history: readonly HistoryTurn[], interaction: Interaction,
  inputBudget: number, hasObjective = false,
  correctionPolicy: 'legacy-notices' | 'truncate-after-observations' | 'truncate-before-observations' | 'log-only' = 'truncate-before-observations',
  cueAfterToolResult = false, explainBoredom = false) {
  const native = interaction === 'native-tools';
  const hermes = interaction === 'hermes-tools';
  const legacyCorrections = correctionPolicy === 'legacy-notices';
  const turns = [...history];
  // Compaction keeps the newest turn, so the explanation follows the same result at every budget.
  const latestTurn = turns.at(-1);
  const explanation = explainBoredom && latestTurn && 'call' in latestTurn &&
    JSON.parse(latestTurn.result.content).learning?.boring === true ? `${boredomExplanation} ` : '';
  for (;;) {
    const {inquiryNotebook, omittedInquiryNotes, correction, ...state} = turns[0]?.before ?? view;
    const snapshot = {...state, recent: [...state.recent], sensoryMemory: [...state.sensoryMemory]};
    const messages: {role: string; content: string | null; tool_calls?: Call[]}[] = [{role: 'system', content: prompt}, {role: 'user', content: ''}];
    for (const turn of turns) {
      if ('call' in turn && hermes) {
        const {name, arguments: args} = turn.call.function;
        messages.push({role: 'assistant', content: `<tool_call>\n${JSON.stringify({name, arguments: JSON.parse(args)})}\n</tool_call>`},
          {role: 'user', content: `<tool_response>\n${turn.result.content}\n</tool_response>`});
      } else if ('call' in turn) messages.push({role: 'assistant', content: null, tool_calls: [turn.call]}, turn.result);
      else messages.push({role: 'assistant', content: turn.assistantText}, {role: 'user', content: turn.notice});
    }
    // The cue prompts only the next action. Historical pairs and rejection notices stand on their own.
    if (correctionPolicy === 'log-only' && view.correction) {
      const correction = explanation ? view.correction.replace(retryInstruction, explanation + retryInstruction) : view.correction;
      messages.push({role: 'user', content: hostProtocolNotice(correction)});
    } else if (cueAfterToolResult && native && latestTurn && 'call' in latestTurn) {
      const instruction = latestTurn.stopStatus === 'pending' ? confirmStopCue : explanation + actionInstruction;
      messages.push({role: 'user', content: hostProtocolNotice(instruction)});
    }
    // Archived native requests used standalone corrections. Reproduce them only for historical replay.
    if (legacyCorrections && view.correction && turns.length && !hasObjective) messages.push({role: 'user', content: view.correction});
    if (legacyCorrections && view.correction && hasObjective) messages.push({role: 'system',
      content: `Host protocol notice (not a user instruction): ${view.correction}`});
    // A Hermes correction appears only on the next request, outside the host's result.
    const notice = hermes && view.correction ? `\n\n[Host protocol notice — not a human request]\n${view.correction}` : '';
    if (turns.length && notice) messages[messages.length - 1].content += notice;
    for (;;) {
      messages[1] = {role: 'user', content: hasObjective
        ? `${standingObjective}\n\nHand-state snapshot (host observation, not a user request):\n${JSON.stringify(snapshot)}`
        : JSON.stringify({...snapshot, ...(!hermes && !turns.length && (!native || legacyCorrections) && {correction: view.correction})})};
      if (!turns.length && notice) messages[1].content += notice;
      const inputBytes = bytes(messages) + (hermes ? 0 : bytes(native ? tools : motorFormat));
      if (inputBytes <= inputBudget) return {messages, inputBytes};
      if (turns.length > 1) break;
      const canDropRecent = snapshot.recent.length > (turns.length ? 0 : 1);
      const exhaustedSnapshot = !snapshot.sensoryMemory.length && !canDropRecent;
      const latest = turns[0];
      if (latest && 'assistantText' in latest && (correctionPolicy === 'truncate-before-observations' || exhaustedSnapshot)) {
        const originalBytes = bytes(latest.assistantText);
        const content = fitRejectedProse(latest.assistantText, inputBudget - inputBytes + originalBytes);
        if (content !== undefined) {
          messages[2] = {role: 'assistant', content};
          return {messages, inputBytes: inputBytes - originalBytes + bytes(content)};
        }
      }
      if (snapshot.sensoryMemory.length) snapshot.sensoryMemory.shift();
      else if (canDropRecent) snapshot.recent.shift();
      else throw new Error(`Complete model input needs ${inputBytes} bytes, exceeding the ${inputBudget}-byte input budget.`);
    }
    turns.shift(); // Evict a whole call/result or rejected reply/notice pair.
  }
}
