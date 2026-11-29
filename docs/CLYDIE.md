# Clydie v0.3

Clydie explores one sheet through the same tactile hand as the playground. A local instruction model chooses one action at a time. A small host moves the hand, keeps the experiment and records what happened. A seeded random controller can take the model's place in the same loop. Neither controller has a construction objective. [First three episodes and their records](verification/clydie-v0/README.md)

## Run an episode

Use Node.js 24 or newer in the repository root. The baseline and saved episodes work with Node alone after installing the existing project dependencies.

```sh
npm ci
npm run clydie -- --controller random --seed 17 --max-commands 60
```

For live inference with Ollama, start Ollama locally and choose an installed instruction model that supports structured JSON output. For example, `ollama pull smollm2:360m` installs a small model. Start `ollama serve` if the service is stopped. Model installation requires access to the weights. Once installed, inference runs locally without an API key.

```sh
npm run clydie -- --controller ollama --model smollm2:360m --seed 17 --max-commands 60
```

### LM Studio

Load an instruction model in LM Studio. For the default interaction, choose one that supports structured output. Start the local server from the Developer tab. Its default address is `http://127.0.0.1:1234`. Copy the loaded model identifier from the server or from the `id` field in its model list.

```sh
curl http://127.0.0.1:1234/v1/models
npm run clydie -- --controller lmstudio --model '<loaded-model-id>' --seed 17 --max-commands 60
```

Use `--endpoint http://127.0.0.1:PORT` for a different server address. A base URL ending in `/v1` also works. The default structured interaction posts to `/v1/chat/completions` with the shared action schema in `response_format.json_schema`. Every reply still passes through the host action parser. Set the context window when loading the model in LM Studio. The CLI sends `--tokens` as `max_tokens`.

The command prints the run directory, a behavioral summary and a motor replay result. Each run gets a new directory under `runs/clydie/`, ignored by Git. It contains `episode.json` and a separate `experiment.json` in the ordinary Origami Lab format. Use `--output DIR` to choose a different parent. To give Clydie a previously saved sheet, pass `--initial PATH/experiment.json`. The host verifies that file by import. Memory always starts empty.

### Compare LM Studio interaction modes

| Mode | What chooses an action | What the model receives next |
| --- | --- | --- |
| `structured` (default) | Constrained JSON with an optional inquiry note | The v0.3 view with host readings and separate model notebook |
| `motor-json` | Constrained JSON with motor fields only | A bounded hand and sensory view, with no notebook |
| `native-tools` | One of eight OpenAI-compatible motor functions with `tool_choice: "required"` by default | A host-generated `role: "tool"` result paired with the assistant call by ID |
| `hermes-tools` | One motor function encoded as tagged assistant text | An alternating user-role message containing the actual host result in `<tool_response>` tags |

All four modes use the same invitation, hand, interpolation and recorder. The motor-only prompts share their measurement contract and motor instructions. Transport-specific instructions describe how to request an action and read the result. In tool mode, positioned functions take flat numeric `x` and `y` arguments. The other functions take `{}`. The host disables parallel calls and validates exactly one call. Invalid or missing calls consume a decision and receive a format correction. The raw assistant message, including any accompanying prose, stays available for inspection. For a valid call, only the function call is echoed in the assistant message.

A tool result identifies the executed motor range and final hand state. The first reading gives the projected sensation. Subsequent entries change fields in order, with `null` marking a cleared landmark. Each count repeats the entire reading, including its events. After expanding the counts, sample `i` pairs with `positions[i]`, the exact hand coordinates `[x,y]` for motor index `motorStart + i`. A crossing felt during a step is associated with the sampled hand position at the end of that step. The engine’s event and target coordinates stay private. A stopped or interrupted action can have zero commands. The terminal tool result is recorded even when there is no next inference.

When a native reply fails validation, the host includes its ordinary prose as an assistant message. A rejected envelope without usable assistant text gets the placeholder `[Invalid motor response]`. The next message begins with `[Host protocol notice — not a human request]` and gives the validation error. Its `user` role lets strict templates alternate turns after a plain assistant response. The label identifies the host as its author. Every validated call produces a tool result, including a failed grip. A rejected reply executes no action. The system message appears only at the beginning.

The host retains up to `--recent-limit` complete exchanges, counting each call/result or rejected reply/notice as one pair. Each request starts with the hand state before the oldest retained exchange. To fit the configured context, it evicts older pairs first. It then shortens retained rejected prose before removing sensory memory or recent motor observations from the snapshot. The host measures UTF-8 bytes of messages and schemas and reserves the requested output tokens plus 128 tokens for template overhead. This is a conservative input estimate. LM Studio chooses the actual template and reports tokenizer usage when available. A shortened reply ends with `… [truncated]` and the original stays in the episode. If a complete tool result cannot fit, the run ends with a diagnostic and preserves it on disk.

Native-tool episode version 6 stores the exact messages for returned completions in `decisions[].responseMetadata.messages`, the raw reply, latency, and the call and host result in `decisions[].tool`. Offline replay reconstructs the messages, motor path and paired result from the starting sheet. Replay also supports v1–v5 and reconstructs the historical correction roles for archived requests. Native v3 records reproduce the original tool result with only the final hand position. See the matched-run commands and interpretation guide. [Local verification guide](verification/clydie-interactions.md)

### Hermes-compatible text calls

Select `--interaction hermes-tools` with the loaded model's identifier. The system prompt presents the motor schemas inside `<tools>`. The request uses ordinary chat messages and omits the API tool and response-format parameters. The model returns one complete JSON object with `name` and `arguments` inside `<tool_call>…</tool_call>`. For example, a release is `<tool_call>{"name":"release","arguments":{}}</tool_call>`. Only the observed closing-tag error `</tool_response>` is accepted as an alternative. The host records this normalization in `decisions[].formatCorrection`.

The host checks the function, arguments and coordinates before execution. Prose, pseudo-code, extra fields, multiple calls and incomplete JSON consume a decision and execute zero commands. The next request includes a short host notice. Rejected text stays in the record and the notice expires after that request. Validated calls return the same readings and learning data as native tools, including the outcome of a failed grip. The hand's result is serialized as JSON inside `<tool_response>` in a user-role message. The adapter retains complete call/result pairs and includes the tagged definitions in its input-byte budget.

Version 7 records preserve the original assistant text, submitted messages, validated choice, motor commands and feedback. A host-generated ID such as `hermes-3` identifies a validated call by its one-based decision number. Offline replay rebuilds the canonical tagged history and verifies the recorded corrections, IDs, executed motor path and results.

For the six-decision smoke test, load the model with an 8192-token context, start the server and run this in PowerShell. Substitute the identifier reported by your server if it differs.

```powershell
npm.cmd run clydie -- `
  --controller lmstudio --interaction hermes-tools --exploration-mode task `
  --model clydie-hermes3 --context 8192 --seed 17 --temperature 0.7 --top-p 0.9 --tokens 128 `
  --max-commands 8 --max-decisions 6 --timeout-ms 60000 --output runs/clydie/hermes3-adapter-smoke
```

Check for at least one executed motor command. Use the printed run directory for the offline check, which should print `Motor replay verified`.

```powershell
npm.cmd run clydie -- inspect "<run-directory>/episode.json"
npm.cmd run clydie -- replay "<run-directory>/episode.json"
```

A `decision-limit` ending with only format errors means the model replied but supplied no valid action. A `provider-error` or `model-timeout` ending identifies a request failure. After a successful smoke run, repeat the existing ten-minute `task` and `bayesian` runs with `--interaction hermes-tools` and the same model, sampling parameters and episode limits as the matched experiment.

### Compare autonomous learning objectives

Use `--exploration-mode` independently of the sampling settings. Both `native-tools` and `hermes-tools` support the standing user objective and return the hand’s results in separate messages.

| Condition | Standing user objective | Predictor feedback |
| --- | --- | --- |
| `baseline` (default) | Original invitation only | None |
| `task` | Original invitation and the user’s autonomous prediction-learning objective | None |
| `bayesian` | Same invitation and user objective as `task` | One `learning` field per executed choice |

Load the same model in LM Studio with an 8192-token context for this comparison. The standing objective and intact tool/result pairs need more space under the host’s conservative UTF-8 budget. A 4096-token configuration can exhaust that budget on the second request. This loop uses a fresh square, the same seed and the same inference and motor limits in every condition.

```sh
for condition in baseline task bayesian; do
  npm run clydie -- --controller lmstudio --interaction native-tools \
    --exploration-mode "$condition" --model qwen/qwen3-4b-2507 \
    --context 8192 --seed 17 --temperature 0.7 --top-p 0.9 --tokens 128 \
    --max-commands 40 --output "runs/clydie/$condition"
done
```

In `task` and `bayesian`, the initial user message begins with the standing objective in ordinary language, followed by a labeled host-observation snapshot. History compaction retains the objective alongside the oldest retained snapshot. The two modes share the system prompt and initial user instruction. Bayesian tool results also include a `learning` field. Each executed action returns its readings through the selected tool format. Host protocol notices identify validation errors. The standing objective appears once per submitted history, in the initial user message. Clydie can continue, change direction or stop.

**What the predictor learns.** Each episode starts a new categorical model with a symmetric Dirichlet prior of one count per outcome. A context groups the observed hand mode, last projected contact class and chosen motor type. A positioned choice also uses the destination’s region on each axis (below, within or above the original unit interval), distance from the hand (zero, up to 0.25, or farther) and dominant direction of displacement. Only the statistics use these groups. The hand receives the original continuous coordinates.

Each executed choice supplies one outcome, even if a move crosses several features. The model checks all projected samples in the executed prefix and uses the first matching category in this fixed precedence order, starting with failed grip, acquired grip, resistance, rejected, unverified, accepted, snap acquisition, contact event, other event, no reported event. The full ordered readings and positions remain available separately. Invalid requests, `stop` and actions interrupted before their first motor command supply no observations.

**How to read the scores.** For category counts $a_i$ including the prior, let $A=\sum_i a_i$. Before the action the model predicts $p_i=a_i/A$. Observing category $i$ increments its count once. The realized information gain is the KL divergence from the updated Dirichlet distribution to the preceding one. For integer counts it is $g_i=[\ln(A/a_i)+H_{a_i}-H_A]/\ln 2$ bits, with $H_n=\sum_{j=1}^n 1/j$. The expected gain before execution is $\sum_i p_i g_i$. Records round both gains to 12 decimal places. An unexpected failure can be informative. Even a variable outcome eventually yields little information about its probabilities once that context has many observations.

Task and Bayesian episodes record the condition under `controller.explorationMode`. Bayesian records include `curiosity` with the model revision, prior, distance threshold and outcome order. A decision’s `prediction` records its context, pre-action probability vector in that order, prior observation count and expected gain. The separate host `learning` field in the tool result records the observed category, prior observation count, expected gain and realized gain. It describes epistemic progress in this coarse predictor. The tactile readings still describe what the hand felt, and the model retains authority over every action. Replay rebuilds the predictor from the verified trajectory and checks the forecasts and returned scores. Use `inspect` and `replay` below with the model server stopped.

## Inspect, replay and continue

These commands use a saved demonstration record and work with the model server stopped. Use a new filename for each export.

```sh
npm run clydie -- inspect docs/verification/clydie-v0/a.json.gz
npm run clydie -- replay docs/verification/clydie-v0/b.json.gz --export baseline-paper.json
npm run dev
```

**Inspect** shows the exact proposed action and note, any error, each motor position and its sensations, validation reasons, the final notebook and counts. The full JSON also includes the precise view before each decision. A note belongs to the decision that proposed the action, and its provenance ends at the preceding motor command. The model can still write unsupported claims.

**Replay** applies the recorded inputs to a fresh tactile session from the saved starting experiment. It checks the feedback and canonical experiment against the record using `replayTactileTrajectory`. The model takes no part in replay. A repeated live inference run can make different choices even with the same seed.

**Continue** by choosing **Import** in the existing playground and loading the run's `experiment.json` or the file produced by `replay --export`. Inspect the geometry, use the history controls, manipulate the sheet and export again. The episode file contains the decision history and is read by the CLI.

## Controls

| CLI option | Default | Meaning |
| --- | --- | --- |
| `--controller`, `--model` | `ollama`, model required | Select `ollama`, `lmstudio` or `random`. Supply the installed model identifier for either model provider. |
| `--endpoint` | Loopback port 11434 (Ollama) or 1234 (LM Studio) | Model server base URL. The default structured interaction shares its prompt and tactile view with Ollama. |
| `--exploration-mode` | `baseline` | Select `baseline`, `task` or `bayesian`. The latter two require native or Hermes tools. |
| `--interaction` | `structured` | LM Studio supports `structured`, `motor-json`, `native-tools` and `hermes-tools`. |
| `--tool-choice` | `required` for native tools | Select `auto` to reproduce the previous native transport setting. The effective value is recorded in `controller.tool_choice`. |
| `--lmstudio-info FILE` | Unreported version/configuration, unverified tool support | Include operator-observed LM Studio metadata in the episode. |
| `--seed` | 1 | Integer 0–2147483647. Sets the baseline generator or the requested model sampling seed. |
| `--temperature`, `--top-p` | 0.7, 0.9 | Model sampling parameters. |
| `--tokens`, `--context` | 128, 4096 | Maximum generated tokens per reply (1–512) and context window (512–16384). LM Studio uses the specified context for host budgeting in the experimental modes. Set the same value on model load. The episode output budget is at most decisions × tokens with a conforming provider. |
| `--max-commands`, `--max-decisions` | 100, 100 | Independent limits, each 1–2048. Invalid replies consume a decision. Interpolated movements each consume one motor command. |
| `--duration-ms`, `--timeout-ms` | 600000, 30000 | Wall-clock limits for the episode and each model request, including model loading. |
| `--step`, `--pixels-per-unit` | 0.125, 400 | Maximum length per interpolated move (0.01–1 sheet units) and virtual scale (32–4096 pixels per unit). |
| `--recent-limit`, `--notebook-limit` | 6, 6 | Most recent executed motor steps (1–16) and model-written inquiry notes (0–16) retained in the next view. |
| `--sensory-limit` | 6 | Consecutive sensory reading ranges retained by the host (1–16). |
| `--trajectory-limit` | 2048 | Native tactile recorder's command capacity, 0–2048. Its independent 4096-event cap also applies. |

A model can choose `stop`. The host can stop on a command or decision limit, elapsed time, provider failure, or Ctrl-C. The record distinguishes these endings. A malformed action is saved verbatim and followed by a short format correction on the next budgeted decision. A transport failure or timeout ends the episode immediately. A malformed provider envelope is kept up to 64 KiB with an explicit truncation flag for larger replies.

## What the controller can experience

The baseline provider sends two messages per request. The fixed system message invites Clydie to play with the paper, let what it experiences suggest a question (however small), pursue that question through its hands, and follow surprises or change direction freely. The exploration itself is the point; there is no prescribed shape, problem or outcome. It also supplies the action vocabulary, coordinate conventions and meanings of sensations. The user message contains only the hand’s motor position and current mode (`handMode` is `idle`, `tracing` or `dragging`), recent executed actions with projected feedback and literal deltas, host sensory memory, model inquiry notes, a motor index and any format correction. The system message and JSON schema are saved verbatim in model records. The controller receives detached data. The isolated model service has no handle to the session or host tools. A custom JavaScript controller, like other code running in the Node process, is trusted code. [Protocol and prompt](../src/clydie/protocol.ts)

- `beginDrag` and `beginTrace` place the hand directly. `move` follows a straight line in equal steps from the current motor position. Each requires `at` with finite numeric `x` and `y` in [−1, 2]. The original sheet spans [0, 1] on each axis, with y increasing upwards.
- `release`, `mark`, `flip` and `unfold` issue the corresponding hand command. They take no coordinates. `stop` ends deliberation without touching the paper. The host validates the whole reply before execution.
- Each executed command contributes a position, proximity, contact class, snap state and validation status when present. The view retains up to the last eight events per command and reports how many were omitted. Contact class, snap constraint class and resistance status are the only event details passed through. Event coordinates, hidden target coordinates, identities, shapes and diagnostic reasons stay with the host. Vision is absent.
- Movement interpolation uses only the starting motor position and requested destination. It follows the path until completion or a host limit. The underlying tactile hand handles surface sampling, snapping, gesture interpretation and validation.
- An optional note has a `kind` of `question`, `conjecture` or `reflection` and up to 240 characters of free text. The host stamps it with `beforeMotorIndex` when the choice passes validation. At index 4, only motors 0–3 have executed. A proposed move may then issue several commands before the next view. A rejected reply executes nothing and adds no note.
- Each recent step includes its zero-based motor index. The delta compares contact, proximity, landmark, snap state, validation outcome and omitted-event count with the preceding step, including one that has since fallen out of the window. Changed fields have their old and new values. `eventsChanged` compares the ordered safe event lists. The list itself is stored once in `sense.events`. `firstReading` identifies a sample with no predecessor. `noReportedChange` requires equal sensor fields and event sequences, with no current or omitted event. Motor positions are available separately.
- Host `sensoryMemory` coalesces consecutive identical projected readings, excluding motor position, into inclusive `firstMotorIndex`–`lastMotorIndex` ranges. Event order, repeated events and omitted-event counts take part in equality. A repeated event in a range was reported once per matching command. The full trajectory preserves each position and native event. Only model-authored text enters `inquiryNotebook`. The host never grades it.

Each working window evicts its oldest entry at its configured limit. The serialized controller view has a second UTF-8 byte budget, recorded in `memoryPolicy`. It drops whole entries, choosing the oldest source index among windows with multiple entries (the last index of a sensory range). Ties drop sensory ranges first, then recent steps, then notes. If singleton entries still exceed the budget, the range and then the note can drop. The latest executed step is always retained. `nextMotorIndex` and the first retained indices identify omitted motor history. `omittedInquiryNotes` counts notes outside the view. Final memories in the saved episode use the count limits.

While tracing, `move` samples the path to the next position. Repeating
`beginTrace` at the same position consumes a motor command and reports the
current sensation with zero new events. A trace start elsewhere lifts and
repositions the finger. [Stationary-trace verification](verification/tracing-continuity.md)

A sensing finger can trace without gripping. A drag start yields `grip-acquired`
and dragging mode, or `grip-failed` and idle mode. After a failed grip, moving
only changes the hand position. An acquired grip can still encounter resistance
on a move or release. The model sees the grip event and any verdict status.
The host retains the original diagnostic, including `no-grab` and its native
resistance event. The diagnostic summary counts those native events.

During tracing, an optional `landmark: {kind, intensity}` signals a nearby exposed
corner, intersection or mark. It is local to the current motor sample. The
ordinary contact and proximity fields remain available. Sensing a feature
does not affect the path or establish a grip. [Tactile ranges and contact precedence](TACTILE.md)

The v0.2 comparison uses the original Qwen choices as a control and supports a
fresh, matched LM Studio episode. [Baseline measurements, limits and commands](verification/clydie-v02.md)

The random baseline samples positions uniformly from the original unit square. At rest it starts a trace or a drag with equal probability within an 88% chance of starting a bout. The remaining choices split evenly between flip and unfold. During a bout it normally moves (62%) or releases. At a felt intersection a 25% chance of marking comes out of the move probability. A rejected grab returns the policy to rest. The baseline generates no notes and uses the host budget to end. Its decisions, including these feedback rules, are part of the experimental condition. [Controllers](../src/clydie/controllers.ts)

## Record layout

| Field | Contents |
| --- | --- |
| `version`, `controller`, `settings`, `started`, `elapsedMs` | Episode format (v2 for structured, v4 for motor JSON, v6 for native tools, v7 for Hermes text tools), controller, seed, model tag, prompt, schema and generation options where applicable, limits and timing. |
| `initial`, `experiment` | Full starting and final canonical experiments, including the Origamio revision and numerical policy. |
| `decisions[]` | Pre-decision host view, raw model reply when available, generated token count when reported, validated choice or diagnostic, and a zero-based `motorStart` and `motorCount`. |
| `trajectory`, `overflow` | The native tactile log plus any subsequent host diagnostic entries. Each pairs a motor command with its complete feedback. Decision ranges index the concatenation. |
| `sensoryMemory`, `inquiryNotebook`, `memoryPolicy` | Final host readings, separate time-stamped model notes, and versioned retention rules. |
| `ending`, `summary` | Reason for stopping and post-episode measures. |

A budget can end a planned move partway through. The requested endpoint stays in the decision. Only issued motor commands enter the log. A full or disabled recorder with missing motor entries produces an explicitly incomplete trajectory. The diagnostic overflow preserves what the host experienced. The replay command reports `incomplete` and exits unsuccessfully in that case.

LM Studio records the requested model, generation parameters and exact response format under `controller`. Each decision with returned message content also keeps the reported completion ID, served model, finish reason and token usage in `responseMetadata` when supplied. These fields stay in the host record. Version 2 replay also reconstructs every presented view and both final memories from the verified motor trace and the recorded decisions. Version 1 retains its original replay and its `notebook`. Inspection labels historical notes, including notes called `observation`, as model-authored text. The native tactile version and canonical experiment format keep their independent versions.

For the matched Qwen experiment and prompt-size measurements, see the [grounded sensing implementation note](verification/clydie-grounding.md).

The summary counts contact acquisitions, snap acquisitions, resistance events and validation statuses per motor command. A draft movement can encounter resistance without committing an operation. The separate canonical history shows which operations entered the sheet's history. The runner computes these measures after the episode and never sends them to the controller.

## Verification

`npm test` runs the mock-provider, boundary, timeout, replay and common-path tests alongside the folding and tactile suites. `npm run test:browser` includes import and human continuation of a saved model episode. The independent audit can also inspect an exported sheet with `python3 -B scripts/audit_experiment.py experiment.json`.

For an **optional real local-model integration test**, start Ollama with an installed model, then run the following. Set `CLYDIE_ENDPOINT` as well if the service uses a different address. This checks for a validated reply and verifies motor replay within four decisions and four motor commands. It runs separately from CI.

```sh
npm run preclydie
CLYDIE_MODEL=smollm2:360m node scripts/test-clydie-local.mjs
```

To run the same manual integration check against a loaded LM Studio model, use its identifier below. The test calls the local server, requires a valid action or stop decision, and verifies motor replay.

```sh
npm run preclydie
CLYDIE_PROVIDER=lmstudio CLYDIE_MODEL='<loaded-model-id>' node scripts/test-clydie-local.mjs
```
