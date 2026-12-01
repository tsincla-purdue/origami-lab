# Clydie v0.3

Clydie explores one sheet through the same tactile hand as the playground. A local instruction model chooses one action at a time. A small host moves the hand, keeps the experiment and records what happened. A seeded random controller can take the model's place in the same loop. Neither controller has a construction objective. [First three episodes and their records](verification/clydie-v0/README.md)

## Run an episode

Use Node.js 24 or newer and install the project dependencies with `npm ci` from the repository root. Load Granite 4.2 3B in LM Studio with an 8192-token context and thinking disabled. Start the local server from the Developer tab and check the loaded instance identifier at `http://127.0.0.1:1234/v1/models`. To run the 30-decision cue experiment in PowerShell:

```powershell
npm.cmd run clydie -- --model clydie-granite42 --seed 17 --max-decisions 30 --max-commands 1024 --timeout-ms 60000
```

Use the loaded instance identifier as `--model`. For a different server address set `--endpoint`; the base URL can end in `/v1`. Set `--context` to the loaded context if it differs from 8192. The host sends `--tokens` as `max_tokens`.

The command prints the run directory, a behavioral summary and a motor replay result. Each run gets a fresh directory under `runs/clydie/` with `episode.json` and `experiment.json`. Use `--output DIR` to choose a different parent or `--initial PATH/experiment.json` to start from a verified saved sheet. Memory starts empty.

The seeded random control also runs with the model server stopped.

```sh
npm run clydie -- --controller random --seed 17 --max-commands 60
```

## Native-tool conversation

Clydie starts with the invitation and standing user objective. The host posts one request per decision to `/v1/chat/completions` with eight motor functions, `tool_choice: "required"` and parallel calls disabled. Positioned functions take numeric `x` and `y` arguments. Other functions take an empty object. The host validates exactly one call before the hand moves. The raw assistant message stays in the record.

A tool result identifies the executed motor range and final hand state. The first reading gives the projected sensation. Subsequent entries change fields in order, with `null` marking a cleared landmark. Each count repeats the entire reading, including its events. After expanding the counts, sample `i` pairs with `positions[i]`, the exact hand coordinates `[x,y]` for motor index `motorStart + i`. A crossing felt during a step is associated with the sampled hand position at the end of that step. The engine’s event and target coordinates stay private. A stopped or interrupted action can have zero commands. The terminal tool result is recorded even when there is no next inference.

After an executed call, the next request keeps the assistant call and its host-generated tool result adjacent, then adds one host-authored user-role message.

```text
[Host protocol notice — not a human request]
Request exactly one motor function.
```

When the latest tool result contains `learning.boring: true`, that notice explains the flag.

```text
[Host protocol notice — not a human request]
`boring: true` means each of your last three scored actions added little information to the predictor. Consider a different action that could teach you something new. Request exactly one motor function.
```

The first valid `stop` consumes a decision and returns `stopStatus: "pending"` with the current hand state and an empty motor range. The next request keeps the call and result together and asks:

```text
[Host protocol notice — not a human request]
Call `stop` again to end this episode, or choose another motor function to continue exploring.
```

If the next valid call is `stop`, it returns `stopStatus: "confirmed"` and ends the episode with `agent-stop`. Any other valid call clears the pending stop and runs normally. A pending stop preserves the grip and paper. Both stops consume a decision and produce zero motor commands and Bayesian observations. A host limit can end an episode while a stop is pending.

The invitation starts the first request. A reply that fails validation executes zero commands and consumes a decision. The host saves the reply verbatim in the episode log. On retry it keeps the last confirmed tool result and sends one host notice with the rejected decision number.

```text
[Host protocol notice — not a human request]
Action rejected (decision 11). The hand did not move. Call exactly one motor function.
```

If the latest tool result has the flag, the retry notice inserts the same explanation before its request for one motor function. A rejection while a stop is pending adds the confirm-or-continue instruction to the notice.

The live host also rejects requests that cannot probe or change the confirmed hand state. Examples include a `move` to the current position, a stationary `beginTrace` while tracing, and an idle `release` with nothing to clear. The host compares exact coordinates and uses the gesture projection to check whether a same-position drag would change the draft or snap. A nonzero move, a grip attempt, a resisted drag, and a release that clears the trace or grip still go through the tactile engine. The episode keeps the raw rejected call and `decisions[].noOpReason`. The numbered retry explains the rejection and retains the previous tool result. The rejected call consumes one decision and contributes zero motor commands, sensory samples, or Bayesian updates.

The host retains up to `--recent-limit` complete exchanges. Each request starts with the hand state before the oldest retained exchange. To fit the configured context it evicts older pairs first, then removes sensory memory or recent motor observations from the snapshot. The UTF-8 input budget accounts for messages, the cue and tool schemas, and reserves the requested output tokens plus 128 tokens for template overhead. If the newest complete tool exchange and its cue cannot fit, the run ends with a diagnostic and keeps the full result in the record.

Native-tool episodes use version 6. Live episodes record the cue, retry and confirmation policies under `controller.actionCue`, `controller.retryPolicy` and `controller.stopPolicy`. The explanation uses `controller.boredomCuePolicy: "explain-latest-flag-v1"`. Offline replay rebuilds the submitted messages, the motor path, each paired result and the stop confirmation state. Archived episodes without the explanation policy retain their original notices. Archived episodes without the confirmation policy retain single-call stops.

Live episodes record `controller.noOpPolicy: "tactile-preflight-v1"`. Replay repeats the checks against the reconstructed tactile state before each decision and rebuilds the retry notices. Archived episodes without the policy replay their stationary commands as recorded.

## Bayesian feedback

**What the predictor learns.** Each episode starts a new categorical model with a symmetric Dirichlet prior of one count per outcome. A context groups the observed hand mode, last projected contact class and chosen motor type. A positioned choice also uses the destination’s region on each axis (below, within or above the original unit interval), distance from the hand (zero, up to 0.25, or farther) and dominant direction of displacement. Only the statistics use these groups. The hand receives the original continuous coordinates.

Each executed choice supplies one outcome, even if a move crosses several features. The model checks all projected samples in the executed prefix and uses the first matching category in this fixed precedence order, starting with failed grip, acquired grip, resistance, rejected, unverified, accepted, snap acquisition, contact event, other event, no reported event. The full ordered readings and positions remain available separately. Invalid requests, `stop` and actions interrupted before their first motor command supply no observations.

**How to read the scores.** For category counts $a_i$ including the prior, let $A=\sum_i a_i$. Before the action the model predicts $p_i=a_i/A$. Observing category $i$ increments its count once. The realized information gain is the KL divergence from the updated Dirichlet distribution to the preceding one. For integer counts it is $g_i=[\ln(A/a_i)+H_{a_i}-H_A]/\ln 2$ bits, with $H_n=\sum_{j=1}^n 1/j$. The expected gain before execution is $\sum_i p_i g_i$. Records round both gains to 12 decimal places. An unexpected failure can be informative. Even a variable outcome eventually yields little information about its probabilities once that context has many observations.

Model episodes record `controller.explorationMode: "bayesian"` and include `curiosity` with the model revision, prior, distance threshold and outcome order. A decision’s `prediction` records its context, pre-action probability vector in that order, prior observation count and expected gain. The separate host `learning` field in the tool result records the observed category, prior observation count, expected gain and realized gain. It describes epistemic progress in this coarse predictor. The tactile readings still describe what the hand felt, and the model retains authority over every action. Replay rebuilds the predictor from the verified trajectory and checks the forecasts and returned scores. Use `inspect` and `replay` below with the model server stopped.

Live episodes record `controller.boredomPolicy: "three-low-gains-v1"`. When the three most recent scored actions each have a recorded realized gain below 0.05 bits, the current tool result includes `learning.boring: true`. Each scored call contributes once across predictor contexts. Unscored decisions leave the sequence intact, and a score of 0.05 bits or higher resets it. Clydie chooses its response. Replay derives the flag from the scored actions even after older tool results have left the conversation. Archived episodes without this policy keep their original learning results.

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
| `--model ID` | Required for live inference | Choose an installed LM Studio instance. |
| `--controller` | `lmstudio` | Run live inference or use `random` for the deterministic control. |
| `--endpoint` | `http://127.0.0.1:1234` | Model server base URL. |
| `--lmstudio-info FILE` | Unreported version/configuration, unverified tool support | Include operator-observed LM Studio metadata in the episode. |
| `--seed` | 1 | Integer 0–2147483647. Sets the baseline generator or the requested model sampling seed. |
| `--temperature`, `--top-p` | 0.7, 0.9 | Model sampling parameters. |
| `--tokens`, `--context` | 128, 8192 | Maximum generated tokens per reply (1–512) and context window (512–16384). Set the same context value on model load. |
| `--max-commands`, `--max-decisions` | 100, 100 | Independent limits, each 1–2048. Invalid replies consume a decision. Interpolated movements each consume one motor command. |
| `--duration-ms`, `--timeout-ms` | 600000, 30000 | Wall-clock limits for the episode and each model request, including model loading. |
| `--step`, `--pixels-per-unit` | 0.125, 400 | Maximum length per interpolated move (0.01–1 sheet units) and virtual scale (32–4096 pixels per unit). |
| `--recent-limit` | 6 | Most recent motor steps and most recent conversation exchanges (1–16 each) retained before input compaction. |
| `--sensory-limit` | 6 | Consecutive sensory reading ranges retained by the host (1–16). |
| `--trajectory-limit` | 2048 | Native tactile recorder's command capacity, 0–2048. Its independent 4096-event cap also applies. |

The host can stop on a command or decision limit, elapsed time, provider failure, or Ctrl-C. The record distinguishes these endings. A malformed action is saved verbatim and followed by a short format correction on the next budgeted decision. A transport failure or timeout ends the episode immediately. A malformed provider envelope is kept up to 64 KiB with an explicit truncation flag for larger replies.

## What the controller can experience

The fixed system message invites Clydie to play with the paper, let its experience suggest a question, and follow surprises or change direction freely. It also supplies the action vocabulary, coordinates and meanings of sensations. The hand snapshot contains motor position, hand mode, recent steps and host sensory memory. The model receives detached readings. The model service has no handle to the session or host tools. [Protocol and prompt](../src/clydie/protocol.ts)

- `beginDrag` and `beginTrace` place the hand directly. `move` follows a straight line in equal steps from the current motor position. Each takes flat numeric `x` and `y` arguments in [−1, 2]. Validated choices store these coordinates under `at`. The original sheet spans [0, 1] on each axis, with y increasing upwards.
- `release`, `mark`, `flip` and `unfold` issue the corresponding hand command. They take no coordinates. `stop` requests an end to the episode without touching the paper. The host validates the whole reply before execution.
- Each executed command contributes a position, proximity, contact class, snap state and validation status when present. The view retains up to the last eight events per command and reports how many were omitted. Contact class, snap constraint class and resistance status are the only event details passed through. Event coordinates, hidden target coordinates, identities, shapes and diagnostic reasons stay with the host. Vision is absent.
- Movement interpolation uses only the starting motor position and requested destination. It follows the path until completion or a host limit. The underlying tactile hand handles surface sampling, snapping, gesture interpretation and validation.
- Historical structured episodes can contain an optional note with a `kind` of `question`, `conjecture` or `reflection` and up to 240 characters of free text. The host stamps it with `beforeMotorIndex` when the choice passes validation. At index 4, only motors 0–3 have executed. A proposed move may then issue several commands before the next view. A rejected reply executes nothing and adds no note.
- Each recent step includes its zero-based motor index. The delta compares contact, proximity, landmark, snap state, validation outcome and omitted-event count with the preceding step, including one that has since fallen out of the window. Changed fields have their old and new values. `eventsChanged` compares the ordered safe event lists. The list itself is stored once in `sense.events`. `firstReading` identifies a sample with no predecessor. `noReportedChange` requires equal sensor fields and event sequences, with no current or omitted event. Motor positions are available separately.
- Host `sensoryMemory` coalesces consecutive identical projected readings, excluding motor position, into inclusive `firstMotorIndex`–`lastMotorIndex` ranges. Event order, repeated events and omitted-event counts take part in equality. A repeated event in a range was reported once per matching command. The full trajectory preserves each position and native event. Only model-authored text enters `inquiryNotebook`. The host never grades it.

Each working window evicts its oldest entry at its configured limit. The serialized controller view has a second UTF-8 byte budget, recorded in `memoryPolicy`. It drops whole entries, choosing the oldest source index among windows with multiple entries (the last index of a sensory range). Ties drop sensory ranges first, then recent steps, then notes. If singleton entries still exceed the budget, the range and then the note can drop. The latest executed step is always retained. `nextMotorIndex` and the first retained indices identify omitted motor history. `omittedInquiryNotes` counts notes outside the view. Final memories in the saved episode use the count limits.

While tracing, a nonzero `move` samples the path to the next position. A trace
start elsewhere lifts and repositions the finger. The underlying tactile API can
still report a stationary `beginTrace` with zero new events.
[Stationary-trace verification](verification/tracing-continuity.md)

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

For a real local-model smoke test, load the model and start LM Studio on the same machine. Set `CLYDIE_ENDPOINT` if using a different address. This checks for a valid reply and verifies motor replay within four decisions and four motor commands.

```powershell
npm.cmd run preclydie
$env:CLYDIE_MODEL = 'clydie-granite42'
node scripts/test-clydie-local.mjs
```
