# Clydie 3.5 · Learning to look closely

**An 8× look can expose detail and slightly improve a touch forecast. We have no evidence yet that Clydie learned when to buy one.** On four held-out synthetic sheets every switch in the learned arm was explained by exploration. Giving the local forecast a say in movement also failed a content check. Keep physical reranking off.

This experiment starts from [PR #71](https://github.com/tsincla-purdue/origami-lab/pull/71), revision `de651c241fbd`. It uses a separate short-sheet runner and untrained fixture weights. It does not continue a personal lifetime, interpret a gallery rendering as a sensor, or select a continuing lineage.

## Two encounters

Use Node 24 and the [world-model Python environment](CLYDIE-WM.md) from the repository root. Use a new directory outside all lifetime roots. No listener, authorization or checkpoint conversion is involved.

```bash
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
npm run worldmodel:build
python -m worldmodel.fixture31 "$work/data"
example=("$work/data" "$work/flap" --mode script --budget 20 --episode 6 --script scripts/inspection-example.json)
python -m worldmodel.inspect35 "${example[@]}" --pause
python -m worldmodel.inspect35 "${example[@]}" --resume
node scripts/inspection-viewer.mjs "$work/flap.html" "$work/flap/trace.json"

python -m worldmodel.report35 "$work/data" --budget 48 --out "$work/results.json" --example "$work/held.json"
node scripts/inspection-viewer.mjs "$work/held.html" "$work/held.json"
```

Open either HTML file locally. **Next** pays for entry and shows the two sealed predictions when the next choice is physical. **Next touch** reveals the experience. The 64 columns are tactile coordinates. Green is positive and rust is negative. Use the exposure selector to inspect the four raw images. Amber overlays show the motor and the footprint of the local view. The geometry panel shows committed material and the blue finger path. A moving grip can have a different or unavailable optical preview.

- **Folded edge** is an operator script, separate from the selector. At choice 5 the finger is tracing a two-layer flap. At 6 the view changes without a new touch. At 7 the two predictions tie. At 8 inspection ends and tracing continues. Choices 11 and 12 open the fold. The retained crease is available to touch even when the optical surface has no internal line. The final look at empty space closes without physical evidence.
- **Held-out sheet 361** is the first test seed, chosen by index. At choice 18 exploration initiates a look. At 19 the hand releases. The local head's error is slightly higher by about 1.43 × 10⁻⁸. The selector receives no fold, grip or camera reward.
- **Take a copy** switches to a separate interactive sandbox. Trace, move or grip by pointing on the geometry. Use the inspection button while tracing, release, then pull twice to open. Return to replay discards operator changes. Running the viewer builder without a trace builds just the scripted controls without forecasts. The browser regression exercises ordinary pointer interaction. Human tactile quality remains untested.

## Interface and invariants

The experimental host owns one ordinary tactile session with both mechanics enabled. It uses the existing protocol, path interpolation, commands, outcomes and material-edge renderer. A switch is exactly `{"action":"beginInspect"}` or `{"action":"endInspect"}`. Neither has a point. The switch mask excludes redundant choices, drag, pending opening tension, mandatory actions and human control. Release closes on completion. A grasp closes before the attempt even on failure. Mark, flip, unfold, trace and move retain the flag and sample only at completion. Handoff clears inspection and relaxes opening tension. A new sheet starts off.

The wide receptor's transform and default rasterization are unchanged. The local width is 0.390625, centered on the actual motor even over background. Positive world y goes up. Four displaced 64 × 64 exposures use the same visible surfaces, side, occlusion, perimeter, ink and physical sampling. The wide stream uses the sheet seed and physical index M. The local stream uses that seed XOR `0x35c105e` and completed choice index B. Its schedule is independent of motor generation. Optical state distinguishes off, unavailable and observed, including a valid blank. The two positions queried in the local field are the current motor and the physical endpoint in the **current** frame. Out-of-frame features are zeroed with a separate mask.

B counts completed choices, M completed physical decisions, and I explicit switches. B = M + I. Each sheet is limited to 250 choices and at most 32,768 tactile commands. A switch uses one B and no commands. Partial moves retain their command evidence and end the sheet without incrementing M, refreshing either image or training. Each short episode is a publication interval on B. The last interval can be shorter, end on a switch or contain zero physical actions. Boundary closure is logged separately from the last delivered image.

The physical controller is the repository's Bayesian visuotactile Agent with 64 primitive candidates, its normal exploration and opening cue. The experimental runner has no social service, personal memory, active pursuit or time-limited motor intentions. Consequently no optical interval can prolong a legacy pursuit, satisfy its forecast, or enter a seven-action physical history. Integration with personal lifetimes, mandatory social transfers and Stage 3.4 intention expiry would require separate clock tests before use. No standard ledger assertion or network shape changed.

## Learning rules fixed for this check

1. Before sampling a physical proposal, the selector sees a compressed recurrent context, motor pose and mode, prior wide-head error and wide availability. Its unit-ridge estimate predicts a one-touch reduction in mean squared error (MSE). It receives no patch in advance. The random arm switches with probability 0.20 when legal. Learned uses the same policy until eight credited examples. It then prefers entry above 0.001 and exit below −0.001, keeping the current state in between. A 20% uniform exploration mixture makes switch probabilities 0.90 or 0.10. This margin prices each change separately. It never enters the sensory reward. Continuous buys entry at every legal opportunity and stays until automatic closure. All arms pay the same B costs.
2. On a physical choice the paired heads seal predictions of the same frozen 64-dimensional touch target. Both 92-input ridge regressions see compressed ordinary history, previous touch, proprioception, wide field, nine-component action, availability, displacement and masks. Wide gets 16 zeros where its partner gets local samples. The shared frozen encoder registers offsets independently at each scale. Controls shift the query by one quarter of the image width or substitute a previously observed field from a separate 32-item buffer. No donor means no shuffled score. Control sampling has its own random stream.
3. Score both heads and the controls before any update, using the same componentwise MSE as Agent.observe. Ordinary rejections remain experiences. The first subsequent physical gain trains the *pre-entry* context. Later active choices train their own pre-action contexts. A switch alone never updates a model. The only replay buffer here supplies control patches. No iterative optimizer is needed. The heads use online inverse and sufficient-statistic updates. The ordinary physical posterior advances only after physical feedback.
4. The optional `--rerank` intervention adds 0.01 times the paired head's predictive leverage to each free candidate's ordinary score. The default only records the comparison. Exploratory, forced and opening-cue choices bypass it. Candidate identities, ordinary winner and alternative scores remain visible. Stage E replays the first free disagreement per sheet from its exact prefix on disposable branches. The ordinary branch must reproduce the touch and forecast. Greater uncertainty can select harder-to-predict actions, so a changed ranking alone cannot establish improvement.

## Engineering results

All inputs came from disposable fixtures. The split was fixed before fitting. The representation probes used a separate folded-paper script. Exposure variants, prefixes and both sides of a sheet share its partition. The physical histories for acquisition matched the corresponding off prefix, including actions, touch hashes and wide bytes. Comparison uses the actual overlapping physical history. Equal sheet numbers alone would be insufficient.

**A · Optics.** `node scripts/inspection-optics.mjs` sweeps a synthetic visible edge at a fixed pose. A 0.0001-unit displacement produced identical bytes across all four wide exposures and the enlarged crop. RMS pixel differences at 2×, 4× and 8× were 0.245, 0.350 and 0.501. Independent 8× offsets alone gave 7.47, larger than the fine signal. Moving by 0.008 units at 8× gave 11.01. A measurable difference under common offsets need not be robust to exposure variation.

**B · Representation.** Separate ridge probes trained on 33 points from three replay-verified sheets. On 44 held-out points from four sheets, 24 had contact and only three had an edge label. Contact MSE was 0.2625 for the fixed wide image, 0.0708 for a hand-centered enlargement, 0.0641 for local pixels, 0.0645 for the local spatial field and 0.0719 after pooling. Shifting the test field gave 0.2355. A constant blank input gave 0.2516. The small edge sample limits interpretation.

**C and D · Prediction and acquisition.** Randomized training on seeds 351–353 produced 116 updates per head and 52 value updates. The auxiliary heads, selector and donor buffer then froze. Four new sheets used seeds 361–364 with 48 choices each. These share a single fitted model. Each arm starts with the same physical weights and motor seed for a sheet.

| Arm | Choices | Switches | Active choices | Scored local touches | Gain per choice × 10⁶ | Sheet range × 10⁶ |
|---|---:|---:|---:|---:|---:|---:|
| Off | 192 | 0 | 0 | 0 | 0 | 0 |
| Random | 192 | 38 | 98 | 82 | 0.204 | 0.097 to 0.416 |
| Learned | 192 | 17 | 84 | 79 | 0.139 | 0.029 to 0.259 |
| Continuous legal | 192 | 22 | 170 | 170 | 0.231 | 0.126 to 0.447 |

Active counts the state before a choice. Gain per choice sums observed paired reductions and divides by B. Missing and inactive patches supply no gain. Off has no paired prediction estimate. Ranges show between-sheet variation with only four sheets.

On the learned arm's 79 observed touches, mean wide and paired MSE were 2.887 × 10⁻⁵ and 2.853 × 10⁻⁵. Average paired improvement was 3.38 × 10⁻⁷ over wide, 1.79 × 10⁻⁷ over shifted and 3.64 × 10⁻⁷ over shuffled. The shifted advantage was essentially zero on one sheet. The report breaks these out by action, hand mode, fold depth, visible change and visibility.

The fixed margin exceeded every estimated benefit in magnitude. All 192 eligible decisions agreed with a zero-benefit selector using the same draws. Random and learned had **zero matched sheets** in joint bins of four switches and eight active choices. A cost-matched effect is unresolved. Continuous had the largest observed gain per choice. We kept the price and exploration schedule fixed.

**E · Use by the hand.** Of 65 free rankings in the learned arm, 56 changed from ordinary. None differed from either shifted or zero local inputs. All four first-disagreement branches had higher paired-head error than ordinary. This intervention mainly changed the uncertainty bonus. We found no evidence of better movement from local content.

## Recovery, resources and dry-run plan

The exact proposed **synthetic** parent for this dry run is the SHA-256 of the sorted JSON input fingerprint map, `8aedc02259648b1338be50dd6c7b4c8362b1d7a143fe82d97a9a216f7786586e`. The report records both component digests. No trained parent has been selected. Recreating fixture files under another serializer can change the fingerprints.

The runner publishes one atomic `inspection.pt` under an exclusive lock. It binds the compiled engine, input hashes, version, scale, camera, script, policy, limits and seed. The verified choice prefix reconstructs material and transient controller state in a fresh process. Resume requires equality with the committed rows, crop, pose, pending state, posterior statistics, selector and random streams before continuation. Only the reconstructed state advances. There is no duplicate committed update or choice. The derived JSON can be regenerated by resuming. The viewer builder checks clocks, sensor hashes and local offsets before embedding a recorded trace. Inactive rows retain no local image. The selector never sees evaluator labels, which the host returns only after verification.

The 20-choice script used 645,988 checkpoint bytes and 89,534 JSON bytes. Sheet 361 retained 415,611 JSON bytes for 48 choices. At that density 250 choices would take about 2.1 MiB of JSON. Budget separately for the checkpoint and temporary replacement. Each retained file has a 32 MiB ceiling and publication preserves a 1 GiB free-space reserve. No rows were dropped. The full synthetic comparison took roughly 31–36 seconds on this shared CPU with one PyTorch thread. Prefix reconstruction adds work proportional to the retained history. These are short-sheet estimates only.

For another independent dry run, fix disjoint seed groups, input hashes, costs, exploration, budgets, strata and sample count before fitting. Repeat the four-arm comparison above without reranking. Report each sheet and separately initialized model individually. Stop on invalid replay, clock mismatch, stale imagery, a missing checkpoint field, divergent physical prefixes, a storage refusal or a short budget. Report absent controls and unmatched strata explicitly. Before any longer experiment, resolve the scale of predicted benefit versus cost on separate development data, then freeze a new design and require fresh held-out and matched evidence. No private launcher or trained pilot is needed for these checks.

For each sheet and arm, report parent and model identity, partition, seed, B/M/I, commands, inspections and dwell, available/absent/blind/partial/rejected/censored counts, head and selector updates, wide and paired MSE, shifted and shuffled advantages, gain per choice, zero-benefit agreement, ranking changes, branch losses, storage, runtime and replay gaps. Include the matched denominator, per-sheet differences, uncertainty and the count of independent fits.

```bash
python -m unittest worldmodel.test_inspection worldmodel.test_pursuit worldmodel.test_report34
python -m unittest discover -s worldmodel -t .
npm test
npm run build
npx --no-install playwright test tests/inspection.browser.mjs
```
