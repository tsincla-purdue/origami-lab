# Clydie 3.5 · Learning to look closely

**A closer look exposed detail. We found no evidence that Clydie learned when to look.** Across 79 scored touches on four synthetic test sheets, the learned arm's paired forecast beat wide-only by a small amount. Shifting the patch while preserving availability did slightly better still. These forecasts give no evidence that accurate spatial registration helped. Exploration explained every switch. Keep physical reranking off.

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

- **Folded edge** is an operator script, separate from the selector. At choice 5 the finger is tracing a two-layer flap. At 6 the view changes without a new touch. At 7 the two predictions tie. At 8 inspection ends and tracing continues. The move at 9 shows “Paired head (no local input)” even if the two heads disagree. Only a scored forecast with local evidence before the action shows a reduction, including a tie or a negative value. Outcomes stay hidden until completion. Choices 11 and 12 open the fold. The retained crease is available to touch even when the optical surface has no internal line. The final look at empty space closes without physical evidence.
- **Held-out sheet 361** is the first test seed, chosen by index. At choice 18 exploration initiates a look. At 19 the hand releases. The score stays visible after the camera closes. The local head's error is slightly higher by about 1.43 × 10⁻⁸. The selector receives no fold, grip or camera reward.
- **Take a copy** switches to a separate interactive sandbox. Trace, move or grip by pointing on the geometry. Use the inspection button while tracing, release, then pull twice to open. Return to replay discards operator changes. Running the viewer builder without a trace builds just the scripted controls without forecasts. The browser regression exercises ordinary pointer interaction. Human tactile quality remains untested.

## Interface and invariants

The experimental host owns one ordinary tactile session with both mechanics enabled. It uses the existing protocol, path interpolation, commands, outcomes and material-edge renderer. A switch is exactly `{"action":"beginInspect"}` or `{"action":"endInspect"}`. Neither has a point. The switch mask excludes redundant choices, drag, pending opening tension, mandatory actions and human control. Release closes on completion. A grasp closes before the attempt even on failure. Mark, flip, unfold, trace and move retain the flag and sample only at completion. Handoff clears inspection and relaxes opening tension. A new sheet starts off.

The wide receptor's transform and default rasterization are unchanged. The local width is 0.390625, centered on the actual motor even over background. Positive world y goes up. Four displaced 64 × 64 exposures use the same visible surfaces, side, occlusion, perimeter, ink and physical sampling. The wide stream uses the sheet seed and physical index M. The local stream uses that seed XOR `0x35c105e` and completed choice index B. Its schedule is independent of motor generation. Optical state distinguishes off, unavailable and observed, including a valid blank. The two positions queried in the local field are the current motor and the physical endpoint in the **current** frame. Out-of-frame features are zeroed with a separate mask.

B counts completed choices, M completed physical decisions, and I explicit switches. B = M + I. Each sheet is limited to 250 choices and at most 32,768 tactile commands. A switch uses one B and no commands. Partial moves retain their command evidence and end the sheet without incrementing M, refreshing either image or training. Each short episode is a publication interval on B. The last interval can be shorter, end on a switch or contain zero physical actions. Boundary closure is logged separately from the last delivered image.

The motor limit takes priority over a simultaneous decision limit. The host relaxes opening tension after the final reading without another command, image or update. For seed 17, a drag from (1, 0) to (0, 0), release and first pull consume 103 commands. With four choices the fold remains closed and B = M = 4, I = 0 at either command limit. At 103 the checkpoint clears tension. At 104 it preserves tension. With five choices and 104 commands, resuming after choice four opens the fold once on the second pull and reproduces the uninterrupted trace and learned state. Sealing checks the ordinary ending, checkpoint, material, tactile readings, wide frames and independent replay.

The physical controller is the repository's Bayesian visuotactile Agent with 64 primitive candidates, its normal exploration and opening cue. The experimental runner has no social service, personal memory, active pursuit or time-limited motor intentions. Consequently no optical interval can prolong a legacy pursuit, satisfy its forecast, or enter a seven-action physical history. Integration with personal lifetimes, mandatory social transfers and Stage 3.4 intention expiry would require separate clock tests before use. No standard ledger assertion or network shape changed.

## Learning rules fixed for this check

1. Before sampling a physical proposal, the selector sees a compressed recurrent context, motor pose and mode, prior wide-head error and wide availability. Its unit-ridge estimate predicts a one-touch reduction in mean squared error (MSE). It receives no patch in advance. The random arm switches with probability 0.20 when legal. Learned uses the same policy until eight credited examples. It then prefers entry above 0.001 and exit below −0.001, keeping the current state in between. A 20% uniform exploration mixture makes switch probabilities 0.90 or 0.10. This margin prices each change separately. It never enters the sensory reward. Continuous buys entry at every legal opportunity and stays until automatic closure. All arms pay the same B costs.
2. On a physical choice the paired heads seal predictions of the same frozen 64-dimensional touch target. Both 92-input ridge regressions see compressed ordinary history, previous touch, proprioception, wide field, nine-component action, availability, displacement and masks. Wide gets 16 zeros where its partner gets local samples. The shared frozen encoder registers offsets independently at each scale. The representation, forecasting and ranking controls all roll the 16-column field four columns right with wraparound. Column j reads original column (j − 4) mod 16. Only field content moves. Candidate sets, query positions and masks stay fixed. A normalized endpoint at +0.768 stays valid and −1.1264 stays masked with zero features. The shuffled control substitutes a previously observed field from a separate 32-item buffer. No donor means no shuffled score. Control sampling has its own random stream.
3. Score both heads and the controls before any update, using the same componentwise MSE as Agent.observe. Ordinary rejections remain experiences. The first subsequent physical gain trains the *pre-entry* context. Later active choices train their own pre-action contexts. A switch alone never updates a model. The only replay buffer here supplies control patches. No iterative optimizer is needed. The heads use online inverse and sufficient-statistic updates. The ordinary physical posterior advances only after physical feedback.
4. The optional `--rerank` intervention adds 0.01 times the paired head's predictive leverage to each free candidate's ordinary score. The default only records the comparison. Exploratory, forced and opening-cue choices bypass it. Candidate identities, ordinary winner and alternative scores remain visible. Stage E replays the first free disagreement per sheet from its exact prefix on disposable branches. The ordinary branch must reproduce the touch and forecast. Greater uncertainty can select harder-to-predict actions, so a changed ranking alone cannot establish improvement.

## Engineering results

All inputs came from disposable fixtures. Each representation split was fixed before its probe fit. The representation probes used a separate folded-paper script. Exposure variants, prefixes and both sides of a sheet share its partition. The physical histories for acquisition matched the corresponding off prefix, including actions, touch hashes and wide bytes. Comparison uses the actual overlapping physical history. Equal sheet numbers alone would be insufficient.

Against reviewed commit `f207809`, all 19 acquisition histories matched (three training sheets and four arms on four test sheets). We compared choices, selector records, command counts, touch and image hashes, physical losses and final physical random states. None hit the motor boundary. Only that boundary changes the pending pull in a physical checkpoint. The diagnostic scores and representation partitions have no path into ordinary action selection with reranking off.

**A · Optics.** `node scripts/inspection-optics.mjs` sweeps a synthetic visible edge at a fixed pose. A 0.0001-unit displacement produced identical bytes across all four wide exposures and the enlarged crop. RMS pixel differences at 2×, 4× and 8× were 0.245, 0.350 and 0.501. Independent 8× offsets alone gave 7.47, larger than the fine signal. Moving by 0.008 units at 8× gave 11.01. A measurable difference under common offsets need not be robust to exposure variation.

**B · Representation.** The evaluator takes each scripted sheet's geometry immediately after the first accepted release in verified replay. For these convex single folds it sorts each facet's material vertices, includes its six affine coefficients and layer order, and sorts the facet records. Coordinates and coefficients round to the nearest 10⁻⁹ grid point before equality comparison. Seed, facet identifiers, hand location and exposure play no part. The learner receives no geometry.

Seeds 351, 352 and 364 snapped to the same half-fold at x = 0.5. Each other seed produced a distinct fold. For the **geometry-disjoint** probe, any group containing a training seed goes wholly into training. This moves 364 into training for this probe alone. The original seed split reproduces the earlier scores but shares a shape. The exploratory sensitivity check keeps training fixed and omits 364.

| Split | Partition | Seeds | Shapes | Sheets | Points | Contact positives | Edge positives |
|---|---|---|---:|---:|---:|---:|---:|
| Geometry-disjoint | Train | 351–353, 364 | 2 | 4 | 44 | 21 | 3 |
| Geometry-disjoint | Test | 361–363 | 3 | 3 | 33 | 19 | 2 |
| Original seed split | Train | 351–353 | 2 | 3 | 33 | 16 | 2 |
| Original seed split | Test | 361–364 | 4 | 4 | 44 | 24 | 3 |
| Exploratory, fixed training | Train | 351–353 | 2 | 3 | 33 | 16 | 2 |
| Exploratory, fixed training | Test | 361–363 | 3 | 3 | 33 | 19 | 2 |

| Contact MSE | Wide | Enlarged crop | Local pixels | Spatial field | Pooled | Shifted | Blank |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry-disjoint | 0.308649 | 0.058256 | 0.053866 | 0.057117 | 0.063509 | 0.287072 | 0.253960 |
| Original seed split | 0.262476 | 0.070830 | 0.064139 | 0.064479 | 0.071899 | 0.235549 | 0.251607 |
| Exploratory, fixed training | 0.266644 | 0.063134 | 0.055062 | 0.056920 | 0.066782 | 0.239757 | 0.252525 |

The **enlarged crop** already centers the wide image on the hand. Comparing it with true local pixels isolates the extra resolution, a 0.004391 reduction in contact MSE on the geometry-disjoint test. Three test shapes and only two edge positives limit interpretation.

**C and D · Prediction and acquisition.** Randomized training on seeds 351–353 produced 116 updates per head and 52 value updates. The auxiliary heads, selector and donor buffer then froze. Four new sheets used seeds 361–364 with 48 choices each. These share a single fitted model. Each arm starts with the same physical weights and motor seed for a sheet.

| Arm | Choices | Switches | Active choices | Scored local touches | Gain per choice × 10⁶ | Sheet range × 10⁶ |
|---|---:|---:|---:|---:|---:|---:|
| Off | 192 | 0 | 0 | 0 | 0 | 0 |
| Random | 192 | 38 | 98 | 82 | 0.204 | 0.097 to 0.416 |
| Learned | 192 | 17 | 84 | 79 | 0.139 | 0.029 to 0.259 |
| Continuous legal | 192 | 22 | 170 | 170 | 0.231 | 0.126 to 0.447 |

Active counts the state before a choice. Gain per choice sums observed paired reductions and divides by B. Missing and inactive patches supply no gain. Off has no paired prediction estimate. Ranges show between-sheet variation with only four sheets.

On the learned arm's 79 observed touches, mean wide and paired MSE stayed at 2.887 × 10⁻⁵ and 2.853 × 10⁻⁵. Average paired improvement was 3.38 × 10⁻⁷ over wide and 3.64 × 10⁻⁷ over shuffled. The report breaks these out by action, hand mode, fold depth, visible change and visibility.

The old query displacement could move endpoints into or out of view while retaining their original validity bits. The table shows **shifted MSE minus aligned MSE** over available touches. Positive values favor the aligned patch. Off has no such touches.

| Arm | Reviewed `f207809` | Fixed availability |
|---|---:|---:|
| Random | +1.293 × 10⁻⁷ | −8.485 × 10⁻⁹ |
| Learned | +1.793 × 10⁻⁷ | −1.204 × 10⁻⁸ |
| Continuous legal | +7.965 × 10⁻⁸ | +2.781 × 10⁻⁹ |

The apparent learned-arm advantage over shifted reversed. No learned-arm sheet favored alignment, with one effectively tied. This small sample gives no reliable evidence for either displacement or alignment improving forecasts.

The fixed margin exceeded every estimated benefit in magnitude. All 192 eligible decisions agreed with a zero-benefit selector using the same draws. Random and learned had **zero matched sheets** in joint bins of four switches and eight active choices. A cost-matched effect is unresolved. Continuous had the largest observed gain per choice. We kept the price and exploration schedule fixed.

**E · Use by the hand.** Of 65 free rankings in the learned arm, 56 changed from ordinary. None differed from either shifted or zero local inputs. All four first-disagreement branches had higher paired-head error than ordinary. This intervention mainly changed the uncertainty bonus. We found no evidence of better movement from local content.

## Recovery, resources and dry-run plan

The exact proposed **synthetic** parent for this dry run is the SHA-256 of the sorted JSON input fingerprint map, `8aedc02259648b1338be50dd6c7b4c8362b1d7a143fe82d97a9a216f7786586e`. The report records both component digests. No trained parent has been selected. Recreating fixture files under another serializer can change the fingerprints.

The runner publishes one atomic `inspection.pt` under an exclusive lock. It binds the compiled engine, input hashes, version, scale, camera, script, policy, limits and seed. The verified choice prefix reconstructs material and transient controller state in a fresh process. Resume requires equality with the committed rows, crop, pose, pending state, posterior statistics, selector and random streams before continuation. Only the reconstructed state advances. There is no duplicate committed update or choice. The derived JSON can be regenerated by resuming. The viewer builder checks clocks, sensor hashes and local offsets before embedding a recorded trace. Inactive rows retain no local image. The selector never sees evaluator labels, which the host returns only after verification.

The 20-choice script used 646,052 checkpoint bytes and 89,560 JSON bytes. Sheet 361 retained 415,650 JSON bytes for 48 choices. At that density 250 choices would take about 2.1 MiB of JSON. Budget separately for the checkpoint and temporary replacement. Each retained file has a 32 MiB ceiling and publication preserves a 1 GiB free-space reserve. No rows were dropped. The full synthetic comparison took roughly 25–29 seconds on this shared CPU with one PyTorch thread. Prefix reconstruction adds work proportional to the retained history. These are short-sheet estimates only.

For another independent dry run, fix disjoint seed groups, input hashes, costs, exploration, budgets, strata and sample count before fitting. Repeat the four-arm comparison above without reranking. Report each sheet and separately initialized model individually. Stop on invalid replay, clock mismatch, stale imagery, a missing checkpoint field, divergent physical prefixes, a storage refusal or a short budget. Report absent controls and unmatched strata explicitly. Before any longer experiment, resolve the scale of predicted benefit versus cost on separate development data, then freeze a new design and require fresh held-out and matched evidence. No private launcher or trained pilot is needed for these checks.

For each sheet and arm, report parent and model identity, partition, seed, B/M/I, commands, inspections and dwell, available/absent/blind/partial/rejected/censored counts, head and selector updates, wide and paired MSE, shifted and shuffled advantages, gain per choice, zero-benefit agreement, ranking changes, branch losses, storage, runtime and replay gaps. Include the matched denominator, per-sheet differences, uncertainty and the count of independent fits.

```bash
npm run worldmodel:build
npm run social:build
npm run build
npm test
python -m unittest worldmodel.test_inspection worldmodel.test_thought worldmodel.test_thought_observer worldmodel.test_pursuit worldmodel.test_report34
python -m unittest discover -s worldmodel -t .
MKL_CBWR=COMPATIBLE python -m unittest discover -s worldmodel -t .
python3 -B tests/audit/test_audit.py
npx --no-install playwright test tests/inspection.browser.mjs
ORIGAMI_AUDIT_EXPORTS=1 npx --no-install playwright test
```
