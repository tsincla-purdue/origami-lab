# Stage 2.8.1 — Predict the next available view

Build the host with `npm run worldmodel:build` and add `--stage281` to the usual `node scripts/continual-lifetime.mjs` command. To start from an existing lifetime, use an independent copy of a pre-intervention generation with its original inputs and authorized plan. For a social lifetime, keep the original social configuration and retrieval index. The intervention initializes its own visual head from the developmental training partition and retains the copied tactile policy, temporal dynamics and social recall. Continue Stage 2.8.1 runs with `--stage281`. Continue Stage 2.8 runs with `--stage28`. The flags are mutually exclusive, and the worker rejects mismatched interventions or an unknown next-view checkpoint version. Checkpoints, host logs and reports identify this predictor as `next-view-v1`. [Stage 2.8](CLYDIE-VISUAL-STAGE28.md)

## Choice and feedback

Every candidate predicts the first registered field for which the retinal availability flag will be true after that decision. That may be the next frame, a preview while Clydie is still gripping the sheet, or a view several decisions later. Before each choice, the predictor uses the last observed field as an anchor. The frozen observer state, current tactile embedding, motor state, visibility flag, and pooled anchor and adaptive belief fields describe the prefix. The proposed command and its tactile-memory and visual path queries describe the candidate. The adaptive temporal model revises the blind field using each actual tactile outcome. Each choice still commits to a single primitive.

The 64 fixed nonlinear features `φ` feed a Bayesian regression on the change from the anchor to the first visible endpoint. If `A` is the anchor, `M` the inverse posterior precision and `B` the feature-to-target statistic, the predicted endpoint is `A + φᵀMB`. The visual contribution to a candidate's score is

```text
0.5 × log(1 + φᵀMφ) / r₀
r₀ = 0.5 × log(1 + trace(M₀ G₀))
```

`M₀` and `G₀` are the initial inverse precision and developmental feature Gram matrix. The denominator is fixed at initialization. This score measures how much one endpoint can reduce parameter uncertainty. It uses no immediate-visibility discount, duration bonus or image-change reward. Native and retrieved candidates use the same scoring function. The existing habituated tactile gain, attention along the candidate's path and random exploration still apply.

The head estimates the endpoint under the continuations represented by its data. Initialization uses one uniformly sampled prefix per completed training interval, including the opening action and later blind decisions in the eligible pool. As Clydie's behavior changes, each wholly autonomous interval adds one update at a reproducibly sampled prefix. The reservoir retains one feature vector regardless of interval length. Eligibility and the sampling RNG are checkpointed. The predictor receives the proposed primitive and what has already been sensed. Future actions, future tactile outcomes, realized duration and the endpoint are excluded from its input.

The chosen forecast is sealed before feedback. The returning frame closes the interval once, records the initial and latest errors, and supplies the target for the subsequent posterior update. Calibration uses per-cell mean squared errors from the latest sealed forecast in the held-out developmental partition, with separate scales for consecutive views and gap returns. The initial calibration is checkpointed as a fixed reference. When a stratum has no qualifying validation endpoints, the ledger still records raw residuals and only tactile surprise contributes new attention there. Tactile observations continue through blind steps. The first view on an anchorless sheet establishes the anchor as a warm-up. Opening and revised forecasts carry full-field hashes and the center cell. Completed gap returns also archive the three full fields as base64-encoded zlib streams of little-endian `float32` values in 8 × 16 × 16 channel-first order.

A completed same-sheet handoff at the matching pose carries the anchor, corrected belief, opening and latest forecasts, sampled feature, and eligibility. The initial frame at an episode boundary does not consume a second endpoint. Tactile familiarity carries on the same sheet up to the 2,048 most recently used contexts, the maximum number of autonomous decisions in a computational episode. A fresh sheet, an interrupted boundary or a handoff at a different pose censors any open interval. Human actions still revise sensory belief and attention. Any interval containing a human primitive is ineligible for autonomous endpoint learning. Human play leaves the autonomous posterior and exploration RNG intact.

## Replay the original candidate sets

```sh
python -m worldmodel.replay_next_view --manifest episodes.json \
  --foundation foundation.pt --bayes bayes.pt --temporal temporal.pt --cache perception.pt
```

The manifest lists requested `[episode, decision]` pairs in `select`. The `episodes` array lists consecutive episodes in chronological order, including the preceding prefix even if no decisions in it are selected. Each entry supplies `experience` (the archived public transitions), `retina` (the corresponding raw retinal records), and `choices` (decision logs containing the original ordered `candidates` and `selectedIndex` on the selected decisions). Relative paths resolve from the manifest. Set `carry` on an episode with a continuing sheet. The first entry requires the immediately preceding lifetime `checkpoint`. Later entries may supply their own preceding checkpoints to reproduce the original adaptive weights at those boundaries. Between supplied checkpoints the shadow replay keeps the last supplied temporal weights and learns from the recorded outcomes. Each result names the generation used for its adaptive weights.

The command writes one JSON line per requested decision. It scores every original candidate before ingesting the outcome and records its primitive, tactile gain, visual gain, attention and total. The executed and rescored indices are distinct fields. The replay executes the recorded evidence stream and leaves all supplied artifacts untouched. For the historical comparison, select the 15 post-grip unfolds from episodes 8101–8127 after replaying their preceding histories. The private checkpoint, ordered candidate sets and recordings are required to report that comparison.

## Verification on disposable inputs

The 286 TypeScript tests and 75 Python tests passed. The normal lifetime runner completed 282 decisions across two episodes with one temporal optimizer step. Interrupting the second capture and restarting produced identical motor, tactile, retinal and forecast fingerprints and matching decoded scientific checkpoints. A separate 24-decision Stage 2.8 run matched the same fingerprints from the merged Stage 2.8 checkout. The retrieval regression used the ordinary catalogue and offered a primitive while vision was absent.

In a second run, activation on a copy of a 250-decision pre-intervention checkpoint produced 25 direct endpoints and one gap return over 32 decisions. The Python worker used 60.6 ms of CPU per captured decision with two threads and peaked at 400 MiB resident memory. The serialized Stage 2.8.1 checkpoint payload added about 1.65 MiB. The read-only diagnostic was exercised on a disposable recording with a supplied candidate set.

The delayed-credit fixture held tactile gain and attention at zero. The move at `(.35, .35)` won before its delayed consequences became familiar. After 200 independent returns on the same fixture prefix, its advantage disappeared.

| Fixture | Candidate | Tactile gain | Visual gain | Attention | Total |
|---|---|---:|---:|---:|---:|
| Before return learning | Unfold | 0 | 0.017404 | 0 | 0.017404 |
| Before return learning | Move | 0 | 0.934775 | 0 | 0.934775 |
| After return learning | Unfold | 0 | 0.017396 | 0 | 0.017396 |
| After return learning | Move | 0 | 0.017229 | 0 | 0.017229 |

In the tactile revision fixture, adding a felt snap during blindness reversed the ranking between moves to `(.85, .05)` and `(.85, .85)` before sight returned. Separate checks cover an early preview, a missing outcome, warm-up, a censored gap, resume and the switch from human back to autonomous play.

The held-out fixture used 12 synthetic retinal sequences with separate training recordings and test weights. It contained 32 completed intervals and three censored intervals.

| Held-out endpoint | Count | Start MSE | Latest MSE | Last visible field MSE |
|---|---:|---:|---:|---:|
| Direct | 22 | 4.87e-7 | 4.87e-7 | 0 |
| Return | 10 | 1.468e-4 | 1.462e-4 | 1.389e-4 |

In the activation smoke run, a move began a seven-decision gap. The first channel of the center cell was −0.01020 at the opening forecast, −0.00540 on the last blind decision and −0.00343 in the returning observation. The full-field MSE was 2.086e-4 at the start, 2.084e-4 at the last revision and 2.074e-4 for the last visible field. The first available frame arrived after the recorded unfold, and the interval added one update.

The developmental artifacts and the historical Stage 2.8 candidate sets were unavailable for this verification. The synthetic return errors exceeded the persistence baseline. Anticipation quality on the developmental corpus and any effect on accepted folds remain experimental outcomes.
