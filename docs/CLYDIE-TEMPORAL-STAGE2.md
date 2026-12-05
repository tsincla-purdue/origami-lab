# Clydie Stage 2 — Temporal JEPA and belief evolution

Stage 2 uses the reproduced Stage 1.5 visuotactile checkpoint as its frozen perceptual foundation. It learns a predictive state that can evolve during a visual gap and can also run forward through proposed actions. The checkpoint, developmental episodes, original partitions, retinal sidecar, and physical host records retain their Stage 1.5 fingerprints. [Stage 1.5 report](CLYDIE-VISUOTACTILE-STAGE15.md) · [Stage 2 summary JSON](verification/clydie-stage2-summary.json)

## Experienced and imagined evolution

The state contains a 128-dimensional recurrent vector, the calibrated 8 × 16 × 16 latent field, normalized motor coordinates, hand-mode probabilities, and a bit identifying an observed field. A GRU cell combines the proposed command, the current belief, and ordered tactile and visual candidate queries. The convolutional residual field update receives current and next recurrent state, the action, and calibrated distances to the commanded hand positions. The existing frozen pooling operation converts its output into the 32-dimensional visual forecast. Separate heads predict the 64-dimensional tactile target and hand mode.

An actual tactile-memory query is available on the first step of an imagined sequence. Later steps explicitly mask the tactile query and read the predicted field at the current position, destination, and ordered movement path. The most probable predicted hand mode determines whether the path is continuously sensed. Commanded coordinates follow the primitive motor semantics. Mode, tactile sensations, and material consequences are predicted. The learned rollout has no engine calls and leaves authoritative tactile memory and autonomous Bayesian play unchanged.

Assimilation first returns the prediction made from the preceding belief. The frozen Stage 1.5 observer then advances from the actual tactile and visual history and anchors the recurrent state. A current retinal observation replaces the predicted field exactly. During a gap, a learned residual updates the field using the frozen observer state, tactile embedding, and motor proprioception. Evaluators score returning vision against the field forecast produced before assimilation. The field during visual absence is an internal representation.

The `Experience` interface accepts public projected tactile observations and decoded Stage 1.5 retinal records.

```python
from worldmodel.temporal import Experience, restore

model = restore(temporal_checkpoint, stage15_checkpoint)
experience = Experience.observe(model, initial, completed_history, retinal_prefix)
trajectory = experience.imagine(proposed_actions)
prediction_before_evidence, revised_belief = experience.assimilate(action, actual_observation, actual_retina)
```

Each trajectory entry exposes the predicted recurrent state, field, motor coordinates and mode probabilities, tactile embedding, and pooled visual embedding. Episode reset constructs a new `Experience`.

## Corpus, cache, and training

Maximal gaps are measured between observed frames. A completed gap of length `k` spans `k` decisions and contains `k − 1` unavailable observations. Event counts include the transition into the gap and its returning observation.

| Partition | Episodes | Complete | Incomplete | Complete longer than four decisions | Complete with changed endpoint |
|---|---:|---:|---:|---:|---:|
| Train | 160 | 395 | 87 | 313 | 116 |
| Validation | 20 | 52 | 5 | 35 | 21 |
| Test | 20 | 49 | 8 | 43 | 16 |

The longest complete gap spanned 19 decisions. No complete natural gap ended on an accepted fold, unfold, or flip. Changed endpoints were identified from the Stage 1.5 appearance at the last and next visible frame. The detailed census includes grip, snap, and resistance events and gap-length distributions.

The 223.2 MB frozen-perception cache stores chronological tactile targets and grounded context, pooled vision and the spatial field, observer state, and causal spatial-memory queries. The host replays and fingerprints the centered scene signatures for evaluation. They never enter the transition or training objective. For the blackout intervention, the frozen observer is run again with the hidden frames masked before recurrence, and the corresponding fields supplied to the belief are masked as well.

The 1,200-decision pilot ran at about 1,508 training decisions per second with peak process memory of 714 MB on Linux. Cache creation peaked at 1.57 GB. The full run used CPU AdamW, seed 17, 20 epochs, and a median of 2,636 training decisions per second. Batches contain whole episodes. A visible anchor or the actual preceding gap history supplies every starting field. Learned beliefs are recomputed at each update.

The three terms are weighted 0.5 actual history, 0.25 two-to-four-action imagination, and 0.25 complete-gap imagination. Each uses tactile MSE, grounding through the frozen shared decoder, observer NMSE, visual field and embedding NMSE, and hand-mode cross entropy. Their respective weights are 1, 0.25, 0.25, 0.25, and 0.1. A visual target contributes only when available. Complete-gap imagination normalizes the endpoint visual target separately. Fixed scalar variances from the training partition scale the observer and each visual loss. The frozen target encoders receive no SIGReg optimization.

The final epoch used 16,000 actual predictions, 2,560 short rollouts covering 7,619 decisions, and 395 complete gap rollouts covering 3,582 decisions. Final validation tactile MSE for the three terms was 0.0394, 0.0641, and 0.0562. The final first-batch weighted gradient norms into the dynamics were 0.093, 0.073, and 0.149. The correction received gradients through the actual-history and short-rollout terms. Complete open-loop gaps start from observed fields.

## Results

### Keeping one-step competence

On 114 genuinely untouched locations in held-out developmental episodes, mean masked shared-decoder MSE was 0.01111 for Stage 2 and 0.00897 for Stage 1.5. In the controlled early and mapped untouched probes, Stage 2's shared-decoder errors were 0.0614 and 0.0986, versus 0.0407 and 0.0206. The independent linear probes were closer on mapped examples. Stage 2 retained 12/12 shared-decoder assignments in each of the one-step edge and contact tests. Grip acquisition recall fell from 0.964 to 0.911. Snap acquisition recall was zero for both, and snap loss recall fell from 0.333 to 0.278. On the 23 one-step material transformations with visual targets, visual embedding MSE improved from 0.5995 for Stage 1.5 to 0.4468 for Stage 2.

### One to four imagined decisions

The action-summary ridge baseline fits only on training episodes. It receives the initial frozen representation, action counts, horizon, and final commanded position. The table uses changing visible scenes. The full report includes field MSE, tactile latent and shared-decoder MSE, mode errors, and the unchanged and material-transformation strata.

| Horizon | Changing visible targets | Stage 2 embedding MSE | Persistence | Action summary |
|---:|---:|---:|---:|---:|
| 1 | 62 | 0.3711 | 0.8520 | 0.5192 |
| 2 | 95 | 0.3924 | 1.0348 | 0.5768 |
| 3 | 115 | 0.3956 | 1.0542 | 0.6176 |
| 4 | 130 | 0.3998 | 1.0738 | 0.6130 |

At horizon four across all examples, Stage 2 shared-decoder MSE was 0.0203 and the action summary scored 0.0563. On changing scenes, the action summary had lower field MSE than Stage 2 at that horizon, 0.0628 versus 0.0734. On unchanged scenes, persistence had the lowest visual error.

### Predicting through visual gaps

| Gap subset | Count | Persistence embedding MSE | Open-loop | Evidence-conditioned |
|---|---:|---:|---:|---:|
| Natural, changed endpoint | 16 | 1.6512 | 0.3898 | 0.4992 |
| Natural, unchanged endpoint | 33 | 0.000026 | 0.0383 | 0.0332 |
| Added blackout, changed endpoint | 4 | 0.2902 | 0.4358 | 0.4389 |
| Added blackout, unchanged endpoint | 39 | 0.000019 | 0.0540 | 0.0569 |

Open-loop prediction captured useful information on changed natural gaps. Actual evidence did not improve endpoint forecasts over open loop on that subset. Within experienced evolution, learned field correction did improve pooled embedding forecasts relative to the same actual observer with the field correction disabled, from 0.5819 to 0.4992. Field error did not improve in that comparison. The small length strata do not establish a reliable degradation curve. The synthetic blackout masks every observation in a public dragging bout containing a move, independently of validation outcomes. On its four changed endpoints, both learned embedding forecasts lost to persistence. These results measure endpoints and leave the unseen intermediate configuration unverified.

### Prespecified alternatives and belief revision

The host sealed 36 pairs of four-command trajectories before either alternative executed. The pairs shared their entire tactile and retinal prefixes and used matched sampling offsets for every outcome. Twenty-four pairs reached different material outcomes despite matching final commanded positions. Tactile latent assignment was correct for 36/36, 36/36, 30/36, and an equivalent of 18/36 across the four horizons, with ties counting as halves. Mean tactile latent contrast direction fell from 0.938 at horizon one to 0.006 at horizon four. For release-order pairs, the visual embedding assigned all 12 correctly at horizon one and reversed all 12 from horizon two onward. The sealed trajectories and detailed reports record both alternatives.

A separate revision test forecasts the same subsequent command with the prior and assimilated beliefs, with a missing tactile-memory query in both. Across 394 test predictions whose original tactile error exceeded the validation 75th percentile, assimilation reduced the next command's shared-decoder MSE from 0.0372 to 0.0304. It also reduced MSE after snap acquisition, resistance, and restored vision, while error rose from 0.0187 to 0.0219 after unsuccessful releases. Only one resistance event fell below the model's prior probability threshold of 0.5. Its next-command error increased. These logged commands can depend on preceding sensations. The sealed alternatives test prospective prediction under independent execution.

## Reproduce on CPU from PowerShell

Use PowerShell 7, Node 24, and the Python environment from the [world-model CPU guide](CLYDIE-WM.md). Set the paths to the exact Stage 1.5 input bundle or its original workspace directories. The workflow stops at diagnostics.

```powershell
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$Python = if ($env:WORLDMODEL_PYTHON) { $env:WORLDMODEL_PYTHON } else { "python" }
$Npm = if ($env:OS -eq "Windows_NT") { "npm.cmd" } else { "npm" }
$Stage15 = "runs/worldmodel/stage15-inputs"
$Run = "runs/worldmodel/temporal-stage2"
$Dataset = "$Stage15/source/dataset.json"
$Retina = "$Stage15/retina"
$Foundation = "$Stage15/model/visuotactile-model.pt"
$Stage15Cases = "$Stage15/diagnostics"
$Cache = "$Run/perception.pt"
$Model = "$Run/model/temporal-model.pt"

& $Npm ci
& $Npm run worldmodel:build
New-Item -ItemType Directory -Path $Run
node scripts/temporal-scenes.mjs --dataset $Dataset --retina $Retina --output "$Run/scenes.json"
& $Python -m worldmodel.temporal_cache --dataset $Dataset --retina $Retina --foundation $Foundation --scenes "$Run/scenes.json" --output $Cache --census "$Run/census.json"
& $Python -m worldmodel.train_temporal --cache $Cache --foundation $Foundation --output "$Run/pilot" --benchmark
& $Python -m worldmodel.train_temporal --cache $Cache --foundation $Foundation --output "$Run/model" --seed 17 --epochs 20
& $Python -m worldmodel.evaluate_temporal --cache $Cache --foundation $Foundation --model $Model --output "$Run/evaluation"

if (!(Test-Path "$Stage15Cases/cases.json")) {
    node scripts/spatial-diagnostic.mjs --output $Stage15Cases --model "$Stage15/reference/spatial-model.pt" --reference-bayes "$Stage15/reference/spatial-bayes.pt" --visual-model $Foundation --visual-bayes "$Stage15/model/visuotactile-bayes.pt" --python $Python
}
& $Python -m worldmodel.evaluate_temporal_control --model $Model --foundation $Foundation --stage15-cases "$Stage15Cases/cases.json" --output "$Run/evaluation/one-step.json"
node scripts/temporal-diagnostic.mjs --output "$Run/controlled" --model $Model --foundation $Foundation --python $Python
& $Python -m worldmodel.evaluate_temporal_control --model $Model --foundation $Foundation --input "$Run/controlled/forecast-input.json" --forecasts "$Run/controlled/forecasts.json" --trials "$Run/controlled/trials.json" --output "$Run/evaluation/counterfactual.json"
& $Python -m worldmodel.temporal_report --run $Run
& $Python -m unittest discover -s worldmodel -t .
```

Pass `--host-dir` to the scene replay when the dataset's parent has more than one `host-*` directory. Use `--prefix-cache` on `temporal_cache` if the original Stage 1 prefix cache is available. A different tactile corpus, retinal sidecar, or foundation fails fingerprint validation. The synthetic causal tests can run independently of the experiment artifacts with `python -m unittest worldmodel.test_temporal`.
