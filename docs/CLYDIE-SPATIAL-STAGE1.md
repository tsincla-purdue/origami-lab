# Clydie Stage 1 — Spatially grounded JEPA

Stage 1 binds every projected tactile sample to the hand's position, displacement, and mode. It then reuses those observations as a bounded spatial memory. This is one one-step architecture with a 64-dimensional tactile target and 128-dimensional recurrent state. The primitive action generator and habituated Bayesian scoring use the existing tactile host. [CPU setup](CLYDIE-WM.md) · [Developmental collection](CLYDIE-WM-DEVELOPMENT.md)

## Observation and memory

Tactile and positional fields travel together in the contextual token sequence. The contextual GRU sees signed movement and mode for each actual reading. Relocations carry their observed change of position and a separate flag indicating that the interval was unsensed. Event tokens retain order and lack point positions. Manipulation memory stores snap and resistance events with the motor segment that reported them. A shared tactile-processing network feeds two encoders. The JEPA target branch embeds only the tactile stream. The recurrent branch embeds the spatially registered stream, the previous action, proprioception, and the current memory readout.

The tracing index stores contact frequencies, proximity, landmark evidence, and local spread. It keeps samples with no contact and excludes idle hand positions. A separate index tracks endpoint sensations under the acquired grip. Tracing evidence is suspended while dragging. Releasing a grip clears its manipulation evidence. An accepted fold, unfold, flip, or mark clears the previous spatial evidence and increments the material epoch. A rejected gesture retains the tracing map. Each independent episode starts with an empty map.

Cells store sample counts, mean position, sensory first and second moments, and the last sample time. Their observations are represented by raw statistics across training and play. For a query at \(x\), visible coverage and the sensory estimate use the same local kernel and normalization.

```text
weight(i, x) = count(i) × exp(−0.5 × (distance(x, cellMean(i)) / bandwidth)²)
coverage(x) = sum of weights within two bandwidths
estimate(x) = weighted sensory mean / coverage(x)
```

A read returns a known-evidence mask, log coverage, mean freshness, sensory estimates, and local standard deviations. A traced location with no contact has a known mask and a nonzero no-contact frequency. An unobserved location has a zero mask. With the 0.02-unit bandwidth, at most 25 cell lookups contribute per position. A circular insertion order bounds the tracing and manipulation maps at 512 and 192 cells, respectively.

Each candidate reads its endpoint evidence. A continuous, active move also reads locations sampled along the proposed segment, arranged in eight ordered bins. Each bin carries its strongest local sensory reading, its position along the path, coverage fraction, and its first and last coverage masks. These features preserve local peaks and flag gaps at the bin resolution. Evaluating a candidate reads the current map without simulating any outcome. The predictor and the Bayesian feature map receive the same ordered readout. A completed physical action contributes one Bayesian update.

For training, the dataset reader precomputes each candidate readout before applying its outcome. These readouts include every earlier observation in the episode, including observations preceding a truncated training window. Offline replay, diagnostic inference, and live play call the same observation encoder and spatial index.

## Run Stage 1 on CPU

Use the Windows ARM64 or WSL setup in the v0.1 guide. In PowerShell, set `WORLDMODEL_PYTHON` to the configured Python executable. Run from the repository root.

```powershell
$Stage = "runs/worldmodel/spatial-stage1"
npm.cmd run worldmodel:collect -- --policy developmental-babbling --episodes 12 --decisions 100 --seed 7043 --step 0.01 --max-commands 12000 --output "$Stage/pilot"
npm.cmd run worldmodel:collect -- --policy developmental-babbling --episodes 200 --decisions 100 --seed 17 --step 0.01 --max-commands 12000 --output "$Stage/collection"
npm.cmd run worldmodel:audit-corpus -- --dataset "$Stage/collection/dataset.json"
& $Python -m worldmodel.train_spatial --dataset "$Stage/collection/dataset.json" --output $Stage --epochs 20 --step 0.01
npm.cmd run worldmodel:spatial-diagnostic -- --output "$Stage/diagnostic" --step 0.01
& $Python -m worldmodel.evaluate_spatial --model "$Stage/spatial-model.pt" --cases "$Stage/diagnostic/cases.json" --output "$Stage/diagnostic/evaluation.json"
npm.cmd run worldmodel:spatial-smoke -- --root $Stage
```

The learner uses one seed and the whole-episode split of the guided corpus. Training saves a causal prefix cache, the JEPA with five ensemble heads, and the corresponding Bayesian initialization. The spatial bandwidth can be configured through `--bandwidth`. Raising the explicit low-level command budget uses the host's full motor log for replay. The ordinary tactile session still has its original bounded diagnostic buffer, and the application retains its existing sampling. Partial final commands are logged and excluded from training or Bayesian updates.

The diagnostic generator executes public commands against the intact sheet and a physically folded sheet. It uses separate seeds for probe calibration and held-out testing. The report includes mapped and early histories at the same target, real versus empty and misregistered readouts for fixed state and full history, a raw kernel reference, and changes after an actual fold. Kernel scores across all targets use the calibration mean wherever the memory has no coverage. The known-only scores restrict both predictors to the same covered examples. The 48 held-out action pairs execute both alternatives independently after replaying their shared prefix. The diagnostic first saves `forecast-input.json` with the completed prefixes and proposed actions. It seals the predictions in `forecasts.json` before executing either alternative. It reports latent and sensed contrasts, their assignment accuracy and direction, sparse-event accuracy, and error from the target embedding's own probe.

Play runs three 250-decision episodes per control by default. Both controls start with the same checkpoint and initial posterior, keeping separate updates across their own three episodes. To run an individual episode, use the following command with a distinct output or resume path as needed.

```powershell
npm.cmd run worldmodel:play -- --spatial --step 0.01 --control curiosity
& $Python -m unittest worldmodel.test_worldmodel worldmodel.test_bayes worldmodel.test_development worldmodel.test_spatial
```

Start an independent repeat in a new Stage 1 directory. The original runs and checkpoints stay available. `summary.json` links the primary artifacts. Each play directory contains motor replay, the importable paper `experiment.json`, actual `projected.json`, and `spatial-replay.json` with evidence keyframes and the exact parameters for regenerating ordered candidate paths. `python -m worldmodel.spatial_report --episode DIR --stride 1` regenerates a memory frame for each decision. Playback uses the public tactile record. The playground can import and continue the material experiment.

## First CPU run

The fine-resolution corpus contains 20,000 decisions and 436,254 motor commands. It includes 578 successful grips, 527 sustained grips and 159 snap-bearing manipulation bouts. The spatial token cache records 447,720 tokens with at most 704 occupied cells across both memory contexts.

On the 48 mapped stationary queries, sensory MSE was **0.1800** with real spatial queries, **0.2049** with empty queries at fixed recurrent state, and **0.0686** for the kernel reference. Coverage rose from zero to 36 targets after mapping. The neural error changed little between the early and mapped histories overall. At the eight fold-revision sites, the old evidence cleared in every case, while the intact JEPA's predicted contact change was near zero against a full observed loss of contact.

The latent predictor correctly assigned the two outcomes for all 12 edge, contact, and landmark pairs in each family. It reversed the assignment for the 12 snap pairs. Sensory-space assignments and error magnitudes are reported separately, since the probe can project away other latent error. The results show sensitivity to some spatial evidence and substantial room for improvement in predicting tactile consequences.

All 1,500 play decisions completed. Curiosity revisited feature locations more often than matched random selection, while producing fewer contact decisions and fewer successful grips. Neither control sustained a grip. These short CPU runs are descriptive.
