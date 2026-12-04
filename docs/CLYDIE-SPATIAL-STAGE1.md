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

## Sensory grounding revision

A small, shared linear decoder reads the 64-dimensional tactile embedding. It receives either the encoded experience or the predicted embedding. The training loss is JEPA mean squared error plus 0.1 times SIGReg and 0.25 times each of the two grounding losses. The observed-embedding loss teaches the encoder to preserve individual sensory distinctions. The predicted-embedding loss teaches the predictor to put those distinctions in the same coordinates. Both backpropagate through the latent representation. Only tactile tokens enter the target encoder, and only the resulting latent enters the decoder.

The decoder learns endpoint contact and contact type, proximity, landmark intensity, contact anywhere along the observed sequence, and peak proximity and landmark intensity. It also reads final snap state and any recorded snap, grip, or resistance event. An active, continuous move with at least two readings contributes last-minus-first proximity, plus separate indicators for any observed increase and decrease between adjacent samples. An observed turn can set both indicators. A relocation or a one-sample move provides endpoint evidence. Grip negatives are applicable on acquisition attempts. An event omission masks any affected negative target unless a retained positive establishes the event.

The grouped loss averages the applicable channels within each sensory group, then averages the applicable groups. Binary channels use cross-entropy with logits. Continuous channels use squared error. Training-split prevalence sets positive weights to the square root of the negative-to-positive ratio, bounded to [1, 8]. A channel with zero observed positives uses weight one. The per-channel denominator is the total applicable weight. Evaluation uses unweighted MSE and a threshold of 0.5 for binary precision and recall. Undefined precision and recall are recorded as null.

The revision first audits the original checkpoint using separate linear probes fit on actual embeddings and genuine JEPA predictions from the same diagnostic calibration encounters. It also fits a matched probe on the frozen Bayesian predictions. Each probe stays fixed across the held-out cases and all memory interventions. The revised diagnostic additionally applies the trained decoder to the experienced, JEPA-predicted, and Bayesian-predicted embeddings. The latent contrast ratio is computed for each pair with a nonzero actual contrast. It is averaged within each family. The secondary developmental test evaluates rarer manipulation targets on the existing test episodes using probes fit only on the existing developmental validation episodes.

### Reproduce the revision on CPU

Run from the repository root with the Python executable from the CPU setup. Start with the existing Stage 1 corpus, prefix cache, checkpoints, and diagnostic recordings. Use a fresh revision output directory for each reproduction.

```powershell
$Stage = "runs/worldmodel/spatial-stage1"
$Revision = "runs/worldmodel/spatial-stage1-revision-repeat"
$Corpus = "$Stage/collection/dataset.json"
$Cache = "$Stage/spatial-prefix-cache.pt"
$Prefixes = "$Stage/diagnostic/forecast-input.json"
$Cases = "$Stage/diagnostic/cases.json"

& $Python -m worldmodel.evaluate_spatial --model "$Stage/spatial-model.pt" --bayes "$Stage/spatial-bayes.pt" --forecast-input $Prefixes --forecast-output "$Revision/baseline-forecasts.json"
& $Python -m worldmodel.evaluate_spatial --model "$Stage/spatial-model.pt" --bayes "$Stage/spatial-bayes.pt" --forecast-input $Prefixes --sealed "$Revision/baseline-forecasts.json" --cases $Cases --output "$Revision/baseline-audit.json"
& $Python -m worldmodel.evaluate_spatial_corpus --model "$Stage/spatial-model.pt" --bayes "$Stage/spatial-bayes.pt" --dataset $Corpus --prefix-cache $Cache --output "$Revision/baseline-corpus.json"
& $Python -m worldmodel.train_spatial --grounding --dataset $Corpus --prefix-cache $Cache --output $Revision --epochs 20 --seed 17 --step 0.01
& $Python -m worldmodel.evaluate_spatial --model "$Revision/spatial-model.pt" --bayes "$Revision/spatial-bayes.pt" --forecast-input $Prefixes --forecast-output "$Revision/revised-forecasts.json"
& $Python -m worldmodel.evaluate_spatial --model "$Revision/spatial-model.pt" --bayes "$Revision/spatial-bayes.pt" --forecast-input $Prefixes --sealed "$Revision/revised-forecasts.json" --cases $Cases --output "$Revision/revised-evaluation.json"
& $Python -m worldmodel.evaluate_spatial_corpus --model "$Revision/spatial-model.pt" --bayes "$Revision/spatial-bayes.pt" --dataset $Corpus --prefix-cache $Cache --output "$Revision/revised-corpus.json"
& $Python -m worldmodel.spatial_revision_report --stage $Stage --revision $Revision
& $Python -m unittest worldmodel.test_spatial worldmodel.test_spatial_sensory
```

`training.json` records each loss, validation sensory metrics, the covariance spectrum, and the first-batch gradient norms of each weighted term at epochs 1, 5, 10, 15, and 20. `spatial-model.pt` includes the shared decoder and five newly initialized ensemble heads. `spatial-bayes.pt` contains the frozen initialization used for the comparison, with the same Bayesian feature construction and posterior rules. The forecast process reads the recorded prefixes and candidate actions. The evaluation process opens the held-out outcomes, verifies the forecasts against the same replayed requests, and scores both predictors. This workflow ends with the diagnostic and developmental evaluations.

### Revision results

The run reused the 20,000-decision corpus and its causal prefix cache. The original episode partitions supplied 16,000 training, 2,000 validation, and 2,000 test decisions. One seed-17 checkpoint trained for 20 epochs at a median of about 1,410 training decisions per second. The observed and predicted grounding losses fell from 0.409 and 0.392 to 0.130 and 0.153 on validation. At epoch 20, the first-batch weighted grounding gradient norms were 0.047 in the target encoder and 0.036 in the predictor, alongside JEPA contributions of 0.064 and 0.106. Validation effective rank rose from 1.60 to 2.26.

**Representation and prediction.** The original actual-embedding probe gave a misleading estimate of predictive competence. On the 48 mapped stationary encounters, the original JEPA scored 0.1800 MSE with the actual-embedding probe and 0.0334 when the probe was fit on predictions. The frozen original Bayesian predictor scored 4.0621 and 0.0174 with the respective probes. The revision reduced MSE for the actual-embedding probe from 0.0081 to 0.0042, largely through the boundary landmarks. On the developmental test, the corresponding probe recovered signed proximity change more accurately, with MSE falling from 0.0190 to 0.0115. The shared decoder's performance on stationary encounters lagged the separately calibrated probes, even when fed actual embeddings.

| Mapped locations | Original JEPA matched probe | Revised JEPA matched probe | Original Bayesian matched probe | Revised Bayesian matched probe | Revised JEPA shared decoder | Revised Bayesian shared decoder | Kernel |
|---|---:|---:|---:|---:|---:|---:|---:|
| All, 48 | 0.0334 | 0.0255 | 0.01741 | 0.01735 | 0.0930 | 0.1316 | 0.0686 |
| Previously visited, 12 | 0.0112 | 0.0057 | 0.0052 | 0.0055 | 0.0385 | 0.0687 | 0.0000 |
| Nearby unvisited, 12 | 0.0117 | 0.0134 | 0.0036 | 0.0042 | 0.0281 | 0.0575 | 0.0156 |
| Distant unvisited, 12 | 0.0417 | 0.0405 | 0.0443 | 0.0426 | 0.0723 | 0.1115 | 0.0569 |
| Boundary landmarks, 12 | 0.0688 | 0.0422 | 0.0166 | 0.0171 | 0.2331 | 0.2888 | 0.2019 |

**Spatial knowledge.** The kernel was exact at the previously visited sites. With nearby evidence or at distant sites where the kernel fell back to the calibration mean, both revised matched probes beat it. The revised matched JEPA probe scored 0.0255 with genuine memory, 0.2208 with empty queries, and 0.2378 with misregistered queries at fixed recurrent state. The trained decoder benefited on endpoint contact at visited and nearby sites, where contact MSE fell from 0.0786 and 0.0811 with empty queries to 0.0005 and 0.0004 with genuine queries. Its aggregate mapped MSE increased from 0.0834 to 0.0930 with genuine queries. All eight fold cases cleared old evidence. The true contact change was −1.00 on average, the original matched JEPA probe predicted +0.13, and the revised matched probe predicted −0.23. The trained decoder predicted changes of −0.47 from JEPA and −0.39 from the frozen Bayesian predictor.

| Counterfactual family | Original JEPA magnitude ratio | Revised JEPA magnitude ratio | Original JEPA latent assignment | Revised JEPA latent assignment |
|---|---:|---:|---:|---:|
| Edge | 0.220 | 1.123 | 12/12 | 0/12 |
| Contact | 0.118 | 0.111 | 12/12 | 12/12 |
| Landmark | 0.133 | 0.650 | 12/12 | 12/12 |
| Snap | 0.081 | 0.280 | 0/12 | 0/12 |

**Manipulation.** The revised JEPA continued to reverse the raw latent snap assignment, even though both its prediction-calibrated probe and its shared decoder assigned all 12 snap pairs correctly in sensory space. The frozen Bayesian predictor's matched probe also assigned all 12 correctly, while its shared decoder reversed all 12. Across the 2,000 developmental test decisions, the revised JEPA shared decoder recalled only 1 of 19 snap acquisitions and the Bayesian shared decoder recalled zero. Grip acquisition was stronger. On 184 acquisition attempts, the revised shared decoder gave JEPA 0.98 precision and 0.88 recall and gave Bayesian predictions 0.84 precision and 0.84 recall. With matched probes, grip-acquisition MSE fell from 0.0885 to 0.0592 for JEPA and from 0.0915 to 0.0525 for Bayesian predictions. The revised Bayesian matched probe's resistance recall stayed at 0.65.

The revision improved several tactile distinctions and the recoverability of stationary and counterfactual information. Reliable shared decoding across conditions and accurate snap anticipation remained unresolved. The experiment ended with the frozen diagnostics.
