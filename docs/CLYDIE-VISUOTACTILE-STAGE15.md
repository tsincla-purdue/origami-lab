# Clydie Stage 1.5 — Visuotactile JEPA

Stage 1.5 adds vision trained from scratch to the sensory-grounded tactile JEPA. It keeps the Stage 1 motor vocabulary, tactile target, spatial memory, grounding targets, and habituated Bayesian curiosity. The experiment asks whether current visual evidence helps anticipate touch at locations the hand has yet to sense. [Stage 1](CLYDIE-SPATIAL-STAGE1.md) · [CPU setup](CLYDIE-WM.md) · [Summary JSON](verification/clydie-stage15-summary.json)

## Retinal sensing and replay

The host camera covers motor coordinates from −1.0625 to 2.0625 on both axes, including a 0.0625-unit guard around the motor workspace. It produces four 64 × 64 grayscale exposures from the same scene. A domain-separated seeded stream draws one displacement from each quadrant of ±0.5 retinal pixels and shuffles the order. Offsets are in columns right and rows down. The renderer positions an 8 × 8 optical sampling grid inside each displaced receptor and resolves opacity at each sample before averaging.

The paper uses diffuse gray front and back pigments, a uniform background, and small ink marks attached to material. The sensor shows visible paper silhouettes and changes of visible pigment. Nearer paper covers lower surfaces and marks. Coplanar same-pigment facets blend at their seams. The flat appearance model has no crease relief, cast shadows, or out-of-plane drag animation. An accepted, unambiguous gesture preview supplies the pose the host models during a moving grip. During an unresolved moving grip, the retinal observation is explicitly unavailable. The four planned offsets are still recorded. Initialization and completed decisions share capture boundaries between play and verified replay.

The sidecar has an episode index, whole-episode partitions, camera calibration, sampler seed, per-host log SHA-256, tactile dataset SHA-256 and retinal SHA-256. Each binary record is one availability byte, eight little-endian float32 offset components and 16,384 unsigned grayscale samples in exposure, row, column order. The original tactile schema and host logs stay in their existing formats. Replay verifies the host action path, public tactile readings and final canonical experiment. The projected readings are also compared to the corresponding tactile dataset. Centered-render comparisons and accepted material transitions are used to group evaluation results. The learner sees the receptor arrays, availability and camera proprioception. The high-resolution references and synthetic acuity labels stay in the evaluator.

The original Stage 1 corpus, host logs and checkpoints were absent from this checkout and upstream run artifacts. For the reported run, the published seed-17 collection was regenerated on unchanged Stage 1 code at merge revision `590164a`, and the original grounded tactile architecture was trained as a reference with the published settings. The reproduction yielded the reported 20,000 decisions, 436,254 motor commands, and 160/20/20 episode split. The records and hashes identify this regenerated corpus. Exact identity with the archived originals remains unverified.

## Architecture and causal checks

Two small convolutional layers operate on a fixed retinal grid. Every exposure goes through the same inverse offset registration. Their fused receptor samples preserve a 16 × 16 learned spatial field. A separate pooling path yields a 32-dimensional visual embedding. The existing 64-dimensional tactile embedding uses the tactile sequence alone. The 128-dimensional causal GRU integrates the visual embedding with the tactile context, prior action, motor proprioception and spatial memory. Candidate features read the current vision field at the hand, at a positioned destination, and at ordered path bins during continuously sensed motion. Tactile query semantics and memory invalidation follow Stage 1. Alternative actions share the sealed prefix, and their realized outcomes use matched retinal sampling offsets.

The tactile objective retains JEPA MSE, tactile SIGReg at 0.1, and both shared-decoder grounding losses at 0.25 each. A separate visual JEPA predicts the next scene embedding, with SIGReg at 0.1 and an overall visual weight of 0.25. An unavailable endpoint masks the visual prediction term for that transition. The tactile term still uses its observed outcome. The existing Bayesian feature fitting receives the integrated recurrent state and both ordered candidate queries. It fits to the frozen tactile target and updates only from completed motor experience in play.

## Results

The CPU pilot replayed 606 observations at about 583 observations per second. Packed storage was 9.95 MB. Pilot training processed about 585 decisions per second, with 0.011 seconds spent collating 200 decisions. The full sidecar contains 20,200 observations and occupies 331.6 MB. The two full replays produced byte-identical retinal records. There were 5,857 active-drag observations, of which 4,571 were unavailable. That leaves a substantial gap in visual coverage during manipulation.

One seed-17 visuotactile checkpoint trained for 20 epochs. Its median training rate was about 982 decisions per second on this CPU. On 2,000 held-out decisions, tactile latent MSE was 0.0285 and predicted tactile grounding loss was 0.0865. Vision had 1,484 eligible transitions. The visual predictor beat persistence on material transformations, with MSE 0.5990 versus 0.7722 across 23 transitions. On 1,438 optically unchanged transitions, persistence was stronger, with MSE 0.000029 versus 0.004795. The model compares both representations in the same frozen visual space.

### Retinal acuity

Across 80 optical edge and narrow-strip trials at several orientations and subpixel translations, localization MAE was 0.01475 retinal pixels for a single exposure or four identical exposures and 0.00450 for four displaced exposures. Reconstruction MSE against a 256 × 256 audit render fell from 0.0001068 to 0.0000068. The estimator knew the orientation and, for strips, the width.

The frozen learned spatial field supported lower probe localization error with jittered exposures. Across 256 held-out trials per feature class, edge MAE was 0.00865 versus 0.01411 pixels for a repeated single exposure, and strip MAE was 0.02509 versus 0.03858 pixels. The pooled embedding was much less useful for this probe. On 512 synthetic scenes, the embedding MSE between two independent jitter schedules of the same scene was 0.0000146, compared with 2.79 for different scenes.

### Tactile anticipation

An untouched location had no current local tactile evidence and no earlier active reading within 0.04 workspace units, including readings from before memory invalidation. All rows below had a current visual observation. Controlled probes were fit on separate diagnostic encounters. Developmental probes were fit on whole validation episodes and scored on whole test episodes.

| Untouched subset | Count | Visuotactile JEPA | Tactile JEPA | Visuotactile Bayes | Tactile Bayes | Tactile kernel |
|---|---:|---:|---:|---:|---:|---:|
| Controlled stationary, early | 40 | 0.01199 | 0.04809 | 0.03297 | 0.04966 | 0.04857 |
| Controlled stationary, mapped | 12 | 0.00805 | 0.04049 | 0.01587 | 0.04264 | 0.05694 |
| Held-out developmental | 114 | 0.00701 | 0.02622 | 0.01103 | 0.02760 | 0.02473 |

Values are calibrated tactile MSE. The shared decoder corroborated the JEPA gains on those subsets. For the 114 developmental probes, its MSE was 0.00856 versus 0.02833. With vision withheld or its field shifted relative to the motor frame, the same visuotactile JEPA's calibrated MSE rose to 0.04087 and 0.03898. With spatial tactile memory withheld it was 0.00693 for this specific untouched subset. The interventions alter the distribution seen by the checkpoint. The no-vision condition masks the whole visual history. The misregistered condition shifts only the locations where candidate actions read the visual field. The tactile-memory intervention removes its recurrent and candidate readouts while keeping the actual tactile observations.

### Counterfactuals, transformations and transfer

All four encounter families had 12 held-out action pairs. The visuotactile JEPA's shared tactile decoder assigned all 12 pairs correctly in each family. Its latent assignments were 9 edge, 12 contact, 12 landmark and 6 snap pairs. The frozen Bayesian shared decoder assigned 8, 12, 0 and 2 pairs respectively. Matched linear probes assigned all 12 in every family for both visuotactile predictors and both tactile reference predictors. Those probes capture discriminable signals, while shared-decoder and latent results show where the predictions remain weak.

The staged fold, unfold and flip tests all cleared obsolete tactile maps. The visuotactile JEPA shared decoder's mean contact-change error was 0.122 for folding, 0.462 for unfolding and 0.239 for flipping, compared with 0.544, 1.293 and 0.834 for its tactile reference. The calibrated JEPA probe predicted the wrong direction for unfolding and flipping. These readouts disagree about the model's ability to anticipate those transformations.

The transfer diagnostic changed the starting-square silhouette with independently rotated dog-ear folds and varied encounter histories. At nine strictly untouched transfer locations, the visuotactile JEPA shared decoder improved from 0.0509 to 0.0386 against the tactile checkpoint. Its calibrated MSE was 0.2509, compared with 0.7205 for the tactile checkpoint and 0.0692 for the kernel reference. The result supports improved anticipation in the controlled and developmental settings. Transfer to new silhouettes remains mixed.

## Reproduction on CPU

Use the project Node version and the Python executable from the [CPU setup](CLYDIE-WM.md). Start with the existing Stage 1 tactile dataset and canonical host record directory, and the grounded revision's frozen checkpoint and Bayesian initialization. Run from the repository root in PowerShell.

```powershell
$Stage1 = "runs/worldmodel/spatial-stage1"
$Reference = "runs/worldmodel/spatial-stage1-revision"
$Run = "runs/worldmodel/visuotactile-stage15"

./scripts/reproduce-visuotactile.ps1 -Dataset "$Stage1/collection/dataset.json" `
    -Reference "$Reference/spatial-model.pt" -ReferenceBayes "$Reference/spatial-bayes.pt" `
    -PrefixCache "$Stage1/spatial-prefix-cache.pt" -Output $Run -VerifyReplay -VerifyLivePlay
```

The host directory is auto-detected when the dataset has exactly one sibling `host-*` directory. Use `-HostDirectory` to supply its path explicitly. The prefix cache is optional and can be rebuilt from the original tactile corpus. The workflow runs the optical audit, benchmarks a stratified episode subset, captures the full sidecar, trains one checkpoint and evaluates sealed forecasts. The optional live check verifies 12 completed Bayesian updates and byte-for-byte replay of the captured retinal records.

If the original inputs are unavailable, reproduce the published Stage 1 collection and grounded reference in separate output directories and pass `-RegeneratedInputs` to the Stage 1.5 workflow. The published settings are in the [Stage 1 guide](CLYDIE-SPATIAL-STAGE1.md). The run directory contains `summary.json`, full training and diagnostic reports, the visuotactile and Bayesian checkpoints, and the replayable retinal data.
