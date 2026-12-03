# Clydie-WM v0.2 — From uncertainty to inquiry

See the [v0.3 developmental study](CLYDIE-WM-DEVELOPMENT.md) for the perceptual and motor interventions.

Clydie-WM v0.2 compares three Bayesian curiosity scores with the original ensemble disagreement. The Bayesian head uses the frozen sensory encoder and recurrent state from the v0.1 JEPA checkpoint. Every controller uses the existing tactile hand, sensor projection and validator. The curiosity controls use the same candidate generator and a 15% random-exploration probability. [Clydie-WM setup and v0.1 workflow](CLYDIE-WM.md)

## Initialize and try a short run

Use the repository-root PowerShell commands from the v0.1 guide to install native ARM64 Python and CPU PyTorch. The WSL setup uses the same arguments through `python` and `npm`. Start from the original trained checkpoint and its matching corpus.

```powershell
& $Python -m worldmodel.bayes_init
npm.cmd run worldmodel:compare-curiosity -- --seeds 17 --episodes 2 --decisions 20 --detailed-episodes 1
& $Python -m unittest worldmodel.test_worldmodel worldmodel.test_bayes
```

The initializer fingerprints the JEPA checkpoint and corpus. It reconstructs each training episode in chronological order from a fresh recurrent state, then fits feature normalization, precision, sufficient statistics and the reference second moment on training transitions. It estimates a single observation-noise variance from validation residuals. `bayes.pt` holds the frozen random feature map and initial posterior alongside a JSON report with conditioning diagnostics. Use `--model`, `--dataset` and `--output` if your v0.1 files are stored elsewhere. The defaults point to `runs/worldmodel/model.pt`, `runs/worldmodel/dataset/dataset.json` and `runs/worldmodel/bayes.pt`.

## Play with one controller

```powershell
npm.cmd run worldmodel:play -- --curiosity-score information-gain
npm.cmd run worldmodel:play -- --curiosity-score learning-progress
npm.cmd run worldmodel:play -- --curiosity-score habituated-information-gain
npm.cmd run worldmodel:play -- --curiosity-score information-gain --control random
```

| Score | Action ranking |
| --- | --- |
| `disagreement` | Ensemble spread. This is the default, with `--continual` enabling the original gradient updates. |
| `information-gain` | Half the natural log of one plus predictive leverage, per latent output coordinate. |
| `learning-progress` | Expected reduction in integrated epistemic variance over the fixed training reference distribution. |
| `habituated-information-gain` | Information gain divided by one plus familiarity count, raised to the habituation exponent. |

The Bayesian controls update a 128-feature float64 posterior after every completed choice, using the feature vector captured before the action. Completed tactile failures count as evidence. A partial action, malformed command or host failure contributes no evidence. Each complete choice contributes one rank-one precision update and one update to the target statistics. The inverse is periodically checked against the precision matrix. Learning progress is an analytic variance-reduction estimate. Reference coverage reflects the original training corpus, so an impoverished corpus can assign little value to unfamiliar paper regimes. Held-out predictive changes are measured separately.

Familiarity uses only the current hand position and mode, the latest projected reading and the chosen command and destination. Position bins default to 0.25 paper units and intensity bins to 0.1. A new encounter begins with a distinct no-reading context. Every complete action increments one context count, including failures. Returning to a context discounts its score without removing any candidates. Recurrent states and familiarity reset at episode boundaries. The posterior persists.

A standalone Bayesian run saves to `runs/worldmodel/<score>-<seed>-<control>.pt` after the episode. Repeat the command to continue the same learning lifetime on a fresh sheet. `--resume FILE` chooses a different mutable lifetime file. `--fresh-start` starts from the immutable initialization and replaces that lifetime file when the episode finishes. Replay and browser import still use `episode.json` and `experiment.json`. Use the separate `--bayes FILE` option for the immutable initialization. `--log-mode compact` keeps the selected candidate, scores before and after updating on the same feature vector, familiarity, distances from the preceding visit to the context, and a candidate-destination histogram. Full logs also keep all candidates and recurrent states for research replay.

## Run and resume the comparison

```powershell
npm.cmd run worldmodel:compare-curiosity -- --seeds 17,18,19 --episodes 11 --decisions 250 --output runs/worldmodel/inquiry-17-19
npm.cmd run worldmodel:compare-curiosity -- --resume runs/worldmodel/inquiry-17-19
npm.cmd run worldmodel:compare-curiosity -- --resume runs/worldmodel/inquiry-17-19 --lifetime habituated-information-gain-17
& $Python -m worldmodel.evaluate_curiosity --manifest runs/worldmodel/inquiry-17-19/manifest.json
```

The eight controls are legacy random, sensorimotor babbling, frozen and continual ensemble disagreement, Bayesian random selection, and the three Bayesian curiosity scores. Each seed and policy has its own chronology, RNG state and checkpoint series. Comparison starts all four Bayesian lifetimes from the same immutable initialization. By default the first and final episodes retain detailed logs, and the others use compact logs. Use `--detailed-episodes 1,5,11` to choose the retained detail, or pass an empty value for compact logging throughout. `--jobs` runs independent lifetimes in parallel and `--threads` controls learner CPU threads. The report includes host decision throughput measured within episodes.

The manifest lists chronological episode paths, decision and experience counts, motor-limit endings, elapsed time, checkpoint fingerprints and configuration. Use `--episodes-this-run N` to pause each selected lifetime at an episode boundary. A resume reads only the immutable checkpoint referenced by the latest committed manifest entry. If interrupted during an episode, the comparison restarts that episode from its previous committed checkpoint and RNG state. A process killed forcibly may leave a `.lock` file. Its contents identify the process ID. Confirm that the process has exited before removing that file to resume. To reset one lifetime while preserving previous evidence, run a new comparison output directory with the same configuration and `--lifetime POLICY-SEED`.

## Read the evidence

`evaluation.json` reports a validation baseline before exploration and a fixed validation evaluation after each committed episode. The final test report is produced when all planned lifetimes complete. Fixed sensory probes fit on validation target embeddings, and common and rare sensory examples are classified by training frequency. A rare signature of contacts, outcomes and tactile events occurs in at most 1% of training decisions. The report includes leverage, uncertainty/error correlation and uncertainty-ranked error bins. Same-observation errors immediately after an update describe the update itself. The fixed validation and test curves measure transfer.

Behavior reports count a decision once for contact if any of its projected readings or events reports contact. They also keep the earlier reading totals, workspace coverage, repeated unsuccessful contexts, actions immediately following a successful grip, accepted material changes, snaps and marks. Intrinsic and random choices have separate counts and destination distributions. These measurements happen after play and are absent from the learner protocol.

The synthetic regression uses identical sensory consequences and changing pre-action features. Raw information gain prefers the same action in three successive decisions. With habituation, the second decision prefers the alternative. This verifies the scoring mechanism under controlled conditions.

The initial Linux CPU comparison used the existing 20,000-transition corpus and seeds 17–19. All 24 lifetimes completed 2,750 decisions each. Habituation reduced repeated unsuccessful decisions from 784 to 19 compared with raw information gain, with contact on about 1.8% of decisions in both policies. All three Bayesian curiosity variants completed zero fold attempts, and each ended with higher test latent and fixed-probe error than its initialization. Bayesian random selection contacted paper on 30.4% of decisions. These are descriptive results for the fixed representation, corpus and three seeds.
