# Clydie-WM v0.3 — Sensorimotor development

See the [Stage 1 spatial JEPA](CLYDIE-SPATIAL-STAGE1.md) for the spatial-memory experiment.

The experiment crosses two perceptual curricula with two ways of proposing actions. P0 learns from the original corpus and P1 learns from developmental babbling. M0 uses the original primitive generator and M1 uses that generator alongside a frozen, separately trained motor repertoire. Each matched seed uses one motor checkpoint across both M1 cells. The original tactile engine, recurrent JEPA architecture and curiosity formulas are reused. [Setup and v0.1 workflow](CLYDIE-WM.md) · [Bayesian inquiry in v0.2](CLYDIE-WM-INQUIRY.md)

## Audit, collect and train

Run these PowerShell commands from the repository root after setting up CPU Python as in the v0.1 guide. Set `WORLDMODEL_PYTHON` to the same interpreter for the npm commands. Under WSL, use `python` and `npm`.

```powershell
npm.cmd run worldmodel:audit-corpus -- --dataset runs/worldmodel/dataset/dataset.json --output runs/worldmodel/original-census.json
npm.cmd run worldmodel:collect -- --policy developmental-babbling --episodes 30 --decisions 100 --seed 7043 --output runs/worldmodel/development-pilot
npm.cmd run worldmodel:audit-corpus -- --dataset runs/worldmodel/development-pilot/dataset.json
npm.cmd run worldmodel:collect -- --policy developmental-babbling --episodes 200 --decisions 100 --seed 17 --output runs/worldmodel/developmental-dataset
npm.cmd run worldmodel:audit-corpus -- --dataset runs/worldmodel/developmental-dataset/dataset.json
npm.cmd run worldmodel:collect -- --policy diagnostic --episodes 30 --decisions 46 --seed 9157 --output runs/worldmodel/development-diagnostic
```

The first half of each developmental episode uses the original babbling policy. The second half uses bounded, variable-length bouts guided by recently felt features and changes in contact or proximity. The policy remembers previously sensed locations and occasionally revisits them. It uses fine, local, intermediate and broad moves. Grips generally lead to several movements, including excursions and reversals. A snap can lead to further motion, loss, reacquisition or release. All completed decisions are retained, including failures. With the original seed and budgets, the collector produces matching whole-episode partitions. The collector writes a fingerprinted `guided-ranges.json` sidecar to locate the guided training targets and `collection.json` to record source provenance.

The separate diagnostic corpus runs reproducible tactile trajectories through the same host. Diagnostic episode IDs are divided into probe calibration and final evaluation. Those observations are excluded from JEPA training, imitation, Bayesian initialization and model selection. The diagnostic program uses the known blank-sheet coordinates to expose otherwise rare tactile events.

The census compares canonical host feedback, projected readings, and actual float32 sample tokens. For the original corpus it found **60,993** host endpoint readings and the same number of projected and encoded samples. At 400 pixels per paper unit, the tracing warmth band reaches **0.03 units** inward from an exposed feature. The host interpolates moves into commands at most **0.125 units** apart. Inside each active move the engine steps at most **0.005 units** apart, but records scalar proximity and landmark intensity at the command endpoint. Ordered discrete events can survive intermediate sampling, up to the existing projection cap, while their raw event coordinates are omitted. An offline estimate gives about 1.17 million active internal samples for 50,876 logged active-move endpoints in D0. In the regression crossing from x = −0.08 to x = 0.04, the coarse command records an intermediate edge event and endpoint proximity zero. Splitting the same path into finer commands exposes three positive scalar readings. The encoder preserves those projected scalars in order and uses the existing final proprioceptive state.

To train a motor repertoire alone, run the following command after collection. The learner gets the normal public observations and executed actions in chronological order. The sidecar selects which action targets contribute to loss. Routine identity and the sidecar are absent from model inputs at inference. The separate motor GRUs predict a categorical command and a conditional four-component destination distribution. Validation selects the imitation checkpoint by likelihood. The report includes held-out action accuracy, the majority-label prevalence, per-action recall and destination likelihood.

```powershell
& $Python -m worldmodel.train_motor --dataset runs/worldmodel/developmental-dataset/dataset.json --output runs/worldmodel/motor.pt --seed 17
```

## Run the factorial experiment

For a small end-to-end run, collect ten episodes of 24 decisions with the same seed into `runs/worldmodel/small-original` using `--policy babbling`, and `runs/worldmodel/small-guided` using `--policy developmental-babbling`. Use the separate diagnostic corpus created above.

```powershell
npm.cmd run worldmodel:compare-development -- --seeds 17 --episodes 2 --decisions 20 --epochs 2 --head-epochs 3 --motor-epochs 3 --motor-eval-episodes 1 --original runs/worldmodel/small-original/dataset.json --guided runs/worldmodel/small-guided/dataset.json --output runs/worldmodel/development-smoke
& $Python -m unittest worldmodel.test_worldmodel worldmodel.test_bayes worldmodel.test_development
```

With the original matched 200-episode corpus and the full developmental corpus, the default comparison uses 11 episodes of 250 primitive decisions per lifetime, crossed with habituated information gain and random selection.

```powershell
npm.cmd run worldmodel:compare-development -- --seeds 17,18,19 --episodes 11 --decisions 250 --output runs/worldmodel/development-17-19
npm.cmd run worldmodel:compare-development -- --resume runs/worldmodel/development-17-19
npm.cmd run worldmodel:compare-development -- --resume runs/worldmodel/development-17-19 --lifetime P1M1-curiosity-17
& $Python -m worldmodel.evaluate_development --manifest runs/worldmodel/development-17-19/manifest.json
```

The runner trains P0 and P1 with the same initialization seed, JEPA configuration, optimization budget and final-epoch selection per block. It fits a separate ensemble and Bayesian initialization on each model's own corpus. It also trains one motor checkpoint per block. Use `--assets DIR` to reuse a directory prepared by `python -m worldmodel.prepare_development`. Use `--original`, `--guided` and `--diagnostic` to point to previously collected data. The original v0.2 checkpoints are separate inputs and research anchors.

On a free decision M1 offers 32 primitive and 32 learned actions by default. Each is scored with the selected v0.2 mechanism. A selected learned action can commit up to four primitives total. Each continuation receives the actual preceding tactile observations and passes through the ordinary host. The same learner updates once on each completed action. Gesture endings and host budgets end a bout. `--max-bout 1` isolates learned proposals without commitment. `--mechanism` selects another v0.2 score, and `--continual` enables the gradient updates when used with disagreement. Changing those options creates a new experiment with fresh lifetimes.

Each play directory contains canonical motor replay, an importable `experiment.json`, and `projected.json` for the public observations attached to each primitive decision, including learned continuations. The runner keeps detailed candidate logs for the first and final episodes by default. The manifest records corpus and checkpoint hashes, seeds, exposure and episode boundaries. `--episodes-this-run N` pauses each selected lifetime at an episode boundary. Resume starts from the last committed immutable checkpoint and recreates any interrupted episode. `--jobs` controls parallel lifetimes and `--threads` controls learner threads.

## Interpret the comparison

The evaluator reports matched cell means, simple effects, main effects and interactions separately for random selection and habituated inquiry. It uses lifetimes as the comparison units. Alongside decision counts it reports movement path length, relocation distance, the fraction of free decisions, and behavior by proposal source. Contact is counted once per decision. Sustained manipulation means at least three moves within one uninterrupted grip. Multiple acquisitions during one grip also appear as a single snap-bearing bout.

Diagnostic probes fit on common calibration experiences for both representations. They recover current tactile state from recurrent representations and predict shared sensory targets from action-conditioned outputs. The report includes a matched action shuffle, history ablation, a constant-mean baseline, and precision, recall and positive-example MSE for sparse events. Final pre/post predictor comparisons use those common physical experiences and calibrated sensory coordinates. Latent MSE curves apply within a single learned representation. Predictability on the constructed sequences can reflect regularities of the diagnostic schedule.

The first Linux CPU experiment used three matched seeds with 66,000 factorial decisions and 2,250 separate motor-only decisions. The guided corpus supplied 397 successful grips and 356 sustained grips, compared with 107 and 56 in D0. Guided pretraining reduced average action-conditioned diagnostic sensory MSE from about 0.0100 to 0.0060 across the three seeds. The developmental repertoire had zero successful grips in isolated play, and its 79.9% held-out action accuracy equaled the prevalence of the most frequent action. Under random selection, adding it reduced contact from 30.36% to 18.42%, with fewer sustained grips. All four habituated-curiosity cells ended with zero sustained grips.
