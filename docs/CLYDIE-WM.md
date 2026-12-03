# Clydie-WM v0.1

See the [v0.3 developmental study](CLYDIE-WM-DEVELOPMENT.md) for the perceptual and motor interventions.

See the [v0.2 inquiry experiments](CLYDIE-WM-INQUIRY.md) for Bayesian information gain, learning progress and habituation.

Clydie-WM is a small recurrent world model that starts with random weights and learns to predict the tactile consequences of its own actions. It uses the same paper, hand, validator and recorder as the playground and [language-model Clydie](CLYDIE.md). Its exploration criterion is disagreement between trained predictors. The experiment asks whether interaction alone yields predictions useful for exploring paper. [Origami Lab principles](PRINCIPLES.md)

## Install on Windows ARM64

Install Node.js 24 or newer and the ARM64 build of Python 3.12. With that Python first on your path, run the following from the repository root in PowerShell. Using the virtual environment by absolute path also works on systems that block activation scripts.

```powershell
node -p "process.arch"
python -c "import platform,sysconfig; print(platform.machine(), sysconfig.get_platform()); assert sysconfig.get_platform() == 'win-arm64'"
npm.cmd ci
python -m venv .venv
$Python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $Python -m pip install --upgrade pip
& $Python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"
& $Python -m pip install "numpy>=1.26,<3"
$env:WORLDMODEL_PYTHON = $Python
```

The official PyTorch CPU index provides a `cp312-win_arm64` wheel for this version. The first check should print `arm64` for native Node. Verify that the interpreter targets ARM64, that the loaded PyTorch extension is ARM64, and that a CPU operation runs.

```powershell
& $Python -c "import pathlib,struct,sysconfig,torch; d=pathlib.Path(torch._C.__file__).read_bytes(); offset=struct.unpack_from('<I',d,60)[0]; machine=struct.unpack_from('<H',d,offset+4)[0]; print(sysconfig.get_platform(), torch.__version__, hex(machine), torch.ones(2).sum().item()); assert sysconfig.get_platform()=='win-arm64' and machine==0xaa64 and torch.version.cuda is None"
```

If native installation is unavailable, use an ARM64 Linux distribution under WSL 2. Install Python 3.12 with venv support and Node.js 24 or newer inside WSL. Run from a Linux checkout, using Linux executables throughout.

```sh
uname -m
npm ci
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r worldmodel/requirements.txt
python -c "import platform, torch; print(platform.machine(), torch.__version__, torch.ones(2).sum().item()); assert platform.machine() == 'aarch64' and torch.version.cuda is None"
```

## Run the CPU smoke test

```powershell
npm.cmd run worldmodel:smoke
& $Python -m unittest worldmodel.test_worldmodel
```

The smoke test collects 240 transitions with seed 17, trains the model for two epochs, fits five bootstrap heads and runs the five behavioral controls. It then starts and resumes continual play, checks restored counts and replay, and writes a held-out evaluation plus an example research export. It creates a fresh `runs/worldmodel/smoke-*` directory. The training log and `model.json` report measured transitions per second, latent standard deviations, covariance spectrum, effective rank, gradient norms, parameter count and checkpoint size. Use `--python PATH` or `WORLDMODEL_PYTHON` to select the Python interpreter for any Node command that launches a learner. Under WSL, use `npm` and the virtual environment's `python`.

## Collect, train and explore

```powershell
npm.cmd run worldmodel:collect -- --episodes 200 --decisions 100 --seed 17
& $Python -m worldmodel.train --device cpu --epochs 20
npm.cmd run worldmodel:play -- --seed 17 --max-decisions 250
npm.cmd run worldmodel:play -- --seed 18 --continual
npm.cmd run worldmodel:play -- --continual
npm.cmd run worldmodel:compare -- --seeds 17,18,19 --decisions 100
& $Python -m worldmodel.evaluate --continual runs/worldmodel/continual.pt --behavior-root runs/worldmodel/compare --behavior-root runs/worldmodel/play
```

- **Collect.** The default babbling policy interleaves local moves, revisits to felt locations, trace and drag bouts, occasional whole-workspace destinations in `[-1,2]`, and other hand actions. `--policy random` uses the existing seeded Clydie controller, whose positioned choices sample inside the original unit interval. Collection starts every episode with fresh blank paper and independently verifies replay. `dataset.json` records its schema, sensory and engine versions, source revision when available, seeds, policy, host budgets and whole-episode split IDs. The default split is 80/10/10 with at least one episode in each split. Full replay records go into a sibling `host-*` directory. Use a new `--output DIR` for each collection.
- **Train.** The FP32 model uses a sample encoder and a GRU over ordered tactile readings and their events, a 64-dimensional sensory embedding, a 128-dimensional recurrent state and a residual predictor. Proprioception and the previous motor choice enter the recurrent state separately from the sensory target. AdamW trains on contiguous 16-decision windows with up to eight earlier decisions for burn-in, masking missing observations, padding, and burn-in losses. Gradients flow through the predicted and target embeddings. SIGReg uses the published Epps–Pulley statistic with random projections and 17 quadrature knots. The default 128 projections reduce CPU cost. Pass `--sigreg-projections 1024` for the upstream count. Dimensions, window length, batch size, threads, seed, learning rate and ensemble fitting are configurable with `--help`. The default checkpoint is `runs/worldmodel/model.pt`.
- **Explore.** The host keeps one Python process open over versioned JSON Lines. For each decision it sends the ordered projected samples, the motor positions and hand mode from the preceding action. At reset the hand has observed nothing. Failed grips, resistance and rejected operations remain tactile experience. A malformed or unexecuted request adds no transition. A budget-interrupted move delivers its executed prefix and is excluded from prediction training. The host records full paths for replay within existing trajectory limits.
- **Select.** Five independently initialized predictors train on different bootstrap draws of whole training episodes in a shared, frozen latent space. Play ranks 64 one-step candidate commands in a batch and selects one. The default selects a random candidate on 15% of decisions. Candidates use motor state and felt locations. Disagreement is a measure of how much the predictors differ. Candidate scores, the selected index, prediction errors and recurrent states are recorded for inspection.
- **Resume.** Continual play trains only the prediction heads. A bounded 50,000-transition replay store keeps historical features and new experience. After every 32 executed decisions it performs eight updates per head by default. The checkpoint includes the frozen representation, predictors, optimizer state, replay entries and RNG state. On the next run, weights and replay resume from `runs/worldmodel/continual.pt` while hand memory resets for the new episode. The original RNG stream resumes even if a different seed is supplied. Use `--fresh-start` to begin from the frozen training checkpoint with a new seed and empty online replay, or set `--resume FILE` to keep a separate continual run. Settings that affect a run must match on resume. Use `--initial FILE` to begin tactile play from an existing canonical experiment.

The code adapts the joint-embedding training objective and SIGReg from the official LeWorldModel implementation by Maes, Le Lidec, Scieur, LeCun and Balestriero. The ensemble is inspired by Plan2Explore. [LeWorldModel source](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) · [MIT license](../worldmodel/LeWorldModel-LICENSE.txt)

## Replay and continue in the playground

Every play directory contains `episode.json` with the host record, `experiment.json` with canonical material history, and `worldmodel.json` with model and action-selection logs. To replay independently of Python or model weights, pass the printed play directory to the replay command.

```powershell
npm.cmd run worldmodel:replay -- runs/worldmodel/play/curiosity-17-EXAMPLE
npm.cmd run dev
```

Use **Import** in the playground to open that directory's `experiment.json`. The playground replays the material history and puts you on the same sheet. Manipulate it as usual and use **Export experiment** to save your continuation.

Adding `--research` to the replay command generates a separate `research.json`. Each row joins the recurrent state after a decision to the verified material state and the hand position at that point. Fields include active fold depth, retained creases, turnover orientation, local layer count, exposed material point and face, and distance to the nearest visible facet boundary. These labels are available only from offline host replay. They can support subsequent linear-probe studies, using episode splits and held-out evaluation.

## Read the evaluation

`worldmodel:compare` runs legacy random, babbling, an untrained model with disagreement selection, a trained model with random candidate selection, and a trained model with disagreement selection on matched episode seeds and budgets. `worldmodel.evaluate` reports contact diversity, occupied workspace cells, repetitions, grip and fold attempts, validation outcomes, snap acquisitions, marks and distinct projected event sequences from those runs. `--behavior-root` may be repeated to include additional sessions.

Predictive evaluation uses the recorded test episodes. History ablation resets the recurrent state for each decision and removes the previous action while retaining the current sensation, hand state and proposed action. Action shuffling swaps different destinations between similar starting positions with the same motor type and hand mode. The report gives both scores on the matched subset. Parameterless actions have no destination to shuffle.

Linear sensory probes fit on validation target embeddings and stay fixed across test predictions, including comparisons of frozen and continual heads. The untrained model has its own probe because its coordinates differ. Compare probe error with the validation sensory-mean baseline. Continual logs also support first-to-last comparisons of approximate repeated motor contexts, and before-and-after disagreement on selected contexts when an update occurs. These quantities vary with context and sample size. Low latent loss, low disagreement and visually interesting folds are insufficient evidence of learned geometry.
