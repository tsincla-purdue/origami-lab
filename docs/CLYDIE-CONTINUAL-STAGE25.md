# Clydie Stage 2.5 — Continual self-learning and developmental lifetime

Stage 2.5 connects self-directed experience to neural learning. The existing Stage 1.5 primitive candidate generator, habituated information-gain policy, and Bayesian posterior still choose each action. An adaptive temporal model and the frozen Stage 2 reference both forecast that selected action before the host executes it. Only the adaptive temporal transition and field correction receive gradient updates. The perceptual encoders, shared decoder, Stage 1.5 observer, and Bayesian feature construction keep their original weights. [Stage 1.5](CLYDIE-VISUOTACTILE-STAGE15.md) · [Stage 2](CLYDIE-TEMPORAL-STAGE2.md) · [Smoke summary](verification/clydie-stage25-smoke.json)

## Lifetime and replay

Every episode starts with fresh paper, a reset hand, empty local tactile memory, and reset episode familiarity. The two temporal beliefs start from the same frozen observation. The Bayesian posterior updates after each completed action, and the temporal weights stay fixed until the episode ends. Failed grips and rejected manipulations are valid experience. Interrupted motor decisions are recorded as partial and excluded from committed learning. Episodes with zero completed decisions still receive a ledger entry.

The host verifies the canonical motor replay and compares every projected tactile row and retinal record. The worker independently recomputes the frozen Stage 2 inputs and checks them against the live observer's outputs, causal tactile query, and motor context. Raw experience associates the public sequence, retinal schedule, selection mechanism, and curiosity score with its episode and lifetime decision indices. The learning cache contains the frozen tensors and public sensory masks. Evaluator scene signatures and transformation strata stay outside that cache.

The default schedule uses 250 decisions per episode, the original 32,768-command limit, seed 17, and eight AdamW steps after every four committed episodes. The learning rate is 0.0001 and the gradient norm is clipped to 5. Each optimizer step draws one episode from the recent interval and one older retained episode where available, plus two episodes from the original developmental training partition. Self-directed and developmental losses are computed separately and combined with equal weights. Each uses the Stage 2 actual-history, short-imagination, and complete-gap objective with the original normalization and class weights. A batch without a complete gap reports the missing contribution as null.

The active replay buffer holds at most 50,000 completed decisions by default and evicts whole episodes oldest-first. A retained cache is verified before its episode leaves the active buffer. The previous checkpoint generation retains its required replay files until the next successful publication. The lifetime counter includes all committed decisions. The runner never samples validation, test, or diagnostic episodes.

## Prediction and diagnostics

The paired prequential scores use forecasts formed before the corresponding outcome. The per-episode ledger keeps counts and paired sums for tactile and visual MSE, the shared tactile decoder, mode classification, grip and snap classification, and restored vision. The report groups results by contact, manipulation, optical change, and event. It also records revisits, tracing and grip continuation, snap follow-up, transformations, repeated failures, and selected information gain and familiarity. Behavior follows the Stage 1.5 Bayesian policy throughout.

The baseline diagnostic runs before the first adaptive update. Default subsequent milestones are 10,000, 50,000, and 100,000 completed decisions, evaluated at committed episode boundaries. The isolated copies score the original one-step and four-step retention cases, natural gaps, artificial blackouts, and belief revision. The independent transfer battery starts from oblique dog-ears and unfamiliar tracing histories. Both checkpoints seal their prospective alternative forecasts before those alternatives execute at milestone evaluations. Retrospective rollouts use the adaptive weights from before the autonomous episode and the same recorded actions for the frozen reference. Their report labels them as retrospective because the actions could have been selected in response to outcomes.

## Recovery and storage

An operating-system lock admits a single writer. The host records into a staging directory. The worker verifies the completed capture, performs any scheduled updates and diagnostics, writes and syncs the state file and experience files, and then publishes their hashes and the episode ledger in a single SQLite transaction. A crash before that transaction leaves the previous generation authoritative. Resume replays any abandoned episode from its committed starting state and preserves the exploration RNG and deterministic schedule for every committed episode. Mid-episode restoration is outside the checkpoint format.

The two most recent valid generations are recoverable. The state includes adaptive parameters, optimizer and posterior, random-number states, replay manifest, counters, diagnostic schedule and results, and input fingerprints. If the latest generation is corrupted, the runner checks the previous generation and reconciles its derived metric stream. Unpublished captures are moved to a bounded failure area on restart. The SQLite ledger is authoritative and `metrics.jsonl` is its append-oriented view.

The lifetime stores compressed projected records and retinal arrays for active replay. Selected episodes retain full canonical motor logs, packed retinal frames, the earlier temporal checkpoint, and paired prediction tensors. Selection defaults to the first episode, every fortieth, milestones, and abnormal host endings. Older detailed traces and diagnostic directories are pruned by their retention limits. The ledger keeps their summaries and fingerprints. Once an episode leaves both recoverable generations and has no retained trace, its exact raw observations and full prediction tensors cannot be recovered from the ledger.

The runner checks its configured storage limit and filesystem free space before starting an episode and before publication. It reserves up to 128 MiB of staging space for normal episodes and 256 MiB near diagnostic milestones. The default total limit is 4 GiB and the minimum free reserve is 1 GiB. Large permanent ledgers can eventually reach the total limit even with bounded replay. Use a fresh directory on your intended local filesystem. The example paths use home-directory storage.

Open `report.html` directly for a read-only view, or read `status.json` and `metrics.jsonl` while the runner is active. The report identifies committed counters and the current worker phase. Selected replay links open compressed records that can be extracted as ordinary JSON and retinal arrays.

## Smoke-test results

The default two-thread CPU run committed 1,000 decisions in four episodes, executed eight optimizer steps after the fourth episode, and reached 17,000 Bayesian observations including the 16,000-observation initialization. Two of the eight self-directed batches had no complete gap. The first update followed decision 1,000, so all 1,000 prospective paired predictions used identical weights. The independent diagnostic battery ran before collection and after the update.

| Diagnostic | Frozen Stage 2 | Adaptive after eight steps |
|---|---:|---:|
| Shared-decoder MSE at 114 untouched sites | 0.01111 | 0.01057 |
| Open-loop visual MSE on 16 changed natural gaps | 0.38985 | 0.38487 |
| Open-loop visual MSE on four changed artificial blackouts | 0.43579 | 0.36471 |
| Four-step retention latent assignment, 36 pairs | 0.50 | 0.50 |
| Four-step transfer latent direction, 12 pairs | 0.721 | 0.750 |

Persistence still had lower visual MSE on the changed blackouts at 0.29019. The transfer forecasts recovered only about 3.6% of the observed contrast magnitude. These are initial diagnostic movements after one update interval.

On the cloud worker with four CPUs of quota, the first three episodes averaged about 43 decisions per second including replay and publication. The eight-step update took 1.81 seconds. The Python worker peaked at 869 MB resident memory. The run occupied 179.5 MB, including 12.2 MB of active replay and 151.3 MB of diagnostic material. These measurements cover the cloud smoke test. The Ryzen 5 3600 benchmark awaits access to that machine.

The separate interruption test used five 24-decision episodes and a 72-decision replay limit. The worker exited after writing generation four and before publishing its transaction. After restart, both runs committed 120 decisions, eight optimizer steps, and the same three retained episodes. Motor choices, tactile and retinal records, forecast fingerprints, model tensors, optimizer state, Bayesian posterior, and RNG states matched exactly.

## Run the smoke test from PowerShell

Use PowerShell 7, Node 24, and the Python CPU environment from the [world-model setup](CLYDIE-WM.md). Use the existing Stage 1.5 and Stage 2 artifact directories or extract their verified archives. The Stage 2 perception cache belongs in the Stage 2 directory as `perception.pt`. The Stage 1.5 diagnostic directory must contain `cases.json` and its sibling retinal records.

```powershell
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$Python = if ($env:WORLDMODEL_PYTHON) { $env:WORLDMODEL_PYTHON } else { "python" }
$Npm = if ($env:OS -eq "Windows_NT") { "npm.cmd" } else { "npm" }
$Stage15 = "runs/worldmodel/stage15-inputs"
$Stage2 = "runs/worldmodel/stage2-inputs"
$Foundation = "$Stage15/model/visuotactile-model.pt"
$Bayes = "$Stage15/model/visuotactile-bayes.pt"
$Temporal = "$Stage2/model/temporal-model.pt"
$Cache = "$Stage2/perception.pt"
$Cases = "$Stage15/diagnostics"
$Smoke = "runs/worldmodel/stage25-smoke"

& $Npm ci
& $Npm run worldmodel:build
if (!(Test-Path "$Cases/cases.json")) {
    $Cases = "runs/worldmodel/stage25-stage15-controls"
    node scripts/spatial-diagnostic.mjs --output $Cases --model "$Stage15/reference/spatial-model.pt" --reference-bayes "$Stage15/reference/spatial-bayes.pt" --visual-model $Foundation --visual-bayes $Bayes --python $Python
}
node scripts/continual-lifetime.mjs --output $Smoke --foundation $Foundation --bayes $Bayes --temporal $Temporal --cache $Cache --stage15-cases "$Cases/cases.json" --milestones 1000 --decisions 1000 --threads 2 --python $Python
node scripts/continual-lifetime.mjs --inspect --output $Smoke
& $Python -m worldmodel.verify_lifetime_resume --output "runs/worldmodel/stage25-resume-check" --foundation $Foundation --bayes $Bayes --temporal $Temporal --cache $Cache
& $Python -m unittest discover -s worldmodel -t .
```

Rerun the same lifetime command to resume after interruption. The decision target is the total lifetime count. The other arguments describe the persisted configuration. `--indefinite` explicitly replaces the finite decision target. The smoke schedule is intended for a disposable run.

## Dedicated Linux host

Transfer verified copies of the Stage 1.5 and Stage 2 archives and the Stage 1.5 diagnostic directory to the user account on the server. The examples use an existing SSH alias and home-directory storage. The exact SHA-256 inputs are recorded in the [smoke summary](verification/clydie-stage25-smoke.json).

```bash
ssh clydie-server 'mkdir -p ~/clydie-inputs ~/clydie-runs'
rsync -a stage15-inputs stage2-inputs clydie-server:clydie-inputs/
```

On the server, check out the Stage 2.5 revision under `~/origami-lab`, install the Node and Python dependencies in that account, and run `npm run worldmodel:build`. Verify the checkpoint and cache fingerprints with `sha256sum`. If the diagnostic directory is missing, use the same `scripts/spatial-diagnostic.mjs` command shown above with the transferred Stage 1.5 weights and the server's Python executable.

For the Ryzen benchmark, use fresh disposable output directories. Run the two-, four-, six-, and twelve-thread 1,000-decision pilots sequentially and compare wall time including collection, replay, and eight updates. `--skip-diagnostics` makes thread throughput independent of the diagnostic subprocesses.

```bash
stage15="$HOME/clydie-inputs/stage15-inputs"
stage2="$HOME/clydie-inputs/stage2-inputs"
stage25_python="$HOME/origami-lab/.venv/bin/python"
for threads in 2 4 6 12; do
  /usr/bin/time -v node scripts/continual-lifetime.mjs --output "$HOME/clydie-runs/pilot-$threads" \
    --foundation "$stage15/model/visuotactile-model.pt" --bayes "$stage15/model/visuotactile-bayes.pt" \
    --temporal "$stage2/model/temporal-model.pt" --cache "$stage2/perception.pt" \
    --decisions 1000 --threads "$threads" --skip-diagnostics --python "$stage25_python"
done
```

After authorization for the extended run, use the same inputs with a fresh output directory, remove `--skip-diagnostics`, supply `--stage15-cases "$stage15/diagnostics/cases.json"`, and set `--decisions 100000`. The default diagnostic schedule is `10000,50000,100000`. For a later planned longitudinal extension, additional milestone indices can be set at initialization while retaining the 100,000-decision stop. Change the decision target only after authorizing the extension.

The [sample systemd user unit](../scripts/systemd/clydie-lifetime.service) uses `~/.config/clydie/lifetime.env`. Set these values to absolute paths and use the thread count measured on the server.

```ini
CLYDIE_RUN=/home/clydie/clydie-runs/first-lifetime
CLYDIE_FOUNDATION=/home/clydie/clydie-inputs/stage15-inputs/model/visuotactile-model.pt
CLYDIE_BAYES=/home/clydie/clydie-inputs/stage15-inputs/model/visuotactile-bayes.pt
CLYDIE_TEMPORAL=/home/clydie/clydie-inputs/stage2-inputs/model/temporal-model.pt
CLYDIE_CACHE=/home/clydie/clydie-inputs/stage2-inputs/perception.pt
CLYDIE_CASES=/home/clydie/clydie-inputs/stage15-inputs/diagnostics/cases.json
CLYDIE_PYTHON=/home/clydie/origami-lab/.venv/bin/python
CLYDIE_THREADS=2
CLYDIE_DECISIONS=100000
CLYDIE_MILESTONES=10000,50000,100000
CLYDIE_STORAGE_MIB=4096
CLYDIE_MIN_FREE_MIB=1024
```

With an authorized run and an installed Node 24 on the service's PATH, copy the unit to `~/.config/systemd/user/` and reload the user manager. The account needs lingering enabled by the server administrator to run after logout and boot. `systemctl --user enable --now clydie-lifetime.service` starts the configured lifetime and enables boot startup. Use `journalctl --user -u clydie-lifetime.service -f` or inspect the report files to follow it. `systemctl --user stop clydie-lifetime.service` requests a stop at the next committed episode boundary, and `systemctl --user start clydie-lifetime.service` resumes the same directory. Numerical, fingerprint, and disk-budget failures exit with a diagnostic and require intervention. The sample unit restarts only after abnormal process termination and limits restart bursts.

For the committed 100,000-decision lifetime, follow the [Stage 2.6 extension and analysis guide](CLYDIE-EXTENDED-STAGE26.md).
