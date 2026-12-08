# Clydie Stage 2.7 shared play and selective social memory

This review build tests whether Clydie voluntarily revisits experiences encountered while sharing a live sheet with a human. A continues on its pinned solitary Stage 2.6 runner. D adds shared play and selective recall from the same verified checkpoint. The two lineages form an exploratory single-ancestor comparison. Matched autonomous budgets can contain different total amounts of sensory exposure.

For the integrated tactile playground and the procedure for updating an existing D service, see [Stage 2.7.1](CLYDIE-SOCIAL-STAGE271.md).

The proposed horizon is two million autonomous decisions. The four proposed new diagnostics are 1.25M, 1.5M, 1.75M and 2M. Handle each extension independently through [the Stage 2.6 authorization workflow](CLYDIE-EXTENDED-STAGE26.md). Installation, CI and the fork tool start no worker. Operator approval is required before any production operation or real play.

## Fork and restore

Use separate detached code checkouts and separate Python environments for A and D. Record the running A checkout commit before updating main, together with the unit and environment that supplied its original inputs. Use that exact commit for A. Point D at the reviewed Stage 2.7 commit. Stage 2.7 uses Node 24, its built motor bundle, and CPU PyTorch.

After approval for a production backup, stop the old A unit and confirm the process has relinquished the writer lock. These commands assume the original inputs and service environment from the Stage 2.6 deployment. Use existing private parent directories for backup and fork output.

```bash
umask 077
source_run="$HOME/clydie-runs/first-lifetime"
a_checkout="$HOME/clydie-code/solitary"
d_checkout="$HOME/clydie-code/social"
d_run="$HOME/clydie-runs/social"
D_PYTHON="$HOME/clydie-venvs/social/bin/python"
backup="$HOME/clydie-backups/ancestor-1m"
parent_env="$HOME/.config/clydie/lifetime.env"
systemctl --user stop clydie-lifetime.service
. "$parent_env"
inputs=(
  --foundation "$CLYDIE_FOUNDATION" --bayes "$CLYDIE_BAYES"
  --temporal "$CLYDIE_TEMPORAL" --cache "$CLYDIE_CACHE" --stage15-cases "$CLYDIE_CASES"
)
cd "$d_checkout"
"$D_PYTHON" -m worldmodel.fork_lifetime dry-run \
  --source "$source_run" --destination "$d_run" --backup "$backup" \
  --parent-checkout "$a_checkout" --parent-environment "$parent_env" \
  --parent-python "$CLYDIE_PYTHON" --parent-node "$(command -v node)" "${inputs[@]}"
```

Review the plan's counters and hashes. Use `execute` with the same flags only once the fork has been authorized. The Linux tool acquires the source lock and locks both output paths, verifies the SQLite database, both checkpoint generations and all original inputs, checks capacity, and copies files to independent inodes. It verifies every copied file, restore-tests the backup before forking, fsyncs artifacts, and publishes through a no-replace atomic directory rename. It writes the authoritative anchor checkpoint hash, parent and lineage IDs, both code revisions, input fingerprints, counts, science configuration, package record and the private service environment locally. The default anchor is generation 4,000 at 1,000,000 decisions. The anchor flags support explicit disposable fixtures.

Restore a verified backup to a **new** path before changing any service configuration.

```bash
cd "$d_checkout"
"$D_PYTHON" -m worldmodel.fork_lifetime restore \
  --backup "$backup" --destination "$HOME/clydie-runs/restored-ancestor" "${inputs[@]}"
```

Generation 3,999 is preserved as evidence, along with generation 4,000. D refuses to recover below its recorded fork anchor. Restore from the backup if D's last usable checkpoint predates the fork. Later rollback reconciles the social index to the surviving ledger generation and leaves orphan evidence in the audit journal. An ordinary descendant fork has an empty index even if its source had private social evidence.

## Private pilot

Build A's motor bundle in its own pinned checkout. Build D's motor bundle and browser assets in its own checkout. Use separate environments for the two units. Copy the reviewable service definitions into the user systemd directory only after operator approval. Keep the units manually started. The units contain distinct working directories and write paths and cap each worker at 4 GiB of RAM and 250% CPU. Test availability of those user-service settings on the target Ubuntu installation. Two PyTorch threads do not reserve two cores.

```bash
npm ci
npm run worldmodel:build
npm run social:build
```

The units read `~/.config/clydie/solitary.env` and `~/.config/clydie/social.env`. Supply `CLYDIE_NODE`, `CLYDIE_PYTHON`, `CLYDIE_FOUNDATION`, `CLYDIE_BAYES`, `CLYDIE_TEMPORAL`, `CLYDIE_CACHE`, `CLYDIE_CASES`, `CLYDIE_DECISIONS`, `CLYDIE_MILESTONES` and `CLYDIE_STORAGE_MIB` separately in each. Use real absolute paths. D also requires `CLYDIE_PILOT_SECRET`. Place the file outside both Git checkouts and create it with `umask 077` and `openssl rand -hex 32`. A keeps the existing `first-lifetime` path. D writes to `social`. Share original inputs read-only.

Start the units explicitly after their plans and service operation are authorized.

```bash
systemctl --user daemon-reload
systemctl --user start clydie-solitary.service
systemctl --user start clydie-social.service
```

After separate private-network authorization, forward TCP 8787 on the client to loopback TCP 8787 on the server over ordinary private SSH.

```bash
ssh -N -L 8787:127.0.0.1:8787 "$PRIVATE_SSH_HOST"
```

Use the forwarded loopback address in the browser and sign in with the pilot secret. There is no public listener or source-code dev server. The server accepts localhost and the IPv4 loopback Host at its configured port, validates the exact Origin on mutations, and rejects proxy/forwarding headers. Sessions use opaque HttpOnly SameSite cookies and a separate CSRF token. Up to eight sessions, sixteen outstanding requests and twenty-four connections are supported. Rate limits cover all requests, authentication, each session and mutations. Bodies are limited to 16 KiB. Static paths are allowlisted. Secrets and session identifiers never enter research records. A has no listener. Only the operator uses SSH and systemd for administration.

```bash
systemctl --user status clydie-solitary.service clydie-social.service
journalctl --user -u clydie-social.service -f
systemctl --user kill --kill-whom=main -s HUP clydie-social.service
systemctl --user stop clydie-social.service
```

SIGHUP disables invitations and closes an active encounter after its current primitive. A deliberate restart restores the configured invitation setting. `--invitations-disabled` keeps an authenticated view with invitations disabled. Stop gracefully before backup and export. To roll back software, stop D and resume a verified backup in a separate directory with its matching code and configuration. A's pinned checkout and files remain its own.

### Turns and journal

The host pauses only at a completed motor boundary. The invitation carries the current sheet epoch and can be deferred visibly when fifty autonomous responses cannot fit on that sheet. After a defer, the visitor receives the next sheet snapshot before a lease can be granted. A granted lease belongs to one authenticated session. Primitives use the exact physical revision and lease. Relinquishing uses the exact encounter revision and lease so it can close cleanly while Clydie is moving. The browser can draw a drag or trace and use ordinary release, mark, flip and unfold. It renders host face layers and the retained crease pattern. During the human turn, pointer input acts on the folded display. Mouse and touch go through Pointer Events. Advanced playground tools, import, undo and reset are absent from the pilot.

Defaults are ten gestures, five autonomous decisions between human turns, 120 seconds of human inactivity, ten minutes total and a separate 120-second pending timeout. A pointer gesture can submit up to 128 samples. The host removes consecutive duplicate points, samples evenly by index including endpoints, and compiles up to 32 existing primitives. The motor loop senses each before proceeding. Individual primitive requests use the same schema. A 1,024 motor-command admission margin helps avoid a boundary conflict. The ordinary episode duration and command limits can still end an encounter early. Human moves add to physical counts and leave the autonomous episode budget at 250.

SQLite `social_requests` stores an intent with a globally unique request ID, opaque lineage and encounter IDs, a physical sheet revision and canonical primitive list. `social_primitives` stores each executed prefix with its SHA-256, public context, paired forecasts, actual motor and tactile evidence, retinal bytes and observation masks. The physical host feedback in evidence is available for evaluation. The recall index reads only the separately recorded public pre-action context and command. Results become observable after their SQLite transaction commits. A duplicate returns its recorded status or unresolved result and cannot run again. A crash abandons the live sheet. Acknowledged results remain in the journal and are shown as orphaned after restart when the episode did not commit.

`social_episodes` and request dispositions are published in the same SQLite transaction as the scientific checkpoint row. A failed lifetime publication leaves social entries out of retrieval. Retry and fallback read the authoritative committed generation. Full evidence stays pinned for episodes with human intervention. It includes the canonical motor replay, source log, retinal sidecar, public transition record and sealed prediction tensors. Every acknowledged human primitive remains in the private journal, including orphan evidence. The bounded index exposes only eligible committed primitives.

### Learning and retrieval

The live observer, spatial memory and temporal beliefs assimilate human observations in causal order. Human actions leave the posterior, familiarity, candidate location reservoir and update counters untouched. Each mixed cache holds contiguous autonomous segments. Objective A receives autonomous targets only. Objectives B and C use segment-local action and availability ranges. A segment starting in occlusion initializes its training field with the existing missing-vision convention. Its frozen hidden observation still carries causal actual history. The live adaptive and frozen beliefs remain intact across the intervention. A capture terminated before any autonomous decision completes cannot advance a generation or the training schedule. Its human evidence remains in the orphan audit history after recovery. Ordinary self/developmental weighting, optimizer schedule and all discarded human or orphan targets remain governed by the original plan.

The optional lookup uses the most recent 4,096 committed primitive records in the lineage and at most four distinct offers per decision. Match hand mode and exact motor-schema legality. Positions use the existing absolute [-1,2] workspace scaled to [0,1]. L2-normalize each frozen sensory embedding and use only modalities present in both records. Distance is the square root of the mean of the position squared distance divided by two and each shared embedding squared distance divided by four. At least one sensory modality must be shared, and the maximum distance is 0.40. Sort by distance and stable catalogue ID. Preceding action is logged for inspection. No outcome, evaluator geometry or demonstration frequency enters the distance or score.

Compare exact command name and coordinates when deduplicating against the native set. Preserve the native proposals as generated, including their original multiplicity, and score native proposals in their original batch. Score new candidates using the same posterior features. Keep the original exploration probability and draw random actions from the eligible augmented set. The in-memory index refreshes when a committed encounter changes the eligible history. A vectorized shortlist uses the original scalar distance at the cutoff and to resolve offers and ties. Empty recall follows the original scientific path. Retrieval settings are locked per lineage. Separate diagnostic copies can switch recall off.

The pilot uses a 1 GiB combined journal and pinned evidence cap with a 128 MiB encounter admission reserve. The reserve can reject new encounters while autonomous play continues. Overall disk and free-space checks still apply. If an admitted encounter exceeds the available preservation budget, the worker stops safely with acknowledged records in the private journal.

## Observation and export

The authoritative ledger stores one retrieval summary per D episode. It counts queries against a populated index, queries that returned offers, native-overlapping and exclusive offers, completed selections by class, and distinct catalogue entries selected exclusively within that episode. Exclusive selections are split into random and information-gain decisions. Windows report a distribution of the per-episode distinct counts. A native overlap leaves the reason for the choice ambiguous. An exclusive selection records a choice, and useful behavior, mastery and cultural transmission remain open research questions.

The Stage 2.6 matched sampling schedule and complete human-intervention archive continue. D also keeps a full human-free episode starting exactly at each 10,000-decision boundary when available. For retrieval detail, D schedules ten additional slots at 50,000, 150,000, through 950,000 autonomous decisions after the fork. Only the episode crossing each slot qualifies, and only if it has no human intervention and returned at least one offer. Empty slots remain empty. Other autonomous episodes use ordinary rolling replay and trace retention. The pinned mixed evidence keeps the human contexts and source labels, with detailed autonomous retrieval offers and candidate scores limited to traces and specimens. Existing schema 1 records and archives remain readable and are preserved.

The analyzer splits autonomous bouts, repeated failures, snap and contact responses, motor sequences, and material transitions at human actions. Each new segment starts from the physical observation after the human action. Episode workspace coverage is the union of autonomous observations. Human transformations and outcomes have their own source counts. Retained coverage states how many episodes support each raw measurement. Where old mixed captures lack canonical attempt boundaries, the analyzer marks material sequences unavailable. It recomputes legacy mixed bouts from retained observations and choices where available. An observed episode can have zero events. The matched specimen analysis remains separate from all surviving traces, where sample-dependent diversity, entropy and recurrence are descriptive.

```bash
"$D_PYTHON" -m worldmodel.lifetime_specimens --lifetime "$d_run"
"$D_PYTHON" -m worldmodel.lifetime_longitudinal \
  --lifetime "$d_run" --output "$research_d" --window 10000 --export research
(cd "$research_d" && sha256sum -c SHA256SUMS)
"$D_PYTHON" -m worldmodel.compare_social \
  --solitary "$research_a" --social "$research_d" --output "$comparison"
```

Create a research export from A with the same analyzer and window size. The comparison verifies the original journal anchor hash, scientific settings, input fingerprints, autonomous window counts and cumulative update counts. Measures from the private runs stay in private storage. An inspection export carries the report and linked examples. A research export includes the committed ledger, analysis inputs, original fingerprints, settings, extension and recovery history, source revision, and pinned evidence verified against the stored hashes. Publish only compact verification findings on synthetic and disposable fixtures.

For an isolated standardized probe, stop at the matched checkpoint boundary, fork to a new disposable directory with `--probe-copy` and the checkpoint's generation and decision total, then run the authorized operational plan there with `--social --probe-decisions 250` and no pilot secret or listener. If the copy is already at its plan cap, authorize a temporary extension on that copy only. A probe runs once from its recorded anchor; at a scheduled four-episode boundary the next episode has no optimizer update. Add `--retrieval-off` to a second disposable copy for the paired recall-off observation. Recall-on probes query the parent catalogue copied into the probe's SQLite snapshot. Probes and their Bayesian changes are isolated from production state and should be reported separately from ordinary trajectories.

## Disposable Linux preflight

Use freshly created paths and a reviewer checkout. The only shared artifacts in this preflight are the original four read-only model inputs. The production backup, fork, systemd installation, extended lifetime and remote pilot each require separate operator authorization.

Run the following from the reviewed D checkout on the server. Use the Stage 2.6 merge commit `fa62aab2e8627fe074a32d55a5249c634c7a7ecb` in the separate `a_checkout`. Set `A_PYTHON` and `D_PYTHON` to the absolute interpreters in their respective virtual environments and set the four `CLYDIE_*` input paths as above. The disposable source uses the ordinary default science settings and four episodes. The fixture skips diagnostics.

```bash
umask 077
d_checkout=$(pwd -P)
a_revision=fa62aab2e8627fe074a32d55a5249c634c7a7ecb
d_revision=$(git -C "$d_checkout" rev-parse HEAD)
node_bin=$(command -v node)
A_PYTHON=${A_PYTHON:-"$HOME/clydie-venvs/solitary/bin/python"}
smoke=$(mktemp -d "$HOME/clydie-social-smoke.XXXXXX")
smoke_source="$smoke/ancestor"
test_secret="$smoke/pilot.secret"
openssl rand -hex 32 > "$test_secret"

clean_python=(env -u PYTHONPATH -u PYTHONHOME -u PYTHONSAFEPATH)
a_env=("${clean_python[@]}" --chdir="$a_checkout" PYTHONNOUSERSITE=1)
d_env=("${clean_python[@]}" --chdir="$d_checkout" PYTHONNOUSERSITE=1)
a_node=("${a_env[@]}" "$node_bin" scripts/continual-lifetime.mjs --python "$A_PYTHON")
d_node=("${d_env[@]}" "$node_bin" scripts/continual-lifetime.mjs --python "$D_PYTHON")
d_python=("${d_env[@]}" "$D_PYTHON")

test "$(git -C "$a_checkout" rev-parse HEAD)" = "$a_revision" || exit 1
test "$(realpath "$(dirname "$A_PYTHON")/..")" != "$(realpath "$(dirname "$D_PYTHON")/..")" || exit 1
(cd "$a_checkout" && npm ci && npm run worldmodel:build) || exit 1
npm ci && npm run worldmodel:build && npm run social:build || exit 1

verify_runtime() {
  local expected_revision=$1
  shift
  "$@" - "$expected_revision" "$node_bin" <<'PYTHON'
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

checkout = Path.cwd()
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if revision != sys.argv[1] or subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode:
    raise SystemExit(f"Expected clean checkout {sys.argv[1]} at {checkout}, found {revision}")

import worldmodel.continual_lifetime
import torch

modules = {name: str(Path(module.__file__).resolve()) for name, module in sys.modules.items()
           if (name == "worldmodel" or name.startswith("worldmodel.")) and getattr(module, "__file__", None)}
tracked = set(subprocess.check_output(["git", "ls-files", "-z", "--", "worldmodel"], text=True).split("\0"))
if any(not Path(path).is_relative_to(checkout) or Path(path).relative_to(checkout).as_posix() not in tracked
       for path in modules.values()):
    raise SystemExit(f"World-model imports differ from the checked-out source: {modules}")
prefix = Path(sys.prefix).resolve()
torch_path = Path(torch.__file__).resolve()
if (sys.prefix == sys.base_prefix or prefix != Path(sys.executable).parent.parent.resolve()
        or not torch_path.is_relative_to(prefix)):
    raise SystemExit(f"Expected PyTorch in the selected virtual environment: {sys.executable}, {torch_path}")

runner = checkout / "scripts/continual-lifetime.mjs"
bundle = checkout / ".worldmodel-build/index.js"
if any(path.resolve() != path or not path.is_file() for path in (runner, bundle)):
    raise SystemExit(f"Expected a runner and motor bundle built in {checkout}")
print(json.dumps({"revision": revision, "checkout": str(checkout), "runner": str(runner),
                  "motorBundle": str(bundle), "motorBundleSha256": sha256(bundle.read_bytes()).hexdigest(),
                  "node": subprocess.check_output([sys.argv[2], "--version"], text=True).strip(),
                  "python": sys.executable, "pythonVersion": sys.version.split()[0], "pythonPrefix": str(prefix),
                  "torch": str(torch_path), "torchVersion": str(torch.__version__),
                  "worldmodelModules": modules}, indent=2, sort_keys=True))
PYTHON
}
verify_runtime "$a_revision" "${a_env[@]}" "$A_PYTHON" > "$smoke/a-runtime.json" || exit 1
verify_runtime "$d_revision" "${d_python[@]}" > "$smoke/d-runtime.json" || exit 1

fixture_inputs=(
  --foundation "$CLYDIE_FOUNDATION" --bayes "$CLYDIE_BAYES"
  --temporal "$CLYDIE_TEMPORAL" --cache "$CLYDIE_CACHE"
)
fixture=(--skip-diagnostics "${fixture_inputs[@]}")
"${a_node[@]}" "${fixture[@]}" \
  --output "$smoke_source" --decisions 1000

fork_fixture() {
  "${d_python[@]}" -m worldmodel.fork_lifetime execute \
    --source "$smoke_source" --destination "$smoke/$1" --backup "$smoke/$1-backup" \
    --parent-checkout "$a_checkout" --parent-python "$A_PYTHON" --parent-node "$node_bin" \
    --anchor-generation 4 --anchor-decisions 1000 \
    "${fixture_inputs[@]}" > "$smoke/$1-fork.json"
}
plan() {
  common=("${fixture[@]}" --output "$smoke/$1" --decisions "$2")
  "${d_node[@]}" "${common[@]}" --authorize-extension --from-decisions 1000
  "${d_node[@]}" "${common[@]}" --validate-plan
}
wait_for_pilot() {
  until curl -fsS "http://127.0.0.1:$1/" >/dev/null 2>&1; do
    kill -0 "$worker" || return 1
    sleep .2
  done
}
```

The runtime records list each revision, the in-checkout motor bundle and its SHA-256, the Python interpreter and virtual environment, and the resolved `worldmodel` imports. The run commands use the same checkout and import environment as their probes. The solitary Node script and its Python child inherit the Stage 2.6 working directory during ancestor creation, authorization, validation, and measurement. To audit imports inside the actual child, prefix a fixture creation or plan validation command with `PYTHONVERBOSE=1` and capture stderr. Run timed benchmarks with normal import logging.

Run the authenticated fold on the live disposable sheet. Set `ORIGAMI_CHROMIUM_PATH` to the installed Chromium binary, or run `npx playwright install chromium` and use the Playwright-managed binary.

```bash
fork_fixture fold
plan fold 1250
"${d_env[@]}" "$node_bin" --import ./scripts/hold-social-fold-fixture.mjs scripts/continual-lifetime.mjs \
  --python "$D_PYTHON" "${common[@]}" --social \
  --pilot-secret-file "$test_secret" --pilot-port 18877 > "$smoke/fold.log" 2>&1 &
worker=$!
wait_for_pilot 18877
node scripts/test-social-fold.mjs 18877 "$test_secret" "$smoke/browser-fold.json" "$smoke/fold.png"
wait "$worker"
node scripts/verify-social-fold.mjs "$smoke/fold" "$smoke/browser-fold.json"
"$D_PYTHON" -m worldmodel.verify_social_fold "$smoke/fold" "$smoke/browser-fold.json"
```

The test-only preload pauses the disposable host after 24 autonomous decisions until the normal browser invitation arrives. The browser drives ordinary pointer gestures from the authenticated live canvas. The fixture tries an interior grasp, then folds a corner on the same live sheet. The verifiers compare the submitted revision and faces with canonical replay, validate primitive and solver evidence, and check the changed facets and creases. They compare the committed tactile, proprioceptive and retinal records, check the next autonomous input and Bayesian update, verify the neural target slices, and resolve the fold's committed primitives through the actual retrieval index query.

Check the two-browser lease, then interrupt an acknowledged gesture on a separate fork.

```bash
fork_fixture leases
plan leases 1250
"${d_node[@]}" "${common[@]}" --social \
  --pilot-secret-file "$test_secret" --pilot-port 18878 > "$smoke/leases.log" 2>&1 &
worker=$!
wait_for_pilot 18878
node scripts/test-social-pilot.mjs 18878 "$test_secret" "$smoke/leases.png"
wait "$worker"

fork_fixture crash
plan crash 1250
"${d_node[@]}" "${common[@]}" --social \
  --pilot-secret-file "$test_secret" --pilot-port 18879 > "$smoke/crash.log" 2>&1 &
worker=$!
wait_for_pilot 18879
node scripts/test-social-journal.mjs 18879 "$test_secret" > "$smoke/crash-ack.json" && kill -KILL "$worker"
wait "$worker" || true
"${d_node[@]}" "${common[@]}" --social
```

Inspect the acknowledged request in `social_requests` and its bytes and hash in `social_primitives`. Expect `executed` status with `orphaned` disposition. The regenerated episode has 250 autonomous decisions and zero eligible human entries. The existing `CLYDIE_TEST_SOCIAL_EXIT` fault points `before-intent`, `after-intent` and `after-primitive` exercise absent, aborted and partial requests on separate fresh forks.

Run the throughput checks sequentially. `seed` uses the verified fold fixture to generate synthetic complete records with real evidence sizes, hand modes and embedding shapes. Its guard requires a fresh 1,000-decision disposable fork. The benchmark includes four new episodes and one optimizer update batch per run.

```bash
cp -a "$smoke_source" "$smoke/a"
a_plan=("${fixture[@]}" --output "$smoke/a" --decisions 2000)
"${a_node[@]}" "${a_plan[@]}" --authorize-extension --from-decisions 1000
"${a_node[@]}" "${a_plan[@]}" --validate-plan
"${d_python[@]}" -m worldmodel.benchmark_social measure "$smoke/a" "$smoke/a-benchmark.json" \
  "${a_node[@]}" "${a_plan[@]}"
fork_fixture d-empty
plan d-empty 2000
"${d_python[@]}" -m worldmodel.benchmark_social measure "$smoke/d-empty" "$smoke/d-empty-benchmark.json" \
  "${d_node[@]}" "${common[@]}" --social
fork_fixture d-full
plan d-full 2000
"${d_python[@]}" -m worldmodel.benchmark_social seed "$smoke/d-full" "$smoke/fold" --records 4096
"${d_python[@]}" -m worldmodel.benchmark_social measure "$smoke/d-full" "$smoke/d-full-benchmark.json" \
  "${d_node[@]}" "${common[@]}" --social
```

Check scientific parity between A and the empty-catalogue D from the same committed anchor using the post-fork scientific fingerprints, observables and complete checkpoint tensors.

```bash
"${d_python[@]}" - "$smoke" <<'PYTHON'
import json
from pathlib import Path
import sqlite3
import sys
from worldmodel import checkpoint
from worldmodel.lifetime_extension import history
from worldmodel.lifetime_store import KIND
from worldmodel.verify_lifetime_resume import committed, compare

smoke = Path(sys.argv[1])
solitary, social = runs = (smoke / "a", smoke / "d-empty")
a_runtime, d_runtime = (json.loads((smoke / f"{name}-runtime.json").read_text()) for name in ("a", "d"))
lineage = json.loads((social / "lineage.json").read_text())
assert a_runtime["revision"] == lineage["parentCodeRevision"]
assert d_runtime["revision"] == lineage["forkCodeRevision"]
assert a_runtime["pythonPrefix"] != d_runtime["pythonPrefix"]
anchor = lineage["anchor"]
for run, runtime in zip(runs, (a_runtime, d_runtime), strict=True):
    with sqlite3.connect((run / "lifetime.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        state_hash, = db.execute("SELECT state_hash FROM ledger WHERE idx=?", (anchor["generation"],)).fetchone()
        assert state_hash == anchor["checkpointSha256"]
        assert history(db)[-1]["sourceRevision"] == runtime["revision"]
keys = ("motorSha256", "tactileSha256", "retinalSha256", "forecastSha256", "experience",
        "prospective", "behavior", "observational")
left, right = (committed(run)[5:] for run in runs)
assert len(left) == len(right) == 4
for a, d in zip(left, right, strict=True):
    assert d["social"]["gestures"] == d["social"]["retrieval"]["queries"] == 0
    compare({key: a[key] for key in keys}, {key: d[key] for key in keys})
compare(*(checkpoint.load(run / "generations/00000008.pt", KIND) for run in runs))
PYTHON
```

Verify checkpoint recovery, specimen manifests and the reproducible export using a clean, committed checkout.

```bash
npm test
npm run test:browser
"${d_python[@]}" -m unittest discover -s worldmodel -t .
"${d_python[@]}" -B tests/audit/test_audit.py
"${d_python[@]}" -m worldmodel.verify_lifetime_resume --output "$smoke/resume" "${fixture_inputs[@]}"
"${d_python[@]}" -m worldmodel.lifetime_specimens --lifetime "$smoke/fold"
"${d_python[@]}" -m worldmodel.lifetime_longitudinal --lifetime "$smoke/fold" \
  --output "$smoke/fold-research" --window 250 --export research
(cd "$smoke/fold-research" && sha256sum -c SHA256SUMS)
"${d_python[@]}" -m worldmodel.lifetime_longitudinal --lifetime "$smoke/fold-research/lifetime" \
  --output "$smoke/fold-rerun" --window 250
```

The rerun should reproduce the scientific windows and the separate matched-specimen analysis. Runtime resource measurements can vary. Use the reported `retainedCoverage` to check that the mixed window contributes 250 projected and 250 canonical autonomous decisions. The human fold should appear in `sourceStrata.acceptedTransformations.human`.

## Verification results

- The no-visitor rerun used Stage 2.6 at `fa62aab` for A and Stage 2.7 at `82adec3` for D, with separate Python environments and motor bundles built in each checkout. The resolved imports, child import logs and authorization revisions confirmed the selected code. From the same 1,000-decision anchor created entirely on Stage 2.6, the two runners matched 1,000 post-fork choices, tactile, retinal and prospective forecast fingerprints, replay fingerprints, behavior observations and every final checkpoint tensor across eight post-fork optimizer steps.
- The browser fixture produced an accepted `simple-fold` through the normal drag and release workflow. The canonical sheet changed from one facet to two with a retained crease. The worker committed 250 autonomous and 36 human motor decisions. Bayesian updates and neural targets both numbered 250. All 18 corner-drag primitives entered the committed retrieval index, and the first autonomous decision after the release used its actual hand state and retinal availability. Two independent fixed-boundary runs matched all scientific checkpoint tensors and the motor, tactile, retinal and forecast fingerprints. A separate continuation produced 138 decisions with offers and one information-gain selection of an exclusive offer.
- The two-browser fixture completed ten gestures with five autonomous decisions between them. The viewer's mutation, stale requests and malformed coordinates were rejected. Duplicate requests did not consume another gesture. An abrupt stop after acknowledgement and a separate corruption of a mixed checkpoint both preserved the human primitives as ineligible orphan evidence and regenerated 250 autonomous decisions.
- Checksum-verified inspection and research exports reproduced the scientific report from saved observations. Four no-visitor A/D analysis windows matched the fork anchor and optimizer counts. Pinned evidence reproduced the mixed analysis after removal of the rolling replay copy. The research exporter rejected a modified pinned prediction artifact.
- The build and material audit passed, along with 277 JavaScript tests, 66 browser tests and 64 Python tests. Separate replay recovery matched the uninterrupted run bit for bit after an interruption before checkpoint publication. The Stage 2.6 extension suite also passed its authorization, diagnostics, fallback and regenerated-anchor provenance checks.

### Scalability at 4,096 catalogue records

This sequential Cloud CPU benchmark uses the verified Stage 2.6 and Stage 2.7 runtimes above. Each row uses 1,000 new autonomous decisions with the same episode and optimizer schedule. Wall time includes startup, capture, verification and publication. Capture time covers the episode loop. Peak RSS is the Python learner's process high-water mark.

| Runner | Decisions/s, wall | Decisions/s, capture | Python peak RSS | SQLite file growth | Pinned social evidence growth |
| --- | ---: | ---: | ---: | ---: | ---: |
| A solitary | 19.8 | 35.0 | 796 MiB | 48 KiB | 0 |
| D empty catalogue | 24.3 | 42.3 | 779 MiB | 116 KiB | 0 |
| D at 4,096 records | 19.6 | 29.0 | 798 MiB | 80 KiB | 0 |

At maximum population, D reached 99% of A's wall throughput and 83% of its capture throughput in this pass. D issued 1,000 queries, 347 returned offers, and 4 decisions selected an exclusive offer. Public-context lookup and additional candidate scoring took 2.02 ms per query. Index loading and refresh checks took 7.5 seconds across the four resets, dominated by the initial load and hash verification. The synthetic seed used 543 MiB of SQLite before the benchmark. SQLite file growth reflects page allocation as well as ledger growth.

For a further million autonomous decisions at a 250-decision episode budget, the maximum-catalogue pass projects about 154 MiB of ledger payload and its mirrored JSONL, 599 MiB of rolling replay at capacity, 117 MiB of rolling traces, and about 643 MiB for the 100 human-free and ten retrieval specimen slots if all qualify. This is about 1.5 GiB across those areas before inode sharing. The specimen estimate uses the observed 5.85 MiB specimen as a planning input. It does not size the existing lifetime, diagnostics, two checkpoints, temporary capture, SQLite overhead, or human visits. No routine autonomous retrieval was added to the permanent social-evidence directory. The browser fixture's 36 human primitives added 4.7 MiB of actual journal payload plus 7.5 MiB of pinned mixed artifacts. Human evidence grows with participation and gesture complexity, subject to the existing admission cap.

The benchmark uses a short replay history. Before an operator pilot, measure the Ryzen host with the full replay buffer, check the user systemd limits and private Tailscale SSH tunnel, and verify touch and stylus behavior on the Surface Pro. The production million-decision checkpoint requires its own integrity verification. Fold acceptance and exclusive selections are fixture observations. The A/D developmental outcome remains to be studied.
