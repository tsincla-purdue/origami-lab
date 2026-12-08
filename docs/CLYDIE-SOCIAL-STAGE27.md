# Clydie Stage 2.7 shared play and selective social memory

This review build tests whether Clydie voluntarily revisits experiences encountered while sharing a live sheet with a human. A continues on its pinned solitary Stage 2.6 runner. D adds shared play and selective recall from the same verified checkpoint. The two lineages form an exploratory single-ancestor comparison. Matched autonomous budgets can contain different total amounts of sensory exposure.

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

The Stage 2.6 matched sampling schedule and complete human-intervention archive continue. D also keeps a full human-free episode starting exactly at each 10,000-decision boundary when available. For retrieval detail, D schedules ten additional slots at 50,000, 150,000, through 950,000 autonomous decisions after the fork. Only the episode crossing each slot qualifies, and only if it has no human intervention and returned at least one offer. Empty slots remain empty. Other autonomous episodes use ordinary rolling replay and trace retention. Existing schema 1 records and archives remain readable and are preserved.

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

## Disposable verification

The commands below use a stopped four-episode fixture originally run with diagnostics skipped, a 250-decision episode cap and the default milestones. Set `smoke_source` to its verified disposable backup or restored lifetime. It needs both retained generations, an existing writer lock file and the original four inputs.

```bash
smoke=$(mktemp -d "$HOME/clydie-social-smoke.XXXXXX")
test_secret="$smoke/pilot.secret"
test_port=8787
umask 077
openssl rand -hex 32 > "$test_secret"
fixture_inputs=(
  --foundation "$CLYDIE_FOUNDATION" --bayes "$CLYDIE_BAYES"
  --temporal "$CLYDIE_TEMPORAL" --cache "$CLYDIE_CACHE"
)
"$D_PYTHON" -m worldmodel.fork_lifetime execute \
  --source "$smoke_source" --destination "$smoke/run" --backup "$smoke/backup" \
  --parent-checkout "$a_checkout" --anchor-generation 4 --anchor-decisions 1000 \
  "${fixture_inputs[@]}"
common=(--output "$smoke/run" --python "$D_PYTHON" --skip-diagnostics --decisions 1500 "${fixture_inputs[@]}")
node scripts/continual-lifetime.mjs "${common[@]}" --authorize-extension --from-decisions 1000
node scripts/continual-lifetime.mjs "${common[@]}" --validate-plan
```

From the Stage 2.7 checkout, run the disposable private fixture in the foreground.

```bash
node scripts/continual-lifetime.mjs "${common[@]}" --social \
  --pilot-secret-file "$test_secret" --pilot-port "$test_port"
```

Run the browser or journal test from another shell while the fixture is playing. Recreate the fork for each test so the fold case begins on the same material. For request-journal fault tests, set `CLYDIE_TEST_SOCIAL_EXIT` to `before-intent`, `after-intent` or `after-primitive` on the disposable worker, use `CLYDIE_TEST_GESTURE=trace` on the journal client, then restart without either variable. The manifest and SQLite journal retain the evidence for inspection. After the acknowledgement case, stop the disposable process before the episode commit to exercise orphaning.


```bash
npm test
npm run build
"$D_PYTHON" -m unittest discover -s worldmodel -t .
python -B tests/audit/test_audit.py
ORIGAMI_CHROMIUM_PATH=/usr/bin/chromium node scripts/test-social-pilot.mjs "$test_port" "$test_secret" "$screenshot"
ORIGAMI_CHROMIUM_PATH=/usr/bin/chromium node scripts/test-social-fold.mjs "$test_port" "$test_secret" "$fold_screenshot"
node scripts/test-social-journal.mjs "$test_port" "$test_secret"
```

- The no-visitor A/D comparison matched 2,000 post-fork choices, tactile, retinal and prospective forecast fingerprints, optimizer, RNG and posterior state across 16 optimizer updates.
- Authenticated spectator polling and rejected mutations preserved native motor, tactile, retinal and forecast fingerprints on a disposable episode.
- A separate no-visitor milestone reproduced the full diagnostic suite numerically on both paths, including independent retention and transfer. A mixed milestone also completed the sealed batteries and a segment-bounded retrospective evaluation.
- A two-browser loopback smoke completed ten gestures with exactly five autonomous decisions between them. The episode committed 250 autonomous and 41 human primitives, with eleven eligible autonomous segments. The viewer could observe and could not execute. Stale, duplicate and malformed requests left the motor quota intact. The captured fixture included tracing, five human flips and unsuccessful unfold attempts. A separate browser fixture recorded an accepted corner fold and a rejected interior grasp in the canonical journal. Twelve later exclusive selections are evidence of trials in this fixture.
- Forced interruptions before and after the request write and after the first primitive produced the expected absent, aborted and partial records. A real hard stop after acknowledgement preserved the completed gesture as orphan evidence on restart. The regenerated episode contained only autonomous experience and the orphan stayed ineligible for recall. Corrupting an already committed mixed checkpoint also reconciled the catalogue and retained its orphan evidence.
- Independent research exports reproduced their scientific report and eight anchor-matched comparison windows. Paired recall probes ran one 250-decision episode each and left their parent SQLite file byte-identical.
- Peak Python RSS was about 818 MiB and 837 MiB for the concurrent solitary and no-visitor disposable runs, and 840 MiB for the mixed worker. The mixed run used about 89 MiB and the no-visitor run about 52 MiB in logical file bytes. These Cloud measurements are fixture-specific.
- Production fork, actual million-decision artifact verification, systemd service behavior under the target user's namespaces, simultaneous scheduling on the Ryzen, private remote-network verification, and real play remain operator-side checks. Browser touch and stylus behavior across devices and experimental adoption remain unverified. Run a disposable on-host fork and review these gaps before the scientific pilot.
