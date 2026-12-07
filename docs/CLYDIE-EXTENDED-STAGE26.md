# Clydie Stage 2.6 extended developmental lifetime

Stage 2.6 extends the existing Stage 2.5 run from 100,000 to 1,000,000 decisions. It retains the original 10,000, 50,000 and 100,000 decision milestones and adds full retention and transfer batteries at 250,000, 500,000, 750,000 and 1,000,000. The limit rises from 4 GiB to 8 GiB. The original input fingerprints, replay capacity, optimizer and update schedule, model state, Bayesian posterior, and random-number streams carry forward from the committed checkpoint. [Stage 2.5 design and inputs](CLYDIE-CONTINUAL-STAGE25.md)

## Stop and verify a backup

Run on the dedicated Ubuntu server as `tsincla`. Use the shell and Node installation configured for the existing service. The backup destination needs capacity for a second copy of the lifetime.

```bash
set -e
repo=/home/tsincla/origami-lab
run=/home/tsincla/clydie-runs/first-lifetime
envfile="$HOME/.config/clydie/lifetime.env"
backup="$HOME/clydie-backups/first-lifetime-100k-$(date +%Y%m%d-%H%M%S).tar"
install -d -m 700 "$(dirname "$backup")"
umask 077

systemctl --user stop clydie-lifetime.service
if systemctl --user is-active --quiet clydie-lifetime.service; then
  exit 1
fi
backup_snapshot() {
  flock --exclusive --nonblock 9
  python3 - "$run" <<'PY'
import hashlib
from pathlib import Path
import sqlite3
import sys
import json

root = Path(sys.argv[1])
with sqlite3.connect((root / "lifetime.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
    assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    rows = db.execute("SELECT idx, state_hash, record FROM ledger ORDER BY idx DESC LIMIT 2").fetchall()
    assert len(rows) == 2 and json.loads(rows[0][2])["decisions"] == 100_000
    for index, expected, _ in rows:
        digest = hashlib.sha256()
        with (root / "generations" / f"{index:08}.pt").open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == expected
    print("SQLite integrity, exact decision total, and both retained checkpoint hashes verified.")
PY
  tar -C "$(dirname "$run")" -cf "$backup.partial" "$(basename "$run")"
  tar -C "$(dirname "$run")" -df "$backup.partial"
  mv "$backup.partial" "$backup"
  sha256sum "$backup" > "$backup.sha256"
  sha256sum -c "$backup.sha256"
}
backup_snapshot 9>>"$run/.writer.lock"
cp -p "$envfile" "$backup.service-env"
```

The backup includes the journal, live replay, both checkpoint generations and retained records. Keep the original Stage 1.5 and Stage 2 inputs at the paths in the service environment. The commands below validate them against the fingerprints recorded in the lifetime.

## Update, preview and authorize

After the Stage 2.6 change lands on `main`, update the existing checkout and rebuild the worker bundle. If the deployment uses a different reviewed revision, check out that revision instead.

```bash
cd "$repo"
git switch main
git pull --ff-only origin main
npm ci
npm run worldmodel:build
node --version

# This uses the existing service environment file with shell-compatible assignments.
. "$envfile"
[[ "$CLYDIE_RUN" = "$run" && "$CLYDIE_DECISIONS" = 100000 && "$CLYDIE_THREADS" = 2 ]]
common=(
  --output "$CLYDIE_RUN"
  --foundation "$CLYDIE_FOUNDATION"
  --bayes "$CLYDIE_BAYES"
  --temporal "$CLYDIE_TEMPORAL"
  --cache "$CLYDIE_CACHE"
  --stage15-cases "$CLYDIE_CASES"
  --python "$CLYDIE_PYTHON"
  --threads "$CLYDIE_THREADS"
  --min-free-mib "$CLYDIE_MIN_FREE_MIB"
)
next=(
  --decisions 1000000
  --milestones 10000,50000,100000,250000,500000,750000,1000000
  --storage-mib 8192
)
node scripts/continual-lifetime.mjs "${common[@]}" "${next[@]}" \
  --check-extension --from-decisions 100000
```

Review the proposal and confirm that `decisions` is 100000 and `recoveryRequired` is false. The next command writes the authorization. It is safe to repeat after an interrupted shell. It does not start the service.

```bash
node scripts/continual-lifetime.mjs "${common[@]}" "${next[@]}" \
  --authorize-extension --from-decisions 100000
```

Update the three service values together, preserving the existing paths and other options.

```bash
sed -i \
  -e 's/^CLYDIE_DECISIONS=.*/CLYDIE_DECISIONS=1000000/' \
  -e 's/^CLYDIE_MILESTONES=.*/CLYDIE_MILESTONES=10000,50000,100000,250000,500000,750000,1000000/' \
  -e 's/^CLYDIE_STORAGE_MIB=.*/CLYDIE_STORAGE_MIB=8192/' \
  "$envfile"
systemctl --user daemon-reload

. "$envfile"
node scripts/continual-lifetime.mjs "${common[@]}" \
  --decisions "$CLYDIE_DECISIONS" --milestones "$CLYDIE_MILESTONES" \
  --storage-mib "$CLYDIE_STORAGE_MIB" --validate-plan
```

`--validate-plan` takes the writer lock and checks the checkpoint, verified replay, original input fingerprints and effective plan. It starts no episodes. It can identify a recoverable previous generation without applying recovery. The SQLite extension record includes both plans, the authorization time and source revision, and the original configuration and anchor checkpoint hashes. The first extension of a Stage 2.5 journal uses the committed decision count as its previous target because Stage 2.5 did not persist a target. A legacy run at its final scheduled milestone requires authorization to advance to a higher target. Newly initialized lifetimes record the initial target at generation zero.

## Start only when authorized to run the experiment

The operator runs the following command after separately authorizing the million-decision experiment.

```bash
systemctl --user start clydie-lifetime.service
journalctl --user -u clydie-lifetime.service -f
```

From another shell, inspect the latest committed status or open the lifetime's local `report.html`. Leaving `journalctl` with Ctrl+C ends log following.

```bash
cd /home/tsincla/origami-lab
run=/home/tsincla/clydie-runs/first-lifetime
node scripts/continual-lifetime.mjs --output "$run" --inspect
df -h "$run"
```

Use `systemctl --user stop clydie-lifetime.service` to stop at the next committed episode boundary. Allow time for any diagnostic in progress. Run `systemctl --user start clydie-lifetime.service` again with the same environment to resume. The service reuses the authorized plan after an automatic restart. If the latest checkpoint is damaged and its predecessor is complete, the writer can recover from the predecessor even when it predates the extension. The extension remains authorized, and the uncommitted or invalid successor is regenerated under that plan.

## Analyze and export

For a reproducible export, stop the service first. The analyzer also works on a stopped Stage 2.5 lifetime. It snapshots the committed SQLite ledger, reads surviving records, and writes report files outside the lifetime. The default window is 10,000 decisions. Use a multiple of the episode size to minimize partial-window omissions.

```bash
cd /home/tsincla/origami-lab
run=/home/tsincla/clydie-runs/first-lifetime
. "$HOME/.config/clydie/lifetime.env"
export_dir="$HOME/clydie-exports/$(basename "$run")-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$export_dir/lifetime"
"$CLYDIE_PYTHON" -m worldmodel.lifetime_longitudinal \
  --lifetime "$run" --output "$export_dir/analysis" --window 10000 \
  --artifact-links ../lifetime
for directory in specimens diagnostics traces; do
  if [[ -d "$run/$directory" ]]; then
    cp -a "$run/$directory" "$export_dir/lifetime/"
  fi
done
# Some legacy selections survive only in active replay. Copy just the files linked from the report.
"$CLYDIE_PYTHON" - "$run" "$export_dir" <<'PY'
import json
from pathlib import Path
import shutil
import sys

run, out = map(Path, sys.argv[1:])
report = json.loads((out / "analysis/longitudinal.json").read_bytes())
for specimen in report["specimens"]:
    for relative in specimen["files"].values():
        if relative.startswith("experiences/"):
            target = out / "lifetime" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run / relative, target)
PY
tar -C "$(dirname "$export_dir")" -czf "$export_dir.tar.gz" "$(basename "$export_dir")"
sha256sum "$export_dir.tar.gz" > "$export_dir.tar.gz.sha256"
```

Open `analysis/longitudinal.html` after extracting the export. Keep `analysis/` and `lifetime/` alongside one another so specimen and diagnostic links resolve.

### Interpretation and retention

- The predictive curves report absolute adaptive and frozen errors or accuracies, counts, and paired improvement calculated from sums. Experience-mix counts show where the proportion of contact, resistance, visual absence or restoration, manipulation, and material changes varies. A model can improve in one context while the aggregate changes because its experience changes.
- The report includes full-battery links, tactile contrast magnitudes and directional agreement at four steps, and both absolute and relative prediction curves. For episodes that straddle window boundaries, the report gives the omitted decision count. Legacy timing and configuration views come from whichever fields were recorded.
- The first episode, milestone episodes and the episodes crossing 20k and 80k within each 100k interval are selected independently of outcomes. Their archive points to the canonical verified artifacts through hard links, with SHA-256 manifests. Hard links survive rolling trace and replay pruning. Legacy specimens are archived when surviving records are available. The report marks missing raw evidence and distinguishes aggregate ledger results from available trajectories.
- N-grams and context-conditioned transitions stop at episode boundaries. The report uses the commanded target cell or current position for commands without targets, with 0.25 and 0.5 unit grids and pre-action hand mode. It records repeated patterns, manipulation outcomes, and overlap between adjacent windows. Repetition alone does not establish skills. Declining information gain can reflect familiarity or a change in what the policy encounters.
- Use separate lifetime directories for later independent-seed replications and the developmental-replay-only control. Apply the same input fingerprints, diagnostic schedule, compute budget and reporting to each comparison. The developmental-only replay mixture belongs in its own experimental configuration.

## Runtime audit

Routine episode publication reads at most the last ten journal records for the live report and keeps two checkpoint generations. Startup streams ledger repair and specimen migration and verifies the replay manifests for both retained checkpoints, reusing verification for identical entries. Disk-budget checks continue to measure free storage and the complete lifetime footprint. The live view reuses the most recent measurement between checks and reports its generation. Immutable hard-linked specimens are charged once. Canonical traces use rolling retention. Full diagnostic directories remain available for each committed milestone and are charged to the lifetime budget. The separate analysis measures journal size, retained artifact bytes, capture time, verification/training time, checkpoint serialization time for Stage 2.6 records, and available process memory data.

### Disposable verification

The extension fixture used the verified Stage 1.5 and Stage 2 inputs, two threads, five 12-decision episodes, eight optimizer updates, and independent evaluations at 0, 24, 36 and 60 decisions. An uninterrupted Stage 2.5 reference, a Stage 2.5 run extended from 24 to 60, and an extended checkpoint-fallback run agreed on all motor, tactile, retinal and prequential forecast hashes. Their adaptive tensors, optimizer, Bayesian state, RNG state and replay manifests agreed exactly. All numerical diagnostic results and the sealed adaptive and frozen predictions matched. File and runtime provenance hashes were allowed to vary.

The recovery fixture interrupted the writer before and after authorization, during first post-extension capture, after the first appended milestone's retention battery, and after saving the first new checkpoint but before journal publication. It then damaged the first checkpoint written under the new plan and recovered from its pre-extension predecessor. Unauthorized settings and modified input hashes left committed records and checkpoints intact. Legacy and extended report generation left source artifact hashes intact. The 120-decision Stage 2.5 deterministic resume verification, 54 Python tests, 274 TypeScript tests, 11 material audits and 66 browser tests passed.

The [extension verifier](../worldmodel/verify_lifetime_extension.py) accepts the original input paths and `--legacy-repo` pointing to a built Stage 2.5 checkout, such as `fc627dca`. It uses a fresh `--output` and leaves the input artifacts in place.

### Cloud measurements

The repository's Stage 2.5 and Stage 2.6 runners were compared on the same 1,000 decisions, default 250-decision episodes and two worker threads, with diagnostics disabled for timing. The final scientific state and prospective fingerprints matched.

| Measurement | Stage 2.5 | Stage 2.6 |
|---|---:|---:|
| Wall time | 39.28 s | 34.01 s |
| Worker peak resident memory | 753 MiB | 753 MiB |
| SQLite journal | 56 KiB | 56 KiB |
| Episode JSON view | 42.5 KiB | 43.8 KiB |
| Persistent file bytes, counting hard links once | 20.96 MiB | 20.96 MiB |

This was one adjacent pair of Cloud runs. Checkpoint serialization and hashing took 0.038 s across the five Stage 2.6 generations. A synthetic 4,001-row ledger built from repeated smoke records took 46.9 MiB in SQLite and 42.6 MiB in the JSON view. Rebuilding the view took 0.25 s, and reading, decoding and aggregating the last ten rows took 1.54 ms per sample. Peak memory and runtime on the dedicated Ryzen at 50,000-decision replay capacity still need direct measurement.
