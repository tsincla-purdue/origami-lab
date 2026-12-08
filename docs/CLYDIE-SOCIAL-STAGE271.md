# Clydie Stage 2.7.1 shared folding playground

Stage 2.7.1 brings the standalone Origami Lab paper styles, SVG facets, camera framing, crease-pattern view, and Pointer Events adapter into the authenticated shared-play page. The existing tactile interpreter supplies the live grip, candidate crease, moving packet, landing and validator outcome. Folded geometry and status stay visible during the drag. The local paper-style and layer-outline controls affect presentation only.

## Shared actions

| Playground affordance | Shared play |
| --- | --- |
| Drag an exposed corner, edge or material feature | `beginDrag`, canonical `move` path, `release`. A tap can keep the grip active. Continue grip moves the existing hand to the pointer destination. |
| Trace and sense the paper | `beginTrace` and `move`. A tap leaves the tracer down. The trace shows actually visited points and highlights a contacted intersection when one is available. |
| Mark an intersection | Mark point composes `beginTrace` at the pointer and `mark` at that contact in one human gesture. The tactile validator decides whether the exposed material can take the mark. |
| Turn over or open paper | `flip`, `unfold`, or an accessible opening gesture through the tactile interpreter. |
| Paper style, camera, layers and crease-pattern view | Local viewing controls. The folded view accepts motor input. |
| Independent pinning, explicit packet or layer selection, alternate landing selection, drawn or symbolic creases, direct mark removal, import, reset and undo | Standalone controls. The current shared vocabulary has no corresponding material commands for these operations. |

The shared grip uses the existing exposed-material rules. It selects a packet through the tactile interpreter and shows its current prospect or resistance. Mouse, touch and pen share pointer capture and cancellation. All execute with the same virtual motor distance and snap thresholds. A release finishes the ordinary gesture. The interface can show an accepted flat landing and a prospective crease. It displays validator uncertainty or resistance when a unique flat landing is unavailable.

## Prediction and playback

The server publishes an episode origin and a cursor into its existing, bounded motor log at completed boundaries. Authenticated pages return up to 1,024 commands with their recorded feedback. The browser reconstructs the tactile session, including held grips, snap state, and tracing contact, by verifying the commands from that origin. A synchronized browser can try a gesture in a synchronous temporary branch of that same interpreter. It restores the physical and gesture state after the trial. Trials and cancellations are absent from learner input and the social journal.

The browser and host use the same Stage 2.7 duplicate removal, evenly spaced pointer sample selection with endpoints, and canonical movement subdivision. They accept up to 128 pointer samples and compile at most 32 primitives. The release forecast uses the same sample set as the submitted gesture. The host checks the lease and physical revision before execution. The browser compares the actual motor evidence with the forecast and shows the host result when they differ. If reconstruction itself disagrees, the browser displays the host's last material snapshot and keeps motor input disabled until a fresh verified session is available.

A response plays genuine motor frames in order. Pending frames use one page at a time and the visible trace uses a rolling tail. Grip changes, snaps, resistance and releases receive individual frames. Runs of ordinary movements can advance several recorded commands per frame. Skip response advances through the remaining recorded frames. Motor input becomes available only after the mirror reaches the authoritative human turn. Playback occupies a few seconds of the existing wall-clock lease, and the worker continues at its ordinary speed. Outside an encounter, the viewer catches up to completed boundaries. Existing ten-gesture and five-autonomous-decision budgets, lease rules and scientific formats carry forward.

## Disposable verification

Use a separate checkout, the independent Stage 2.6 and D Python environments, and the [Stage 2.7 disposable fixture and pin verification](CLYDIE-SOCIAL-STAGE27.md#disposable-linux-preflight). The Stage 2.7 fold fixture command now opens this playground. Keep its `--import ./scripts/hold-social-fold-fixture.mjs` argument for the fixed invocation boundary. Use `npm run worldmodel:build` and `npm run social:build` before starting the disposable worker. The browser script takes the same port, secret, evidence JSON and optional preview screenshot arguments. Run the canonical and learner verifiers on the committed browser fixture. Use a separate disposable fork for the two-browser lease test, the acknowledged-interruption check, and the no-visitor comparison.

The standalone `npm run test:browser` suite covers original geometry, mouse, touch, pen, paper styles and replay. The live fixture checks that a touch-cancelled preview leaves the journal unchanged, a stale gesture resynchronizes, the interior grip is blocked, a corner acquires and loses a snap before release, and the accepted fold matches its painted landing. It also compares displayed autonomous hand positions with the ordered host motor records. A separate browser fixture starts with an already layered sheet made by tactile commands. A fixed motor-only test controller keeps the interaction reproducible while the participant opens its exposed flap and marks a retained intersection. Physical stylus feel and the remote Surface pilot remain operator checks.

```bash
node scripts/test-social-layers.mjs 18880 "$test_secret" "$D_PYTHON" "$smoke/layered-preview.png"
```

Cloud verification matched 1,000 post-fork autonomous decisions and the final scientific checkpoint bit for bit against the genuinely pinned Stage 2.6 runtime, including eight optimizer steps. The authenticated browser fold changed one facet into two, and the painted polygon coordinates matched the canonical accepted release. The committed episode contained 250 autonomous learning targets and 50 human primitives. The human targets were excluded from Bayesian and neural updates, and all 32 accepted-gesture primitives qualified for retrieval after commit. The browser lease test preserved ten gestures with five autonomous decisions between each, and interrupted acknowledgement recovery kept the orphaned primitive outside the catalogue. The standalone suite passed 66 browser tests, including its existing pen fixtures.

## Update an existing private D lifetime

Use the backup and checkout steps below, then follow the [storage policy authorization and unit installation procedure](CLYDIE-SOCIAL-STORAGE.md#start-from-the-latest-committed-checkpoint) before activating the new checkout.

Use this procedure for a separately authorized operator update after review. The existing signed-off lifetime target, milestones, pilot secret, loopback port, Python environment and data directory carry forward. Save the pre-deployment environment and revision for recovery. The existing writer lock protects the stopped snapshot. Keep the previous checkout available as the source of the old interface assets and for validating the pre-deployment backup.

### Build the reviewed checkout

```bash
umask 077
old_checkout="$HOME/clydie-code/social"
new_checkout="$HOME/clydie-code/social-271"
run="$HOME/clydie-runs/social"
envfile="$HOME/.config/clydie/social.env"
# Set reviewed_revision to the full reviewed commit before executing this command.
git -C "$old_checkout" worktree add --detach "$new_checkout" "$reviewed_revision"
. "$envfile"
(cd "$new_checkout" && npm ci && npm run worldmodel:build && npm run social:build)
```

Complete the disposable verification in the new checkout first. The following commands stop the D service and back up the committed boundary. Run them only after authorizing the production update. The backup parent must have room for an independent copy.

```bash
systemctl --user stop clydie-social.service
if systemctl --user is-active --quiet clydie-social.service; then exit 1; fi
boundary=$(mktemp -d "$HOME/clydie-backups/stage271.XXXXXX")
snapshot() {
  flock -n 9 || return
  cp -a --reflink=auto "$run" "$boundary/lifetime" || return
  (cd "$run" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum) > "$boundary/lifetime.SHA256"
  (cd "$boundary/lifetime" && sha256sum -c "$boundary/lifetime.SHA256")
}
snapshot 9<>"$run/.writer.lock" || exit 1
cp -p "$envfile" "$boundary/social.env"
git -C "$old_checkout" rev-parse HEAD > "$boundary/previous-revision"
git -C "$new_checkout" rev-parse HEAD > "$boundary/interface-revision"
(cd "$new_checkout" && sha256sum .worldmodel-build/index.js .social-build/{index.html,pilot.js,pilot.css}) > "$boundary/interface.SHA256"
```

Verify the copied journal and record its lineage and catalogue counts. Validate the pre-deployment plan in both checkouts against the copy. Both plan commands exercise the checkpoint and replay checks without advancing the copy. Require both to report the latest committed generation and `recoveryRequired: false`. This comparison covers the backup's plan before the storage authorization.

```bash
"$CLYDIE_PYTHON" - "$boundary/lifetime" <<'PYTHON' > "$boundary/deployment-boundary.json"
import json, sqlite3, sys
from pathlib import Path
root = Path(sys.argv[1])
with sqlite3.connect((root / 'lifetime.sqlite3').as_uri() + '?mode=ro', uri=True) as db:
    if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise SystemExit('SQLite integrity check failed')
    generation, digest, raw = db.execute('SELECT idx,state_hash,record FROM ledger ORDER BY idx DESC LIMIT 1').fetchone()
    requests = dict(db.execute('SELECT disposition,count(*) FROM social_requests GROUP BY disposition'))
    primitives = db.execute('SELECT count(*) FROM social_primitives').fetchone()[0]
print(json.dumps({'generation': generation, 'decisions': json.loads(raw)['decisions'], 'checkpointSha256': digest,
                  'lineage': json.loads((root/'lineage.json').read_text()),
                  'requestDispositions': requests, 'cataloguePrimitives': primitives}, indent=2))
PYTHON
verify_plan=("$CLYDIE_NODE" scripts/continual-lifetime.mjs --output "$boundary/lifetime"
  --python "$CLYDIE_PYTHON" --threads 2 --decisions "$CLYDIE_DECISIONS"
  --milestones "$CLYDIE_MILESTONES" --storage-mib "$CLYDIE_STORAGE_MIB"
  --min-free-mib "${CLYDIE_MIN_FREE_MIB:-1024}"
  --foundation "$CLYDIE_FOUNDATION" --bayes "$CLYDIE_BAYES" --temporal "$CLYDIE_TEMPORAL"
  --cache "$CLYDIE_CACHE" --stage15-cases "$CLYDIE_CASES" --validate-plan)
(cd "$old_checkout" && "${verify_plan[@]}") > "$boundary/previous-plan.json" || exit 1
(cd "$new_checkout" && "${verify_plan[@]}") > "$boundary/new-plan.json" || exit 1
cmp "$boundary/previous-plan.json" "$boundary/new-plan.json" || exit 1
```

### Activate the reviewed checkout

Complete the [storage policy authorization and unit installation](CLYDIE-SOCIAL-STORAGE.md#start-from-the-latest-committed-checkpoint) while D is stopped. Apply the working-directory drop-in to the reviewed D unit and start it from the existing lifetime directory under the newly authorized storage settings.

```bash
dropin="$HOME/.config/systemd/user/clydie-social.service.d"
install -d -m 700 "$dropin"
(set -o noclobber; printf '[Service]\nWorkingDirectory=%%h/clydie-code/social-271\n' > "$dropin/stage271.conf") || exit 1
systemctl --user daemon-reload
systemctl --user show clydie-social.service -p WorkingDirectory -p EnvironmentFiles
systemctl --user start clydie-social.service
journalctl --user -u clydie-social.service -n 30
```

Use the same private Tailscale SSH tunnel to `127.0.0.1:8787`, authenticate with the existing secret, and check the live interface and authorized storage policy. Solitary Clydie keeps her own checkout, unit and lifetime.

## Rollback and disaster recovery

Keep the latest committed experience for interface and worker rollbacks. Restoring the earlier backup is a separate disaster recovery decision.

### Interface-only rollback

Keep the Stage 2.7.1 worker, its systemd unit and working-directory drop-in, its authorized storage settings, and the current lifetime path. Replace only the three generated pilot assets with the matching Stage 2.7 files from the recorded previous revision. The worker loads these files at startup, so the swap requires a graceful D restart. Its journal, catalogue, evidence files and checkpoints stay at the latest committed boundary.

```bash
rollback_assets=$(mktemp -d "$HOME/clydie-backups/stage271-ui.XXXXXX") || exit 1
mkdir "$rollback_assets/stage27" "$rollback_assets/stage271" || exit 1
previous_revision=$(cat "$boundary/previous-revision") || exit 1
(cd "$new_checkout" && sha256sum -c "$boundary/interface.SHA256") || exit 1
for file in index.html pilot.js pilot.css; do
  git -C "$old_checkout" show "${previous_revision}:src/social/$file" > "$rollback_assets/stage27/$file" || exit 1
  cp -p -- "$new_checkout/.social-build/$file" "$rollback_assets/stage271/$file" || exit 1
done
systemctl --user stop clydie-social.service || exit 1
if systemctl --user is-active --quiet clydie-social.service; then exit 1; fi
for file in index.html pilot.js pilot.css; do
  cp -- "$rollback_assets/stage27/$file" "$new_checkout/.social-build/$file" || exit 1
done
systemctl --user start clydie-social.service
```

Reconnect through the private tunnel and sign in again. Confirm that the Canvas interface loads and D reports the same storage policy while continuing from its latest committed checkpoint. The old interface lacks the new tactile previews and the dedicated storage-exhaustion message. The Stage 2.7.1 worker still enforces admission limits. To restore the tactile playground, repeat the stop, copy and start steps using the saved `stage271` asset directory. A rebuild of the Stage 2.7.1 pilot also replaces the generated assets.

### Worker rollback

First stop D gracefully and take a fresh, independently verified copy of its **current** lifetime using the snapshot procedure above with a new destination. Evaluate the candidate worker only against a disposable copy of that snapshot.

1. Run the candidate's `--validate-plan` with the currently authorized decision target, milestones, budgets, scientific configuration and original input files. Require the latest committed generation and decision count, matching checkpoint and replay fingerprints, and `recoveryRequired: false`.
2. Separately verify that the candidate honors the recorded social storage policy, preserves committed journal records, catalogue eligibility and evidence fingerprints, and handles interrupted and orphaned requests correctly. Check every evidence version present, including compact evidence.
3. Rehearse a resume from the latest committed boundary and make a new commit on the disposable copy. Recheck journal dispositions and retained evidence with the [storage-aware verification procedure](CLYDIE-SOCIAL-STORAGE.md#verify-and-export). Only consider switching the production worker after the full compatibility check passes. Keep using the current lifetime directory and authorized plan.

The previous Stage 2.7 worker rejects the same-target storage authorization and predates the new social storage policy and compact evidence. Keep the Stage 2.7.1 worker on the current lifetime after this storage update.

### Disaster recovery

Use the independently verified pre-deployment backup when the newer lifetime cannot be recovered at its current boundary. Stop D and preserve the newer lifetime separately, including its ledger, checkpoints, journal and evidence, even if some files are damaged. Keep the original backup intact and restore a copy into a fresh directory outside the newer lifetime.

```bash
(cd "$boundary/lifetime" && sha256sum -c ../lifetime.SHA256) || exit 1
restored=$(mktemp -d "$HOME/clydie-runs/social-recovered.XXXXXX") || exit 1
cp -a --reflink=auto "$boundary/lifetime" "$restored/lifetime" || exit 1
(cd "$restored/lifetime" && sha256sum -c "$boundary/lifetime.SHA256") || exit 1
```

Validate the restored copy with the worker revision and environment recorded in `previous-revision` and `social.env`. Match the saved pre-deployment plan, checkpoint hash, generation and decision count before starting a separately authorized recovery worker. If using systemd, use the matching unit configuration and point its `--output` and `ReadWritePaths` at the restored path. Run only one D worker.

The restored run starts at the pre-deployment developmental boundary. It excludes later decisions, learning and social encounters. Those records remain in the separately preserved newer lifetime. The release provides no automatic way to merge them into the restored run.
