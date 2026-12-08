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

For the sustainable evidence update, use the backup and checkout steps below, then follow the [storage policy authorization and deployment procedure](CLYDIE-SOCIAL-STORAGE.md#start-from-the-latest-committed-checkpoint) before restarting D.

Use this procedure for a separately authorized operator update after review. The existing signed-off lifetime target, milestones, service environment, pilot secret, loopback port, Python environment and data directory carry forward. Record the interface boundary in a private directory outside the lifetime. The existing writer lock protects the stopped snapshot. Keep the old checkout available for rollback.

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

Verify the copied journal and record its lineage and catalogue counts. Validate the same approved operational plan in each checkout against the copy. Both plan commands exercise the checkpoint and replay checks without advancing the copy.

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
  --foundation "$CLYDIE_FOUNDATION" --bayes "$CLYDIE_BAYES" --temporal "$CLYDIE_TEMPORAL"
  --cache "$CLYDIE_CACHE" --stage15-cases "$CLYDIE_CASES" --validate-plan)
(cd "$old_checkout" && "${verify_plan[@]}") > "$boundary/previous-plan.json" || exit 1
(cd "$new_checkout" && "${verify_plan[@]}") > "$boundary/new-plan.json" || exit 1
cmp "$boundary/previous-plan.json" "$boundary/new-plan.json" || exit 1
```

After the backup and validation pass, update only the D service's working directory. Retain its existing service environment and data path. Start it at the recorded boundary under the separately approved operator plan.

```bash
dropin="$HOME/.config/systemd/user/clydie-social.service.d"
install -d -m 700 "$dropin"
(set -o noclobber; printf '[Service]\nWorkingDirectory=%%h/clydie-code/social-271\n' > "$dropin/stage271.conf") || exit 1
systemctl --user daemon-reload
systemctl --user show clydie-social.service -p WorkingDirectory -p EnvironmentFiles
systemctl --user start clydie-social.service
journalctl --user -u clydie-social.service -n 30
```

Use the same private Tailscale SSH tunnel to `127.0.0.1:8787`, authenticate with the existing secret and check the displayed live revision. For an interface rollback, stop D, retain a snapshot of its current boundary, move the working-directory drop-in to the private record and reload the unit. Revalidate the current lifetime from the old checkout before restarting. This preserves experience and catalogue entries collected after the update. The original backup is an independent recovery copy. Solitary Clydie keeps her own checkout, unit and lifetime.
