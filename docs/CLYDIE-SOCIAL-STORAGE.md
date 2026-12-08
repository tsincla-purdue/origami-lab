# Clydie social evidence storage

## Legacy dependency audit

Stage 2.7 permanently pinned nine files for each episode with human participation. Training consumes verified autonomous segments from the rolling experience cache. Checkpoints refer to those cache fingerprints and preserve the model, optimizer, RNG and replay state. Retrieval builds its catalogue from eligible committed `social_requests`, `social_primitives` and `social_episodes` rows. It reads the primitive action, context and completion state, subject to the existing hash and disposition checks. None of the nine pinned files is a model, optimizer, replay or catalogue input.

| Legacy file | Use and retained information |
| --- | --- |
| `episode.json.gz` | Canonical TypeScript motor replay with initial material and motor state, ordered commands and feedback, decision boundaries and source labels, material attempts and final state. Keep it for exact replay. |
| `worldmodel.json.gz` | Per-decision policy and neural diagnostics, including human forecasts and intervention boundaries. The legacy browser verifier reads it. Source attribution, material outcomes and human learning-boundary records are available in the canonical episode and journal. Detailed historical predictions and candidate diagnostics cannot be regenerated from a later checkpoint. |
| `experiment.json.gz` | Standalone material experiment duplicated in `episode.json.gz`. Its initial state, attempts and final state remain available through the canonical episode. |
| `retina.json.gz` | Retinal schedule seed, format, counts and digest. Keep it for deterministic camera reconstruction and verification. |
| `retina.bin.gz` | Exact scheduled retinal observations. Canonical replay reproduces these byte for byte for a verified episode. The legacy verifier compares against the stored bytes. Orphaned observations without a complete replay require their journal records. |
| `experience-verified.json.gz` | Independently projected tactile and motor observations, including the transform labels used for analysis. Keep it as a lossless observation record that survives rolling replay expiry. |
| `projected.json.gz` | Staged projection from the live TypeScript bridge. Commit checks it against canonical replay. The verified projection and canonical episode preserve the accepted observation sequence and any partial material execution. |
| `sources.json.gz` | Source labels, completed transition count and per-predictor forecast digests. The legacy verifier reads its source labels. Digests are historical measurements that can be checked against sampled predictions but cannot be inferred from a later checkpoint. |
| `predictions.pt` | The paired pre-outcome neural prediction archive. Training and retrieval never read it. These predictions are irreplaceable after the pre-episode model state expires. Preserve the full archive in sampled specimens. |

Legacy directories and database rows retain their original filenames, bytes and SHA-256 fingerprints. New formats are forward-only. Research exports preserve original evidence and its journal dispositions.

## What survives the rolling archive

New committed encounters use evidence version 2. Each bundle contains the canonical episode, verified tactile projection, retinal schedule and hashes, and source record. The source record includes autonomous training ranges, the pre-outcome forecast digests and measured scalar errors, and the catalogue IDs and index metadata for selected social offers. The ledger retains source-stratified sensory, behavioral, transformation, prediction-error and retrieval aggregates and fingerprints for the initial and final material states. Material outcomes and rejected attempts are part of the canonical record.

The journal retains requested primitive sequences, independently hashed primitive records, encounter and revision IDs, observations, learning-boundary records, and dispositions. It stores retinal frame digests in place of repeated frame bytes and stores the forecast digests in place of dense forecasts. For committed episodes, the verifier reconstructs the retinal frames and matches their hashes. For interruptions without a complete canonical episode, the journal preserves what was acknowledged, including any available observation and frame digest. Exact scene or retinal replay requires a complete canonical episode. Orphaned journal records remain ineligible for retrieval.

The first qualifying episode in each of ten fixed 100,000-autonomous-decision windows from the social fork anchor gets a full specimen for each of five strata. An episode can satisfy several strata and uses one specimen directory.

- A completed human primitive.
- An accepted human material transformation.
- An autonomous selection also offered by the social catalogue, including overlap with native actions.
- A completed exclusive information-gain selection from the social catalogue.
- An accepted autonomous transformation later in an episode after a human primitive.

The new schedule adds at most 50 specimens. Existing milestone, periodic, human-free and retrieval-midpoint schedules still apply. Full prediction tensors and the pre-episode adaptive model survive in the sampled specimens. Analyses of behavior, realized scalar prediction errors, intervention boundaries and source-specific outcomes can use every compact record. Counterfactual candidate comparisons and reanalysis of dense neural predictions require a sampled or surviving rolling trace.

## Capacity and accounting

SQLite `dbstat` counts allocated pages for the social request and primitive tables and their indexes. It separately counts the eligibility, episode, configuration and deployment-policy tables and their indexes. Remaining pages, including the inherited ledger, other metadata and SQLite overhead, contribute to total lifetime storage only. Free SQLite pages may be reused, so file size may stay flat as social page ownership grows. The lifetime total includes SQLite sidecars, temporary captures, and all permanent files. File totals count each inode once. A hard link shared by a rolling trace and a detailed social specimen is attributed to that specimen once. Physical free space uses the service account's available blocks. Directory metadata, filesystem allocation details and unrelated writers affect physical free space independently of the lifetime's logical byte count.

The admission check reserves 64 MiB of social headroom and 192 MiB of additional working space. A lease can contain at most 10 gestures of 32 primitives each, and the entire episode is capped at 32,768 motor commands. The social reservation covers the primitive journal, compact evidence, and any newly selected detailed specimen. The working reservation covers capture projections, retinal buffers written to disk, replay, the new checkpoint and SQLite transaction files. These are operating margins rather than a guaranteed bound on all material geometries or external disk writes. After admission the worker preserves the encounter through commit even when its measured social cost exceeds the estimate. Future invitations recheck the limits. Autonomous episodes continue while the ordinary lifetime and filesystem safeguards permit them.

`status.json` reports the social allowance and its journal, catalogue, pinned evidence and detailed specimen components, the total lifetime allowance, free bytes, both reserves and the binding constraint. The estimated remaining encounters use the recorded compact encounter count, pinned compact bytes and measured journal, catalogue and detailed specimen usage. The estimate is conservative while legacy journal pages make up a large fraction of that history. The public pilot only displays a short explanation of the storage limit.

## Start from the latest committed checkpoint

Use the stopped and verified backup procedure in the [Stage 2.7.1 deployment guide](CLYDIE-SOCIAL-STAGE271.md#update-an-existing-private-d-lifetime). Keep the old service stopped while approving the new plan and storage policy. Run from the clean reviewed checkout, with the existing private environment and model artifacts. The example keeps the two-million-decision target, existing milestones, scientific configuration and 1 GiB free-space floor. The authorization plan uses the previously authorized decision target as `--from-decisions`.

```bash
test "$CLYDIE_DECISIONS" = 2000000 || exit 1
policy_args=("$CLYDIE_NODE" scripts/continual-lifetime.mjs --output "$run"
  --python "$CLYDIE_PYTHON" --threads 2 --decisions "$CLYDIE_DECISIONS"
  --milestones "$CLYDIE_MILESTONES" --storage-mib 12288 --social-storage-mib 4096 --min-free-mib 1024
  --foundation "$CLYDIE_FOUNDATION" --bayes "$CLYDIE_BAYES" --temporal "$CLYDIE_TEMPORAL"
  --cache "$CLYDIE_CACHE" --stage15-cases "$CLYDIE_CASES")
(cd "$new_checkout" && "${policy_args[@]}" --check-extension --from-decisions "$CLYDIE_DECISIONS") || exit 1
(cd "$new_checkout" && "${policy_args[@]}" --authorize-extension --from-decisions "$CLYDIE_DECISIONS") \
  > "$boundary/storage-plan.json" || exit 1
(cd "$new_checkout" && "${policy_args[@]}" --authorize-social-storage) \
  > "$boundary/social-storage-policy.json" || exit 1
```

The same-target plan authorization requires a larger total budget and identical milestones. It appends to the existing plan journal. The separate social storage authorization records the lineage, decision count, generation, checkpoint SHA-256, source revision, policy revision and allowances in an append-only SQLite table. It leaves the existing lineage manifest, journal evidence and fingerprints intact. Running the same authorization twice uses the existing record.

Set `CLYDIE_STORAGE_MIB=12288`, `CLYDIE_SOCIAL_STORAGE_MIB=4096`, and `CLYDIE_MIN_FREE_MIB=1024` in the private social environment file. Install the reviewed [social systemd unit](../scripts/systemd/clydie-social.service) in the user unit directory, then [activate the reviewed checkout](CLYDIE-SOCIAL-STAGE271.md#activate-the-reviewed-checkout). Check `status.json` for the new policy and its recorded deployment boundary.

## Rollback and disaster recovery

Follow the shared [rollback procedures](CLYDIE-SOCIAL-STAGE271.md#rollback-and-disaster-recovery).

- [Interface-only rollback](CLYDIE-SOCIAL-STAGE271.md#interface-only-rollback) swaps only the pilot assets and restarts the Stage 2.7.1 worker on the latest committed lifetime with the current storage policy and evidence formats.
- [Worker rollback](CLYDIE-SOCIAL-STAGE271.md#worker-rollback) requires a successful resume rehearsal on a disposable copy under the current authorized plan, including the checkpoint, journal and all evidence formats. The previous Stage 2.7 worker rejects same-target storage authorization.
- [Disaster recovery](CLYDIE-SOCIAL-STAGE271.md#disaster-recovery) restores the independently verified pre-deployment backup into a fresh directory. The earlier boundary excludes subsequent experience. Preserve the newer lifetime separately.

## Verify and export

Use a stopped lifetime, a verified backup, or a completed research export. Both evidence versions can appear in the same source.

```bash
npm run worldmodel:build
node scripts/verify-social-evidence.mjs "$run"
"$CLYDIE_PYTHON" -m worldmodel.lifetime_longitudinal --lifetime "$run" --output "$inspection" --export inspection
"$CLYDIE_PYTHON" -m worldmodel.lifetime_longitudinal --lifetime "$run" --output "$research" --export research
(cd "$research" && sha256sum -c SHA256SUMS)
node scripts/verify-social-evidence.mjs "$research/lifetime"
```

The inspection export provides quick access to the analysis and selected evidence. The research export preserves the committed SQLite snapshot, all pinned evidence, the raw observations actually consumed, analysis configuration, input fingerprints, extension and deployment history, and source revision. The replay verifier needs only the snapshot and evidence tree. Keep these private because the journal records genuine human actions.

## Reproduce the sustained-play benchmark

Follow the [pinned Stage 2.6 disposable setup](CLYDIE-SOCIAL-STAGE27.md#disposable-linux-preflight) through creation of the 1,000-decision smoke ancestor and the `fork_fixture` and `plan` helpers. Use its verified, separate Python environments. The benchmark uses genuine worker commits, compact evidence publication, autonomous decisions, optimizer updates and catalogue queries. It sends fixture gestures through the ordinary lease and journal interfaces, with two gestures per lease and 24 autonomous decisions per episode to cover more episodes on CPU. The ordinary SQLite payload reproduces the production file's size class. The historical decision count and replay contents remain those of the smoke ancestor.

```bash
fork_fixture sustained
plan sustained 3400
"${d_python[@]}" - "$smoke/sustained/lifetime.sqlite3" <<'PYTHON'
import sqlite3
import sys

with sqlite3.connect(sys.argv[1]) as db:
    db.execute("CREATE TABLE benchmark_inherited_payload (payload BLOB)")
    db.executemany("INSERT INTO benchmark_inherited_payload VALUES (zeroblob(?))", [(4 * 1024 ** 2,)] * 150)
PYTHON
"${d_python[@]}" -m worldmodel.benchmark_social_storage "$smoke/sustained" "$smoke/storage-results" \
  "${d_env[@]}" "$node_bin" scripts/benchmark-social-storage.mjs --output "$smoke/sustained" \
  --python "$D_PYTHON" "${fixture_inputs[@]}"
node scripts/verify-social-evidence.mjs "$smoke/sustained"
```

The harness interrupts the first attempt after one primitive is durable and then restarts from the committed checkpoint. It samples total and temporary storage every 100 ms during the completed workload. The summary distinguishes compact evidence, social database growth, detailed specimens and total growth. Projections scale the measured permanent social growth and exclude the ordinary history and rolling working set. Use the production-shaped 250-decision browser fold fixture separately to calibrate archive sizes for longer encounters.

### Measured disposable results

| Measurement | Result |
| --- | ---: |
| Initial SQLite file | 629,903,360 bytes |
| Committed human-containing episodes and encounters | 100 episodes, 200 encounters |
| Human primitives and gestures | 900 primitives, 300 gestures |
| Workload | 100 traces, 84 accepted drag releases, 50 unsuccessful drags and 16 unverified drag releases, 4 accepted human unfolds, 6 human drag primitives on layered paper |
| Follow-up behavior | 423 autonomous transformations, 16 random exclusive selections, 49 exclusive information-gain selections, 203 overlapping selections |
| Interrupted journal | 1 orphaned partial request, excluded from the 900 eligible primitives |
| Pinned compact evidence | 5,469,322 bytes, averaging 54,693 bytes per episode and 27,347 per encounter |
| Social journal and catalogue allocation growth | 11,788,288 bytes, averaging 117,883 bytes per episode |
| Added detailed specimens | 3,441,157 bytes across two directories |
| Total lifetime growth | 70,968,431 bytes |
| Sampled peak temporary and transactional footprint | 3,103,218 bytes |
| Sampled peak total footprint | 730,786,702 bytes |
| Mean retrieval latency | 1.91 ms per query |
| Autonomous capture throughput | 29.38 decisions per second, including fixture gestures and journal writes |
| Peak resident memory | 678 MiB Python, 262 MiB Node, measured separately |
| Projected permanent social growth from 1,000 and 10,000 similar episodes | 165 MiB and 1.61 GiB, plus sampled specimens and existing history |

The production-shaped Chromium fixture repeated the same 250-autonomous-decision mixed episode under both retention formats. The canonical, tactile and retinal histories matched. Its nine legacy files used 8,740,476 bytes, and its four compact files used 632,295 bytes, a 13.8-fold reduction in pinned evidence. This single longer encounter also allocated about 420 KiB of journal pages. The two workloads illustrate the range that gesture count, decision budget and material history length can introduce in retention costs.

The no-visitor comparison ran Stage 2.6 revision `fa62aab2e8627fe074a32d55a5249c634c7a7ecb` from its own checkout and virtual environment, with imported world-model module paths verified. Four episodes matched from decisions 1,000 to 2,000, including motor, tactile, retinal and forecast fingerprints, replay, behavioral and prediction observations, and the complete final scientific checkpoint. The browser fold retained 50 human primitives while excluding all 50 from neural targets and Bayesian updates. The mixed-format deployment copy preserved all nine original file digests and passed the research export checks after authorizing a larger budget at the same decision target.

A separate fixture retained one rolling trace and one 250-decision replay episode. After the mixed fifth episode and two subsequent autonomous episodes, both rolling directories for episode five were retired, and canonical replay and journal verification still passed. In a browser fixture with an intentionally low social allowance, the invitation was disabled with the archive explanation while the worker finished another 250 autonomous decisions.
