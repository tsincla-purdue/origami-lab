# Review the 500-sheet continuation

Use a separate checkout on the Linux server, Node 24+, and the original Clydie Python environment. Leave the stopped `~/clydie-runs/stage35-grow` directory and its private checkout intact. The default new directory is `~/clydie-runs/stage35-joint`. Supply the actual frozen Guided report as `CAL`.

## Review only

```sh
npm ci
npm run worldmodel:build
python -m unittest worldmodel.test_continue35
CAL=/absolute/path/to/calibration.json
python -B -m worldmodel.continue35 preflight --calibration "$CAL"
python -B -m worldmodel.continue35 smoke --calibration "$CAL"
```

Preflight takes a shared lock, reads SQLite in immutable mode and writes no run files. It checks the 3M anchor, original plan, 400-sheet receipt, evidence history, last two checkpoints and their replay, five frozen inputs, social settings and calibration. Compare the printed generation, checkpoint, physical count and optimizer steps with the server receipt. Review the copy size and free space in bytes. The inherited lifetime quota includes a 4,096 MiB cap for the existing optional thought archive. The free-space check allows for the full quota and frozen inputs. Actual evidence growth can still exhaust the quota.

The expected calibration digest is `e3192758979377434f099c1f93cab588122bfbebd457d4965ae9921863eda28b` over the calibration object. The fork writes an explicit empty exclusion list bound to the parent checkpoint because it starts with no personal memories. For an existing exclusion file, pass `--exclusions FILE` on preflight, smoke and start. It must match this checkpoint and pass the Stage 3.3 checks. A different parent, encoder, rules or calibration stops the operation.

Smoke uses an independent temporary copy and removes it on exit. Expect `B = 1,000,250`, `B = M + I`, 400 completed sheets and `physical = 3,000,000 + M`. No particular behavior or spontaneous pursuit is required. Check the printed modes and ensure the parent receipt and checkpoint hashes remain unchanged. Neither the production receipt nor the calibration is shipped with the repository.

## Operations after review

Run these commands separately. Start creates a new directory and launches play. Status reads the latest published view. Resume uses the fork's saved inputs and binding. For other locations, use `--parent DIR` for the grow directory and `--output DIR` for the continuation directory. Use the same output on status and resume.

```sh
python -B -m worldmodel.continue35 start --calibration "$CAL"
python -B -m worldmodel.continue35 status
python -B -m worldmodel.continue35 resume
```

Keep the continuation checkout at the Git commit printed as `sourceRevision` during preflight. The launcher checks for local changes to `worldmodel/`, `scripts/`, `src/` and the npm manifests. Resume requires the same commit, and the worker also verifies the compiled engine. Keep logs and run files outside these source directories.

The fork's `summary.json` remains the original 400-sheet receipt used for verification. After the production endpoint checks pass, the launcher writes `joint-summary.json` atomically with the final counters, parent and checkpoint hashes, source revision, continuation digest, final episode evidence hash and cumulative inspection totals. Use `status` for progress.

The copy keeps its social catalogue identity and the inspection experiment identity. The separate `continuation.json` binding is recorded in each new checkpoint and ledger row. The worker restores the physical policy, replay, optimizer, RNGs and learned eye. It creates empty Full memory, Full thought with the 3.3b profile (0.352 view-to-touch input scale and three 0.20 cutoffs), then Guided pursuit at the same physical boundary. A restart restores those states. Damaged committed generations require review.

The host charges both kinds of inspection switch. Only completed movements advance the physical clock. A sheet closes every 2,500 paid choices, including across short episodes. The existing extension journal needs a physical upper bound of 5,250,000. The actual stop is **2,250,000 cumulative paid choices and 900 completed sheets**, regardless of generation or switch count.

For disagreements, compare `lineage/evidence35` events with the matching physical decision in the thought archive and retained replay. After social and personal expansion, the original bounded inspection adjustment supplies the scores to ordinary selection, Full and Guided. The event's `rank.proposal` is the adjusted maximum. Its `action` is the final selection. Only completed actions receive feedback. New `changed` counts describe proposals, and `changedScored` requires that the proposed move actually ran.
