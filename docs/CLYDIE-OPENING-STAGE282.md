# Stage 2.8.2 — Opening and refolding

Stage 2.8.2 uses the Stage 2.8.1 learner and its action vocabulary. The reviewed hinge correction uses `opening-refold-v2`. Geometry, fold IDs, construction measures and gallery rankings stay on the host. Clydie receives the existing tactile and retinal observations.

| Invocation | Explicit unfold | Crease acquisition |
|---|---|---|
| `--stage281` | Original | Original |
| `--stage282 --mechanics baseline` | Original | Original |
| `--stage282 --mechanics resistance` | Two pulls | Original |
| `--stage282 --mechanics crease` | Original | Conditioned |
| `--stage282 --mechanics both` or `--stage282` | Two pulls | Conditioned |

All four Stage 2.8.2 settings collect the same measures. An activated checkpoint binds its mechanics and version. Resume with the same setting and version. The new runner rejects a live `opening-refold-v1` checkpoint. Saved episodes with `opening-refold-v1` mechanics still replay under those rules. Tactile trajectories that carry an arm without a version field also replay as `opening-refold-v1`. Stage 2.8.1 and the standalone playground keep their original mechanics.

## What the hand feels

With resistance enabled, the first valid explicit pull drops the previous grip or tracing contact, puts the hand at rest, and leaves the material and attempt history intact. The existing resistance event carries `unverified` while the primitive outcome is null. A failed pull reports the usual rejection or unverified outcome and retains the hand and any draft, snap or grip memory. The next pull by the same actor revalidates the original target. Each accepted opening consumes one active fold. Release can let the tension settle from idle. Another action settles the flap before executing. Dragging a flap open still uses the existing release checks.

The first pull counts as a completed decision with zero material changes and zero failures. The offline repeated-failure measure still counts failed pulls and grips. Releasing tension adds no accepted material transformation.

A complete same-sheet handoff carries the target and its actor. Fresh paper, an interrupted handoff, an invalid target and a transfer between the visitor and Clydie clear tension. Native and retrieved proposals belong to the same autonomous actor. The shared pilot displays “Flap under tension,” “Pull again,” and “Let settle.” A visitor with a gesture available can make that second choice within the same turn. Each press counts as an ordinary gesture.

Conditioned corner drags first use ordinary snap selection. An additional candidate can come from a positive-length portion of a real crease exposed on the selected packet. The host clips material creases to facets and removes upper-layer coverage before offering that axis. The extra acquisition band is 1.10 times the original threshold. The original release threshold applies to a held axis. When an eligible opening takes precedence on that axis, gesture selection excludes the competing crease and retires its lock. Other axes keep their normal snap competition. The normal solver and validation path still decide whether the released operation is legal.

For all four v2 arms, after snap selection the host checks the resolved axis, moving side and complete facet packet against the active flap. A match uses the existing reversal preview and commit, even when the pointer stops outside the raw opening radius or retreats with a crease lock held. The opening checks still enforce obstruction and reversal order. A different packet on the same line remains a separate fold interpretation. An accepted reversal restores the prior mesh, removes one active fold and retains the crease.

## Construction measurements and gallery

The lifetime ledger samples depth after every completed autonomous decision and records accepted operations in their verified order, with human operations attributed separately. Fold exposures and folded bouts use autonomous decision differences, including time spent under another active fold. A fold surviving the last sample is censored one decision beyond it. The ledger records depth transitions after reaching one, folded-start opportunities, individual first-pull follow-through, snap events and completed or censored durations. Starting flat, the ledger checks the depth sum, exposure sum and fold balance when a sheet ends.

Crease reuse is measured on the original material sheet. The evaluator merges duplicate and overlapping collinear segments, measures positive-length overlap against the pre-action creases, and tracks overlap with hinges that have already been opened. Line distance and minimum overlap length both use `1e-8` sheet units. Partial overlap keeps its fraction. The evaluator distinguishes openings committed on release from explicit openings.

In 2.8.2 the per-source social report and autonomous behavior totals count verified folds, openings and flips at their committing decision. A release opening is credited to the source of that release even when the grip started in another episode or with another actor. Learning still uses the existing transformation flags.

The report links to compact experiment prefixes through the retained operations. Up to 12 distinct sheets are selected by greatest active depth and four additional sheets by distinct crease segments made in one fold. The earliest occurrence wins ties. A depth winner's crease candidate is kept as an alternate so it can fill a crease slot if the sheet is displaced. Published entries, alternates and files needed for checkpoint fallback share a 32 MiB compressed budget. Insufficient gallery or storage headroom is recorded as a skip. Use `--no-construction-gallery` to stop new admissions while continuing to collect the same measures. The ordinary specimens are retained by their existing policy. This selected gallery cannot estimate frequencies. To open a gallery entry, decompress its `.json.gz` to JSON and import it in Origami Lab.

## Operator note

1. Verify that the stopped Stage 2.8.1 checkpoint is generation 12000 at 3,000,000 decisions and that the paper policy will start fresh. Make four independent copies of that same stopped lifetime, including its social lineage, catalogue and original inputs.
2. Use the existing extension authorization on each copy with its recorded plan and the approved target. If the recorded cap is 3,000,000, an extension to 3,050,000 uses `--authorize-extension --from-decisions 3000000 --decisions 3050000`. Keep the original scientific settings and the authorized paper lifetime of 2,500 decisions.
3. Build with `npm run worldmodel:build` and `npm run social:build`. Use one of the four mechanical settings per copy. Keep social recall on and omit the pilot secret and listener. A representative command, with the original paths and plan options supplied, is

   ```sh
   node scripts/continual-lifetime.mjs --output "$arm_copy" --stage282 --mechanics "$arm" \
     --social --invitations-disabled --paper-decisions 2500 --decisions 3050000 \
     --foundation "$foundation" --bayes "$bayes" --temporal "$temporal" --cache "$cache" \
     --stage15-cases "$stage15_cases"
   ```

4. Inspect the opening opportunities and actual responses, refolds, fresh axes, time folded without an opening and retained constructions from early and late sheets. The proposed four 50,000-decision pilots and any Stage 3 planning require separate review.

### Back up and restore gallery files

Keep the entire `constructions/` directory with each stopped lifetime backup or copy, together with its ledger, generations and replay files. This includes alternates and files reachable only from the previous committed generation. Selected entries and alternates are checkpoint dependencies. A missing file shared by both generations can prevent either from loading.

Keep the worker stopped during recovery. Find the missing `constructions/<digest>.json.gz` named by the generation scan. Restore the exact compressed file from a verified backup of the same lifetime. Compare its byte count and compressed SHA-256 with the recorded `compressedBytes` and `compressedSha256` or the backup manifest. The SHA-256 of the decompressed JSON must equal `<digest>`. Then run the existing `--validate-plan` operation with the lifetime's authorized settings and original inputs. Confirm that `verifiedCheckpointGenerations` lists both expected generations and `recoveryRequired` is `false` before resuming. If the file is unavailable, use the existing full-lifetime restore from a complete verified backup.

## Active hinge review checks

These are samples spaced by `.001` on a unit square at step `.01` and 400 pixels per unit. The first drag is `(1, 0)` to `(0, 0)`. The second starts at `(0, 0)` and ends at `(x, 0)`.

| Version and arm | Genuine second fold | Flat counted as depth two | Verified drag opening |
|---|---|---|---|
| 2.8.1 throughout, plus baseline and resistance at `197a299` | `.945–.959` | `.960–.967` | `.968–.980` |
| Crease and both at `197a299` | `.945–.956` | `.957–.967` | `.968–.980` |
| v2 baseline and resistance | `.945–.959` | None in sweep | `.960–.980` |
| v2 crease and both | `.945–.956` | None in sweep | `.957–.980` |

The v2 baseline deliberately diverges from 2.8.1 when a proposed fold exactly reverses the active flap. The first changed committed operation in the baseline sweep was decision six at `.960`, at motor record 200. Both disposable baseline continuations, with and without gallery collection, matched the pinned 2.8.1 run through 2,510 decisions and a fresh-sheet crossing. Motor, tactile, retinal, forecast, paper and decoded learned state all matched in that run.

On the reviewed head the both arm at `.958` and on the retreat from `.958` to `.945` recorded two active folds. Two explicit pulls then restored the half-fold. With v2 each path commits one fold and one drag opening, finishes flat with one retained crease, and preserves the flat sheet on later pulls. The original `.980` opening, a release and retreat after saved-grip resume, a distinct packet on the same hinge, and refusals for a covered or out-of-order opening also passed. The shared pilot reproduced the `.958` failure on the reviewed head and verified preview, host commit and motor replay with v2. The four v2 galleries reopened the first fold at depth one. The saved v1 capture still replays and its former depth-two specimen still imports.

The disposable social lifetime exercised native, retrieved and human releases at `.958`. After resuming with a held grip, one retrieved release opened, one native release folded, and one human release opened. The ledger and the social report agreed, and the autonomous total was one fold and one opening. The new runner rejected a v1 checkpoint copy before play.

The sweep measures controlled landings. It gives no estimate of how often a reversal was misclassified in trained play. Verification used disposable fixtures and preserved the prior results.

The hinge revision passed 306 TypeScript tests, 83 world-model Python tests, 11 independent material-audit tests and 66 Playwright tests. Type checking, both runner builds and the dedicated shared-pilot browser fixture passed.

## Earlier PR #67 correction checks

The six-action unit-square fixture uses the runner's interpolated moves at step `.01` and 400 pixels per unit. The second drag lands at `(.98, 0)`. Each table entry gives the release result, final active depth and gallery peak depth.

| Arm | Reviewed `6a4f4dc` | Revised |
|---|---|---|
| Baseline | `unfold` / 0 / 1 | `unfold` / 0 / 1 |
| Resistance | `unfold` / 0 / 1 | `unfold` / 0 / 1 |
| Crease | `packet-fold` / 2 / 2 | `unfold` / 0 / 1 |
| Both | `packet-fold` / 2 / 2 | `unfold` / 0 / 1 |

The revised arms each committed one fold and one drag opening, finished on the original flat material with one retained crease, and reopened the archived first fold. The `(.958, 0)` to `(.98, 0)` path retired the conditioned lock after a saved-grip resume, in the direct hand test and in the shared pilot's pointer preview and commit. Verified motor replay matched the resumed outcome. The opened crease still captures a refold at `(.042, 0)` and a fresh fold remains reachable at `(.046, 0)`.

The `pull`, `opened`, `impossible` fixture saved failure flags `[false, false, true]`. A cancelled pull followed by another pull in the same tactile context produced zero repeated unsuccessful actions in the offline analysis. At `(.98, .006)`, all four arms preserved the existing learning flags and distinguished the fold from the opening. On a disposable social lifetime, a native release opened in the first capture. In the resumed capture, a retrieved release opened from the saved grip, a native release folded and a human release opened. The resumed autonomous total was one fold and one opening, and the construction ledger separately counted the human opening.

The recovery fixture removed a gallery file shared by two real checkpoints, tested both a selected entry and an alternate, and verified that each exact restoration made both generations readable again.

The two baseline copies again matched the pinned Stage 2.8.1 result over 2,510 decisions, including the fresh-paper crossing and decoded learned state. The four-fold fixture again reopened the archived peak at eight facets and seven crease segments after the excursion returned to flat.

The revision passed 300 TypeScript tests, 83 world-model Python tests, 11 independent material-audit tests, and 66 Playwright tests. Type checking, the world-model and social builds, and the dedicated shared-pilot browser fixture passed. Verification used disposable inputs. The private production checkpoint and recordings were unavailable.

## Initial implementation verification

- Passed 293 TypeScript tests, 81 Python tests and 66 Playwright browser tests. Both the world-model and shared-pilot builds passed.
- The 2,500-decision Stage 2.8.1 parent used seed 17, one Python thread, 250-decision episodes, one optimizer step every four episodes, a 1,000-decision replay capacity and test weights. The merged `045eeca` checkout and two baseline copies matched motor, tactile, retinal, forecast and material fingerprints and decoded learned state for 2,510 continuation decisions through a fresh-paper crossing. The baseline copies had the gallery enabled and disabled.
- Each nonbaseline arm ran through 500 continuation decisions and an optimizer boundary on the same inputs. The short arms had no accepted folds, so they provided no spontaneous first-pull or refold evidence. The independent controlled run supplied a fold, a pending first pull at the 250-decision handoff, a retrieved second pull, a failed pull while holding the flat creased sheet, a visible return and a refold with complete hinge reuse. Interruption and restart matched the uninterrupted checkpoint and forecasts. The blind move and failed pull each supplied zero visual updates. The next available preview supplied one.
- The normal shared browser verified the tension indication, cancellation, the second press, and actor transfer before any visitor primitive. The controlled geometry fixture reconstructed the four-fold peak with eight facets and seven crease segments, then returned to flat. The archived prefix reopened at depth four. The excursion accounted for 16 fold-exposure samples, and a separate held-fold fixture counted the final censored sample across a resume.
- The two-crease sweep on each face reproduced the first axis for `j = −4 … 1` and recorded 15 snapped landings. The pristine comparison gave identical behavior between the two settings. In the half-fold sweep at 400 pixels per unit, the ordinary 8-pixel axis acquisition widens to 8.8 pixels on the exposed crease. Landings at `x = .041, .042, .043` newly refolded, while `.046` made a fresh fold. The added width is approximately .004 sheet units at the landing, or .002 at the axis. The retained snap dropped outside the original hysteresis band and could be reacquired.

| Arm | Decisions | Folds | Openings | Peak | Worker CPU ms/decision | Peak worker RSS | Final checkpoint | Gallery bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 2,510 | 1 | 1 | 1 | 42.1 | 559 MiB | 3.44 MiB | 882 |
| Baseline, gallery disabled | 2,510 | 1 | 1 | 1 | 45.0 | 558 MiB | 3.44 MiB | 0 |
| Resistance | 500 | 0 | 0 | 0 | 49.5 | 523 MiB | 3.51 MiB | 0 |
| Crease | 500 | 0 | 0 | 0 | 45.8 | 527 MiB | 3.52 MiB | 0 |
| Both | 500 | 0 | 0 | 0 | 50.0 | 522 MiB | 3.51 MiB | 0 |

Worker CPU measures capture time. The two final baseline checkpoints differed by 256 bytes for the retained gallery entry. The geometry archive used 2,604 compressed bytes including its alternate. These are disposable Linux fixture measurements. The private three-million-decision checkpoint and production recordings were unavailable.

Run `npm test`, `python -m unittest discover -s worldmodel -t .`, and `npm run test:browser` for the existing suites. Build both runners before the dedicated shared check with `node scripts/test-stage282-pilot.mjs`. Set `WORLDMODEL_PYTHON` to the interpreter with the repo's Python dependencies. Set `ORIGAMI_CHROMIUM_PATH` when using an installed Chromium. The deterministic geometry and handoff sequences are in [the Stage 2.8.2 tests](../tests/stage282.test.ts).

The disposable runner comparison used `--threads 1 --seed 17 --episode-decisions 250 --paper-decisions 2500 --decisions 5010 --train-every 4 --optimizer-steps 1 --replay-decisions 1000 --trace-every 1 --skip-diagnostics` with the test inputs. The existing capture-interruption hook stopped the parent before committing episode 11 at 2,500 decisions. The resistance, crease and both copies stopped before committing episode 13. The two baseline copies and the merged checkout continued to 5,010.
