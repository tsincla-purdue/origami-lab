# Stage 2.8.2 — Opening and refolding

Stage 2.8.2 uses the Stage 2.8.1 learner and its action vocabulary. The host records the mechanical version as `opening-refold-v1`. Geometry, fold IDs, construction measures and gallery rankings stay on the host. Clydie receives the existing tactile and retinal observations.

| Invocation | Explicit unfold | Crease acquisition |
|---|---|---|
| `--stage281` | Original | Original |
| `--stage282 --mechanics baseline` | Original | Original |
| `--stage282 --mechanics resistance` | Two pulls | Original |
| `--stage282 --mechanics crease` | Original | Conditioned |
| `--stage282 --mechanics both` or `--stage282` | Two pulls | Conditioned |

All four Stage 2.8.2 settings collect the same measures. An activated checkpoint binds its mechanics and version. Resume with the same setting. The standalone playground uses its original mechanics.

## What the hand feels

With resistance enabled, the first valid explicit pull drops the previous grip or tracing contact, puts the hand at rest, and leaves the material and attempt history intact. The existing resistance event carries `unverified` while the primitive outcome is null. A failed pull reports the usual rejection or unverified outcome and retains the hand and any draft, snap or grip memory. The next pull by the same actor revalidates the original target. Each accepted opening consumes one active fold. Release can let the tension settle from idle. Another action settles the flap before executing. Dragging a flap open still uses the existing release checks.

A complete same-sheet handoff carries the target and its actor. Fresh paper, an interrupted handoff, an invalid target and a transfer between the visitor and Clydie clear tension. Native and retrieved proposals belong to the same autonomous actor. The shared pilot displays “Flap under tension,” “Pull again,” and “Let settle.” A visitor with a gesture available can make that second choice within the same turn. Each press counts as an ordinary gesture.

Conditioned corner drags first use ordinary snap selection. An additional candidate can come from a positive-length portion of a real crease exposed on the selected packet. The host clips material creases to facets and removes upper-layer coverage before offering that axis. The extra acquisition band is 1.10 times the original threshold. The original release threshold applies to a held axis, and the ordinary opening, point and line candidates retain their acquisition priority. The normal solver and validation path still decide whether the released fold is legal.

## Construction measurements and gallery

The lifetime ledger samples depth after every completed autonomous decision and records accepted operations in their verified order, with human operations attributed separately. Fold exposures and folded bouts use autonomous decision differences, including time spent under another active fold. A fold surviving the last sample is censored one decision beyond it. The ledger records depth transitions after reaching one, folded-start opportunities, individual first-pull follow-through, snap events and completed or censored durations. Starting flat, the ledger checks the depth sum, exposure sum and fold balance when a sheet ends.

Crease reuse is measured on the original material sheet. The evaluator merges duplicate and overlapping collinear segments, measures positive-length overlap against the pre-action creases, and tracks overlap with hinges that have already been opened. Line distance and minimum overlap length both use `1e-8` sheet units. Partial overlap keeps its fraction. The evaluator distinguishes openings committed on release from explicit openings.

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

## Disposable verification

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
