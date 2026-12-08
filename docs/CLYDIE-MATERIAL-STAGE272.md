# Clydie Stage 2.7.2 configurable material persistence

The lifetime runner accepts `--paper-decisions 2500`. The default is `250`, which uses the Stage 2.7.1 fresh-sheet episode path and record format. Longer lifetimes accept positive multiples of 250 with the usual 250-decision computational episode. Each completed autonomous decision ages the paper by one. Human primitives have no effect on that counter. `status.json` and the lifetime report show the last committed sheet's age and limit, the configured limit, and whether the next episode replaces it. The authenticated pilot shows the live age for extended sheets.

## What crosses an episode boundary

| State | Boundary behavior |
| --- | --- |
| Material | Preserve the current geometry, orientation, layer order, folds, creases, and marks. Retain the ordered operations needed to open a previously folded flap or verify a mark. |
| Tactile hand | Restore the motor position, tracing contact or active grip, and snap hysteresis. Rebind the grip to replayed material and rebuild the physical preview. The browser mirror starts from the same material and hand checkpoint. |
| Initial observation | Render the carried sheet or active manipulation using the new episode's ordinary retinal sampling schedule. Seed the model with the real motor pose and last tactile reading. A human-caused observation can be a starting condition. Human actions and outcomes remain excluded as learning targets. |
| Episode-local model context | Reset the spatial maps, neural recurrent state and paired beliefs, familiarity counters, planner episode summaries, previous-action vector, and sensory notebook as before. The empty spatial map starts at the carried hand pose. A held grip's new manipulation map starts at that pose, while the physical grip stays at its original material anchor. |
| Learned state | Preserve the Bayesian posterior and RNG, adaptive and frozen model roles, optimizer state and replay. Continue to checkpoint each computational episode and train every four committed episodes with eight optimizer steps and the existing 50,000-decision replay capacity. |

A lease still follows the existing gesture quota, autonomous response intervals, and computational episode boundaries. A new episode resets its browser replay cursor and may begin on the same paper. Human interventions stay in the physical material until later actions modify them or the scheduled replacement occurs.

## Checkpoints, replay and limits

The committed generation holds the sheet's starting decision count, policy identity, compact construction recipe and hand checkpoint. A restart uses the last committed generation and its fingerprints. An interrupted capture is replayed from that committed material. The next episode's pinned record asserts its origin and end state against the same canonical motor replay used for ordinary traces.

Extended checkpoints and episode origins keep a single geometry snapshot and a bounded list of material operations, with intermediate states reconstructed by the geometry engine. Archived episodes also retain the new attempts' material states for longitudinal analysis. This repeats compact recipe prefixes in self-contained export records and avoids copying the full sequence of earlier geometric snapshots into each computational episode. The worker keeps two checkpoint generations, the existing bounded replay and trace sets, and a single live sheet. The browser fetches one computational episode's motor log in its existing paginated chunks.

The host still allows at most 32,768 motor commands per computational episode. It records per-episode trajectories, so there is no single trajectory buffer for the lifetime of a sheet. A motor or time limit can shorten an episode. The extended schedule still replaces the sheet at its exact autonomous decision limit, and learning still runs every fourth committed episode. In the ordinary full episodes, this is every 1,000 decisions.

Extended sheets allow 4,096 recorded construction attempts per sheet. The default retains its 256-attempt limit. The folding engine's 128-facet limit, other geometric validity checks, the experiment import size limit of 32,000,000 characters, and operator storage safeguards still apply. A sheet can reach a material limit before it reaches its configured age. At the history limit, further transformations return the existing history-limit outcome and tracing can continue. The supplied 2,500-decision workload did not reach the construction or command limit.

## Authorize a schedule for an existing lifetime

Stop the selected service gracefully and work from its reviewed checkout. Verify the current committed generation on a stopped copy using the existing [deployment and backup procedure](CLYDIE-SOCIAL-STAGE271.md#update-an-existing-private-d-lifetime). Keep the authorized run target, milestones, input files and storage settings. The paper authorization writes an append-only record with both paper lifetimes, the current decision count and generation, the checkpoint fingerprint, the source revision and the material reset policy. It leaves the cognitive and replay checkpoint intact.

For the social service, set `committed_decisions` to the verified current count, `run` to the existing D directory, and load its private service environment. Run these administrative commands from the reviewed checkout. The command's `--from-decisions` is the committed **decision count**, which may differ from the authorized lifetime target.

```bash
args=("$CLYDIE_NODE" scripts/continual-lifetime.mjs --output "$run"
  --python "$CLYDIE_PYTHON" --threads 2 --decisions "$CLYDIE_DECISIONS"
  --milestones "$CLYDIE_MILESTONES" --storage-mib "$CLYDIE_STORAGE_MIB"
  --min-free-mib "${CLYDIE_MIN_FREE_MIB:-1024}" --social-storage-mib "${CLYDIE_SOCIAL_STORAGE_MIB:-4096}"
  --foundation "$CLYDIE_FOUNDATION" --bayes "$CLYDIE_BAYES" --temporal "$CLYDIE_TEMPORAL"
  --cache "$CLYDIE_CACHE" --stage15-cases "$CLYDIE_CASES")
"${args[@]}" --paper-decisions 2500 --authorize-paper-lifetime --from-decisions "$committed_decisions" || exit 1
"${args[@]}" --paper-decisions 2500 --validate-plan
```

Install the matching reviewed unit and set `CLYDIE_PAPER_DECISIONS=2500` in that service's private environment file. The generic and social units default to 250. The pinned Stage 2.6 solitary unit keeps its existing invocation. Once separately authorized to resume the service, reload the unit and keep its current lifetime directory. The first episode under the new policy starts with a fresh sheet even if the earlier sheet had time remaining. An existing lifetime refuses a different configured value until an authorization is committed. A new disposable lifetime can select its initial value when created.

An older worker predates extended-paper checkpoints and compact construction recipes. Follow the [worker compatibility requirements](CLYDIE-SOCIAL-STAGE271.md#worker-rollback) before considering a rollback. To go back to 250 on the same current lifetime, authorize 250 with the Stage 2.7.2 worker at the latest verified boundary.

## Disposable verification

Use the four matching model inputs and a clean review checkout. Build the world model and the private pilot. Create separate disposable output directories as in the [pinned Stage 2.7 preflight](CLYDIE-SOCIAL-STAGE27.md#disposable-linux-preflight).

```bash
for paper in 250 1000 2500; do
  time node scripts/continual-lifetime.mjs --output "$smoke/paper-$paper" \
    --python "$D_PYTHON" --skip-diagnostics --decisions 2750 --paper-decisions "$paper" "${fixture_inputs[@]}"
done
```

Compare the 250-decision run with a pinned Stage 2.7.1 checkout run from its own working directory. Compare the motor, tactile, retinal, forecast and replay fingerprints, and the final cognitive checkpoint. For the 2,500-decision interruption check, run a second copy with `CLYDIE_TEST_INTERRUPT_CAPTURE=6`, then resume without the fault flag. Verify the interruption left 1,250 committed decisions and compare the resumed fingerprints and final checkpoint against the uninterrupted run.

Run the Stage 2.7.1 authenticated browser fold and learner verifiers on a disposable social run with an authorized longer schedule. The layered browser fixture additionally verifies a human fold and mark across a computational boundary, and the mirror tests verify a restored active grip and snap. Verification and benchmarks use disposable data only.

### Measured results

All three runs completed 2,750 autonomous decisions in eleven 250-decision episodes, with eight optimizer steps at decision 1,000 and another eight at 2,000. Peak RSS refers to the Python worker, and disk usage is the total committed lifetime footprint at the end of each disposable run. The host also ran verification jobs during parts of the benchmark, so elapsed times are descriptive rather than controlled throughput comparisons.

| Paper limit | Sheet starts | Most construction attempts on one sheet | Committed disk | Worker peak RSS | Elapsed |
| ---: | --- | ---: | ---: | ---: | ---: |
| 250 | Every 250 decisions | Stage 2.7.1 record format | 43.22 MiB | 839.0 MiB | 96.0 s |
| 1,000 | 0, 1,000, 2,000 | 130 | 43.44 MiB | 842.8 MiB | 167.7 s |
| 2,500 | 0, 2,500 | 219 | 43.34 MiB | 828.7 MiB | 124.1 s |

The default matched Stage 2.7.1 in all eleven episode fingerprints and observables, and both surviving checkpoint files were byte-identical. The 2,500-decision interruption test matched every replay, motor, tactile, retinal, forecast and material fingerprint after resuming at decision 1,250. Both surviving checkpoints matched in decoded state, including model tensors, optimizer, RNG and the material checkpoint. Archive bytes need not match after a restart.

The live browser fold committed 50 human primitives and 250 autonomous learning targets. The human primitives remained outside neural targets and Bayesian updates. The next episode's material and hand origin hashes matched that committed episode's endpoints. In the controlled browser fixture, an accepted fold and mark survived the boundary, and neither required replaying a prior episode's motor tape in the browser.
