# Clydie 3.1 · Following one recollection

The linked viewer examples use the historical `fixture17-v1` calibration at `55084f4`. For new runs see [pilot calibration](#pilot-calibration).

Download [the disposable learner snapshot](encounters/learner.html) and open it locally. At decision 542 the ordinary winner is 24 and the added movement wins at 64. Press → once. At 543 the movement list still favors 47, but the remembered consequence favors 13. Reveal the trajectory and check the gap at activation. The visual target was already near. Touch was recovered after action 543 while vision remained near. This ordinary surface contact completes the sensory target. It does not establish flexible recollection. No unchosen trajectory was executed.

[The scripted exercise](encounters/scripted.html) edits the admission, trigger, action and handoff of a copy for UI testing. It demonstrates an ordinary memory, spontaneous recall, a blind drag across episode indices, losing offers and a separate stalled case under M00006. Its scores come from the underlying fixture. Exclude it from scientific counts.

## Export and inspect

From the repository with the worldmodel environment active, point WORLDMODEL_PYTHON at its interpreter if needed. Use a stopped copy. Choose a new destination outside it.

```sh
node scripts/export-autobiography.mjs --input "$copy" --output "$copy-autobiography.html"
node scripts/export-autobiography.mjs --input "$copy" --memory M00004 --output "$case_file"
python -m worldmodel.report31 "$copy"
```

The single HTML file needs no server, credentials, network or Python to view. Search by zero-based decision or ID. The sheet label is the autonomous counter at sheet start. Admission is the completed count. The episode and physical offset identify the verified frame before a choice. The final slider position is after the last action. Left and right step the later encounter, Shift with either arrow steps the source. Jump to activation aligns the source cue if one exists. Save the fragment to reopen an event. Material overlays use verified replay and are initially closed. The thumbnails average four exposures and 2 × 2 receptor pixels. A hidden interval has no retinal pixels. Facet overlays above 256 vertices are omitted.

The exporter takes a shared lock on the existing lock file, reads the latest immutable ledger entry and checks the checkpoint and replay dependencies. It never recovers a writer. Use trusted local copies. The adjacent snapshot link appears on the next lifetime report publication when that filename exists. Check the generation in the snapshot. The exporter never updates an older report. Snapshots contain personal sensory histories. Keep them private unless cleared for sharing.

## Choice and learning

Omitting the flag retains combined behavior on unactivated lifetimes. The normal engine validates every choice. Human actions do not enter personal windows. Transfer stops recall and disqualifies subsequent windows on that sheet. Social extensions keep their original indices. A personal-only action is autonomous-native in canonical actor accounting, with separate provenance. Treat social setup, prior influence, interrupted continuity and missing provenance conservatively.

| Arm | Personal store | Movement list | Consequence ranking |
| --- | --- | --- | --- |
| control | live | shadow | shadow |
| motor | live | live | shadow |
| full | live | live | live |

See [versioned settings](../worldmodel/autobiography.py). The RNG uses seed + 3101. Each block admits at most one endpoint. Every eighth complete block uses uniform sampling and a reservoir. A 250-decision sheet has only seven full blocks. The ordinary arm of admission first appears at 256 decisions on longer paper. The other blocks maximize weighted interest with first ties. Midrank percentiles use preceding samples, .5 for cold or constant ties, separate direct and return histories and a four-decision mean. No comparable remembered outcome gives distinctiveness 1. Deduplication checks the action-kind route, initial setting and shared outcome. Retention decays over 50,000 decisions with a bonus capped at three returns. Retrieval alone contributes no bonus. See the verification report for limitations.

Association uses half the Euclidean distance of unit tactile context and pooled sight, plus normalized hand distance. Missing and degenerate evidence drops out. It requires hand-mode agreement and sensory evidence. Stable first minima per memory, then the five closest within .035, precede weighted sampling. Spontaneous draws can occur without evidence. Idle rates are 1/256, 1/64 in the quiet quartile, otherwise an associative attempt at 1/32. Cooldown is 16 decisions, reuse delay 128. Up to two compatible proposals enter after ordinary proposals. Native duplicates remain. Random choices use the live list uniformly.

The consequence score uses equal available-channel weights, bounded RMS and original-list IQR. Strength falls from .5 to zero in eight decisions. Vision forecasts the next available field from the last actual anchor. The 48-D grounded cue never serves as the 64-D touch target. Vision uses 8 × 4 × 4 pooled coordinates. Candidate evaluation cannot update the posterior. Only the existing executed feedback path learns.

## Pilot calibration

Use `stage282-touch-v2` for all three arms. The original fixture scale clipped tactile forecasts so often in the trained combined-arm check that even different candidate actions could receive identical tactile scores. The new denominator preserves more of that range. Only the tactile scale and calibration identifier changed in the policy configuration.

| Channel | RMS denominator | Raw RMS at the .08 near threshold |
| --- | ---: | ---: |
| Touch | 1.5 | .12 |
| Vision | .011 | .00088 |

Each distance is the smaller of 1 and raw RMS divided by the denominator. The same touch scale applies to endpoint distinctiveness, duplicate checks, consequence ranking and observed recovery. Cue matching still uses normalized context, sight and hand position. Minimum progress stays at .06 in normalized units. A broader near region can also admit more incidental returns. Keep the comparison cases and inspect both channels separately.

Start each arm on a fresh copy of the verified pre-3.1 combined parent. Check the calibration ID in the status, report or a new viewer export. The status and report also list both scales. Resume and export older schema 2 runs with their original checkout (`55084f4` for `fixture17-v1`). If the first activated generation is lost, the runner checks the ledger calibration before regenerating it.

In the recalibrated disposable fixture, M00004 at decision 542 starts with both channels near. Its touch distance is about .017 instead of .509. It ends in maintenance after action 544 and earns no return. This checks the accounting on an untrained example. The linked historical snapshot above retains its original result.

## Interpreting schema 2

The scoring identifier is `simultaneous-v2`. Schema 1 snapshots retain their historical results. To inspect or reproduce those checkpoints use the reviewed checkout at `aedfe2f`. The revised runner and exporter reject them because the changed end time can change later actions, memory retention and sample composition. Start the revised experiment on an independent, verified pre-3.1 combined parent. Flag-off operation and pre-3.1 checkpoints remain supported.

Action D leads to the observation **after D**. The next decision counter, also the exclusive event end, is D + 1. The viewer labels outcomes separately from terminations. At activation each available target channel at distance ≤ .08 is already present. A channel is recovered at an observation only if it began above .08, has improved by ≥ .06 and is now at most .08 away. A missing baseline is flagged and cannot earn improvement.

- **Complete** ends at the first real observation with every target channel near and at least one recovered at that instant. An initially near channel can supply the other part. Only complete recovery earns one retention increment.
- **Partial** preserves a recovered channel even when the target was never simultaneously near. Intermediate partial evidence survives later completion as a separate flag.
- **Maintenance** requires all channels initially near and at least one comparable observation, with all comparable observations near throughout.
- **Insufficient** applies when there was no recovery and either the baseline was incomplete or no observation covered the target. The two limitations also have independent counters.
- **Miss** covers the remaining observed cases. Interruption, actor transfer, a fresh sheet and surprise are also marked as censored in the ledger. Review censoring alongside outcomes.

The reported best includes activation when available. Final means the last valid observation of that channel. Neither of these summaries can confirm a joint return. The stall reference starts at activation and ratchets to a new best after at least .06 cumulative progress on an outstanding channel. Oscillation cannot earn a second reset. Joint blindness saves touch evidence without consuming a stall opportunity. Three comparable observations without meaningful progress, a .995 surprise percentile, eight decisions or a boundary can release recall. A simultaneous complete observation takes priority. Later sight can settle a forecast without extending recall.

## Scientific ledger and playback coverage

Use `python -m worldmodel.report31 "$copy"` for the pilot. The report verifies the latest generation and folds the committed episode deltas into `bySheetAndTrigger` and `lifetime` for its arm. It checks the result against checkpoint totals. For each trigger, activations equal ended plus active. Ended equals the sum of the five exclusive sensory outcomes. An episode ending mid-recall commits the activation once and carries the progress reference, observation counts, frozen comparison and pending predictions forward. Decisions and rankings accrue when executed. Endpoints and paired progress accrue once at termination.

Spontaneous eligibility counts idle cross-sheet opportunities after cooldown. Association is eligible when the spontaneous draw did not fire. Do not sum these overlapping denominators. Random decisions have separate counts and earn no rank-change credit. Source flags count activations. Return flags count executed decisions. Prior social and personal flags at the start of a path include earlier setup on that sheet. These provenance categories can overlap.

For each sum use its matching `/n` denominator. Initial, best and final may have different denominators. Progress requires a valid baseline and subsequent observation. Paired progress compares the same observed channel against both targets. A separate deterministic draw with seed 3107 plus the activation decision freezes a target of the same modalities within .10 of each initial shared distance and within .10 of broad cue distance. This observer never changes offers, scores, learning or the policy RNG. Report unmatched and censored counts. Only `viewer` examples and retention coverage depend on surviving playback. Missing keys in sparse counts denote zero, and a missing or zero denominator cannot support a rate.

## Read-only trained-coordinate check before any pilot

On an authorized stopped, immutable copy of the trained combined arm, validate the ledger, both generations, encoder and replay fingerprints first. Preselect caches evenly across the retained decision range and sheets before looking at results. Include fresh views, sustained contact, blind drags and first returns where available. Record selection, hashes, sample sizes and any missing strata privately. Use the trusted replay cache paths in the verified generation's replay list. Keep outputs outside the lifetime.

```bash
python -m worldmodel.calibrate31 --lag 43 "${selected_caches[@]}" > "$outside/calibration-43.json"
python -m worldmodel.calibrate31 --lag 97 "${selected_caches[@]}" > "$outside/calibration-97.json"
```

The tool reads weights-only perception caches on CPU. It opens no writer, listener or learner. It drops reset index zero and never wraps pairs across an episode. Select files longer than lag + 1. Compare the reported quantiles of raw RMS, normalized lagged distance and adjacent normalized distance per modality. Divide clipped counts by valid lagged pairs. Compare the fraction of compatible cues within .035 and report incompatible pairs separately. Compare near fractions at .06, .08 and .10 for adjacent and lagged pairs, weighting pooled rates by valid pair counts. Adjacent pairs are a local reference and lagged pairs can still repeat the same setting. Neither is a labeled recovery. Inspect blank-view prevalence, saturation and local versus broad field discrimination. Record the calibration identifier and review both saturation and incidental returns before changing the scales.

## Storage and restart

Back up the complete stopped directory, including hidden files, SQLite ledger, both generations, replay dependencies, social journal and lineage, constructions, manifests and autobiography/*.gz. Preserve the exact external input artifacts and checkout separately. Keep credentials outside snapshots. Never mix files between arms. Policy vectors, generator state, pending forecasts and partial blocks travel in the existing checkpoint transaction. The first activated generation binds its parent digest, generation, decision, arm, configuration and encoder. After corruption across activation, repeat the same arm to regenerate from the parent. Restore a complete backup if either lineage or dependencies cannot be verified.

Playback is a separate digest-checked gzip bundle per generation. Frame references deduplicate overlapping windows within a bundle. Both reachable bundles are protected, up to 64 MiB each. The earliest and latest events keep detail and up to 32 intervening summaries survive. Optional pressure drops evaluator data first, then recall frames, then source frames. The ledger records detail level or a skip. Missing bundles leave gaps. The first 128 intervening actions are retained per pending forecast and the most recent 128 pending records are kept. The runner still enforces total storage and minimum free space.

## Proposed pilot after review and separate authorization

Thomas controls production. No production path, endpoint digest or authorization is supplied here. Validate the stopped 3,050,000 combined endpoint against the original manifest and full digest. The earlier three-million digest cannot identify this parent. Check both verified generations, no recovery required, fresh paper, 2,500 decisions per sheet, original optics, inputs, social lineage and catalogue, constructions and all replay dependencies. The first sheet only collects. Inspect at 3,062,500 and 3,100,000. Each arm has one exploratory lifetime.

The following Bash template assumes an approved source directory, separate new destination, original option array including exact inputs, milestones, training and storage settings, and separately verified counts. Exclude output, target, paper, intervention and social switches from the array. Repeat on independent copies for control, motor and full. Use full copies without hard links. The administrative commands run without social worker switches.

```bash
test ! -e "$copy" && cp -a -- "$parent" "$copy" || exit 1
runner=(node scripts/continual-lifetime.mjs --output "$copy" "${original[@]}" --paper-decisions 2500 --stage282 --mechanics both)
"${runner[@]}" --validate-plan --decisions "$old_target"
"${runner[@]}" --check-extension --from-decisions "$old_target" --decisions "$approved_target"
# Only after reviewing the proposal and receiving authorization for this copy
"${runner[@]}" --authorize-extension --from-decisions "$old_target" --decisions "$approved_target"
"${runner[@]}" --validate-plan --decisions "$approved_target"
"${runner[@]}" --decisions "$approved_target" --social --invitations-disabled --stage31 "$arm"
```

Inspect from another terminal with `node scripts/continual-lifetime.mjs --output "$copy" --inspect`. Stop with Ctrl+C or SIGTERM. Wait for exit before backup or export. Resume using the identical launch command. No listener, secret, retrieval-off switch, mechanical ablation or new neural objective is needed. Compare the existing opening, depth, fold exposure, trace, flip, repeated-failure and resource measures alongside recall. Review loops, repeated blank views, social overlaps, common contacts and independent rediscovery before considering replication. A changed rank alone cannot establish flexible recollection.

[Disposable verification and limitations](verification/autobiography31.md)
