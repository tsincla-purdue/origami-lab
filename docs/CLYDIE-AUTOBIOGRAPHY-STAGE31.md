# Clydie 3.1 · Following one recollection

Download [the disposable learner snapshot](encounters/learner.html) and open it locally. At decision 542 the ordinary winner is 24 and the added movement wins at 64. Press → once. At 543 the movement list still favors 47, but the remembered consequence favors 13. Reveal the trajectory and check the gap at activation. The visual target was already near. The joint attempt stalled. No unchosen trajectory was executed.

[The scripted exercise](encounters/scripted.html) edits the admission, trigger, action and handoff of a copy for UI testing. It demonstrates an ordinary memory, spontaneous recall, a blind drag across episode indices, losing offers and a miss. Its scores come from the underlying fixture. Exclude it from scientific counts.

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

The consequence score uses equal available-channel weights, bounded RMS and original-list IQR. Strength falls from .5 to zero in eight decisions. Vision forecasts the next available field from the last actual anchor. The 48-D grounded cue never serves as the 64-D touch target. Vision uses 8 × 4 × 4 pooled coordinates. Candidate evaluation cannot update the posterior. Only the existing executed feedback path learns. A return requires an initial distance above .08, subsequent improvement of at least .06 and distance at most .08, simultaneously for joint targets. Three comparable steps without a new improvement of more than .06, a surprise percentile of .995, expiry and boundaries can release recall. During blindness a missing joint channel cannot advance the stall counter. Later vision can settle a forecast but cannot change a termination.

Specificity samples all activations with a separate seed of 3107 plus the decision. The comparison target has the same modalities, initial shared distances within .10 and best cue distance within .10, subject to age and reuse eligibility. Only the exporter scores the recorded observations against that target. Unmatched and unavailable cases remain explicit. Counters in metrics.jsonl include evictions. The offline breakdown covers retained events. Treat missing detail separately.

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
