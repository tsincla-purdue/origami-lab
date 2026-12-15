# Clydie 3.3 · Associative thought

[Recorded disposable example](encounters/thought.html) · [Verification and limitations](verification/thought33.md) · [Stage 3.1](CLYDIE-AUTOBIOGRAPHY-STAGE31.md)

Open a downloaded HTML copy locally. Pause at decision 803. The association from M00008 to M00012 promotes M00008. Reveal once to see the recorded answer, then again to see the earliest possible effect on the hand. Ordinary recall still has priority there. The source buttons take you to the original actions. Use **Thought** to return and the arrow keys to browse retained decisions. An amber mark indicates a lookup. Check the decision numbers for gaps. Counts include choices outside the extract.

## What is running

The internal policy in `worldmodel/thought.py` accepts the solitary, earlier-sheet paths in the ordinary pool, the autonomous decision index and a fresh activation. It never calls the host. Every operation is optional relative to ordinary 3.1 play. Omit the flag for a lifetime that has never activated 3.3. Activating it binds the arm until the end of that continuation.

1. Prepare ordinary recall once. Index the retained eligible IDs, discarding the index on membership or sheet changes. Remove expired or evicted slots. Deduplicate F, A and incoming in order. Stage at most one lookup and its generator state. Only the surviving **before** F can affect this tick.
2. Preserve the candidate order and exploratory draw. On an unforced ranked tick without active recall, use the common current channels and the ordinary consequence comparison. A blind frame has no visual comparison. The coefficient is 0.125 times ordinary IQR times (17 − age)/16. The preexisting candidate scores stay in the motor log. The separate stage33 record identifies both alternatives, the actual action and its index. The final index feeds attribution, prediction, sealing and learning.
3. On completed feedback, including resistance or rejection, run ordinary callbacks, update just the chosen internal question if new, then publish only through verified episode commit. F and A live for 16 and 8 following decisions since use. A promotion preserves ancestry. Replacing A from the same F creates a branch. An incoming duplicate alone does nothing. Transfer, broken continuity, interruption or a fresh sheet clears transient attention. Contiguous episodes preserve it.
4. Shadow computes the alternative. Comparison and Full apply it. Only Comparison substitutes the prior reference for varying leverage at selection. All three continue to measure actual leverage. The 5% uniform draw can revisit consumed observations, which receive zero learning score.

Stage 3.3 schema 1 binds the encoder, calibrated scales, action order, projection parameters, dimensions, private seed, mode, exclusion digest and parent. Projection seeds 3301–3303 produce 63 nonlinear features and an intercept, normalized together. The gain reference is half log 2. Touch has 64 coordinates, pooled vision 128 and each action nine. The movement input has 91 coordinates. The 48-coordinate grounded context stays in the ordinary cue matcher. The output is always the selected encounter's own unscaled target.

The optional `--thought-cutoffs 0.20,0.20,0.20` gives maximum normalized RMS for touch → view, view → touch, movement → touch in that order. The three probes use terminal touch, terminal view and starting touch of the three-action suffix respectively. Missing channels give no corresponding proposal. Candidate order uses unclipped RMS and then endpoint. Changing the settings requires a separate continuation.

**Evidence bound.** Within one bound lineage, decision D is a unique autonomous endpoint and determines the only allowed suffix [D−2,D]. Positive per-question visits encode consumption. Duplicate IDs and cue routes therefore share a mask. One question can update once per endpoint. The opposite direction is separate. Only a prior sheet can be looked up. Admission flushes the final block before the next sheet. Subsequent blocks have strictly later endpoints, even if consecutive windows share actions. Pruning occurs after the pending lookup commits and checks all retained aliases. The table has at most 1,024 endpoints with three counters each. Thread history is sheet-local. Lookup indexes are rebuilt and have no policy RNG.

## Stopped copies and operator procedure

Thomas controls the stopped parent, any plan changes, copies, private infrastructure and launch. No pilot or extension is authorized here. The planned 3,100,000 to 4,100,000 continuation must be reviewed first. Check the actual stop count and digest independently. An earlier pilot is unsuitable.

On a verified stopped copy preserve hidden files, both generations, ledger, lineage, social catalogue and evidence, replay caches, constructions, autobiography, thought bundles and any archive. Preserve external inputs and pinned code separately. Check the requested SHA, both immediately successive generations, original input identities, optimizer, replay dependencies, intended catalogue lineage and size, storage and social reserves. Reject recovery-required or mid-sheet starts. Check that the next paper is fresh, 2,500 decisions per sheet in 250-decision episodes, combined opening-refold-v2, next-view-v1, Stage 3.1 Full and stage282-touch-v2. Review the stale-view and tactile calibration checks in the 3.1 guide. Source sheets are keyed by their first autonomous decision.

Use an array `original` containing the exact original input, training, milestone, replay, storage and diagnostic options. Set `length` to the authorized paper lifetime. The admin validation uses no social worker options. Inspect reads a cached status, so compare it with the verified generation.

```bash
node scripts/continual-lifetime.mjs --output "$parent" --inspect
node scripts/continual-lifetime.mjs --output "$parent" "${original[@]}" --stage282 --mechanics both \
  --paper-decisions "$length" --decisions "$parent_target" --validate-plan
python -m worldmodel.report33 freeze "$parent" --out "$held" --seed 3313
python -m worldmodel.calibrate33 "$parent" > "$outside/key-check.json"
```

Freeze before inspecting outcomes. The seeded hash selects whole sheets, rounding 10% to the nearest sheet with a minimum of one when represented. Keep `held.json` outside all learners. Pass only `exclusions.json` to each arm. The exclusion affects internal cues and destinations. Ordinary recall and prior physical predictors can have encountered those records.

**After independent authorization only**, use three complete isolated copies of the same stopped social lifetime and identical finite plans. Keep its catalogue lineage. A new social fork would start a new catalogue. Verify each copy's approved target with the same administrative command before starting. Preserve the original exploration and training settings. Use one of `shadow`, `comparison` or `full` for `arm`. The optional archive cap is in MiB for the whole copy.

```bash
runner=(node scripts/continual-lifetime.mjs --output "$copy" "${original[@]}" \
  --paper-decisions "$length" --decisions "$approved_target" --stage282 --mechanics both \
  --stage31 full --social --invitations-disabled --stage33 "$arm" \
  --thought-exclusions "$held/exclusions.json" --thought-archive-mib "$archive_mib")
"${runner[@]}"
```

Use Ctrl+C or send SIGTERM to the Node launcher. Wait for exit, then inspect the last committed generation and paper age. Resume with the identical invocation. Never lower the target to stop. A lost latest generation can regenerate from the verified predecessor under the same binding. If activation, digest or lineage disagree, restore the complete stopped backup. Do not delete ledger rows or edit a checkpoint. First stop after five sheets (+12,500 per arm) for review. A separate decision would be needed for twenty sheets total (+50,000). No automatic extension.

## Read the denominators first

```bash
python -m worldmodel.report33 export "$copy" --out "$archive" --held "$held"
node scripts/export-autobiography.mjs --input "$copy" --output "$outside/$arm.html"
node scripts/export-autobiography.mjs --input "$copy" --output "$outside/$arm-31.html" --compact
```

Use `report` instead of `export` without `--out` for stdout. Omit `--held` on an unexcluded engineering fixture. Output directories and HTML paths must be new and outside the lifetime. Existing `--memory ID` keeps the compact 3.1 source view.

- The SQLite ledger is authoritative. Every committed generation has a stage33 delta with [first,stop), bindings, sheet, thread endings, counts, byte accounting and optional references. Zero counters may be absent. Status shows cumulative totals. Each checkpoint is limited to 8 MiB additional serialized policy and observer state. Each reachable generation can reference one compressed display bundle up to 16 MiB. The sampler keeps early cases, reproducible hash samples and nearby decisions, at most 512 ticks. Missing assets leave explicit gaps. The ordinary 3.1 budgets still apply.
- **Archive schema 1.** Omit the budget or pass zero to disable collection. Each successful generation writes `thought-archive/NNNNNNNN.gz` under the lifetime reserve. Only consume files listed by the verified export. Its `manifest.json` carries the binding and ordered generations with first inclusive, stop exclusive, file, compressed byte count and SHA-256 digest or explicit gap. Verify compressed bytes before decoding gzip UTF-8 JSON Lines. The join key is the bound continuation plus zero-based autonomous decision. Episode and step give the host capture. Deduplicate retries by generation. Never concatenate across a gap as if adjacent.
- Rows contain the before and after slots, ancestry, root decision, direct recall, chosen question and source, learned flag, role changes, realized action, physical margins and suppression, admissible channel distances, cue match and follow-up evidence. Null choice is quiet. Selected inputs and answers permit independent ordered baselines. They remain outside the policy. A gap disables the archive-derived baselines and movement review. It leaves the committed denominators available in `report.json`.
- Register the first promotion following two successive internal links per thread. Quiet ticks preserve descent. An unrelated reminder breaks it. If ordinary recall and a lookup reach the same destination on one tick, `overlap` marks the row. The slot carries `directAt` through quiet ticks, promotion and refresh. A new occurrence starts with its own provenance. The `registration` row records the target and reminder evidence even when this rules out strict influence.
- For a promotion at decision t, freeze the target's initial distances at t + 1, after feedback from t and before ranking the first possible response. That row's `baseline` identifies the promotion, target and control. Evaluate eligible prior paths together with the ordinary 3.1 matcher. Reject nonfinite gaps, incompatible hand modes, differing target masks or absent comparable distances. Require another source sheet, broad cue distance and each available initial sensory distance within 0.10 of the target's. Break ties with the original seed offset by t. A null control is unmatched.
- Score consequences from t + 1 through t + 16 inclusive. Use the 3.1 masks and simultaneous near and improvement rules. A sheet boundary censors a pending baseline. Never use the next sheet to complete a window. Count changes while the same foreground and root are present. A change is late more than eight decisions after seeding. Two unequal changed actions separated by at least one decision qualify as sustained. The strict subset also requires no direct reminder of that target through each counted change and a negative **current** ordinary cue match.
- The observer keeps eight decisions of ordinary cue checks against all prior sources on that sheet. This includes sources outside both slots. For a changed choice, `recentCue` in the row and `recentCoverage` in the report give the number checked, expected window, matched decisions and gaps. `recentMatch` is true for any match, false for a fully checked negative window and null for incomplete evidence without a match. Older archives with only foreground checks retain explicit gaps. The retrospective flag never determines strict influence.
- Report sustained changes over all seeds first, then over registered cases. Keep Shadow's hypothetical changes separate from Full and Comparison's live changes. Keep missing, lost, censored, interrupted, already-present, unmatched and partial cases visible.
- Read the all-seed denominator alongside registered cases, action mix, grip continuation, tracing, blindness, random draws and material operations by sheet. Inspect early examples, source frames and nulls. A maintained target inherits a preference for sensory approach. Changes can reflect that bias, common contacts, blank views or habitual routes. Leverage measures uncertainty on a selected population. Neither a long thread nor a changed ranking demonstrates desire, planning, transfer or completion.
