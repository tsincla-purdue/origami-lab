# Clydie 3.4 · Inspiration and sustained intention

[Recorded observation](encounters/pursuit.html) · [Scripted check 4](encounters/pursuit-scripted.html) · [Calibration evidence](verification/pursuit34-calibration.json) · [Stage 3.3](CLYDIE-THOUGHT-STAGE33.md)

Open a downloaded HTML file locally. In the recorded observation select M00008. A touch brought its view to mind at 802. Another question promoted M00008 at 803. At 804 ordinary recall takes priority. Advance to 805, where M00012 has already taken the foreground. The best predicted improvement toward M00008 is 0.00552. With a resolution floor of 0.01 the offer would be declined. Reveal the choice and then the consequence. The separate scripted file lets you inspect what happens when there is enough evidence to adopt.

**Evidence so far.** The disposable observer reproduced ordinary behavior. The independent comparison sheet yielded no qualifying start. The controlled cases establish that the rule can change the hand and release an interest. Its effect on recovery during natural play remains unknown.

## How the hand decides

1. After completed feedback, the policy follows committed internal links. The first consecutive promotion per root offers the promoted experience. Its incoming question selects one actual remembered consequence. Touch → view selects projected vision. View → touch and movement → touch select terminal touch. Direct provenance, exclusions and source eviction still apply. The observer has its own independent registration.
2. Wait at most eight physical decisions for a free choice with a current sensation and usable forecasts. Cancel on direct recall, eviction or a sensation already within 0.08. Never queue a competing offer. The historical baseline remains at promotion + 1. The pursuit baseline is immediately before the first free opportunity.
3. For each existing candidate measure the decrease in unclipped RMS distance, scaled by 1.5 for touch or 0.011 for vision. Adopt only when the largest gain exceeds δ. Keep the first highest ordinary score among candidates within δ of that gain. During pursuit this replaces the foreground bonus, including on flat rankings or predicted setbacks. A missing channel leaves the ordinary scores alone. Recall, exploratory draws and forced movements keep their selected actions.
4. Seal the executed Bayesian tactile forecast or the projected initial next-view forecast before the motor command. A blind interval resolves once at the first actual view. A yielded action can close an earlier interval or achieve a return. It supplies no new check. Ordinary next-view revision, sampling and learning continue independently.
5. Release at distance ≤ 0.08 with improvement ≥ 0.06, or mark weaker arrival separately. Prediction-guided also releases on two large errors in the last three resolved checks, even on check two. Then test for 16 checks without a new record by δ and 32 decisions without a check. The record begins at the pursuit baseline. Simultaneous conditions survive in the row. Realization takes precedence. Blind or yielded ticks cannot turn into repeated confirmations.

A fresh sheet, broken continuity, human transfer or interruption clears transient state. A direct reminder releases before the recalled action. The ledger records boundary reasons even when no row remains to annotate. The generation checkpoint includes the unresolved expectation, counters, provenance, observer windows and frozen binding. The existing verified episode transaction publishes them under the shared 8 MiB state and 16 MiB optional detail limits. A separate SQLite activation guard survives rollback across the first publication.

## Disposable review workflow

Use the [Stage 3.3 setup](verification/thought33.md) with Node 24, the Python worldmodel requirements, and the worldmodel and social builds. The verification script takes a **new** directory and a clean, built reference checkout at `1e83568`. It creates synthetic inputs, short fixture plans and isolated copies. Only those fixtures get test authorizations. It never reads a trained parent.

```bash
python -m unittest discover -s worldmodel -t .
npm run worldmodel:build
npm run social:build
bash scripts/verify-pursuit.sh "$new_fixture_directory" "$built_reference_checkout"
```

For separate engineering fixtures, start with a stopped, verified fresh sheet on a disposable Stage 3.1 Full social copy. It may already have Stage 3.3 Full. Preserve the finite plan, encoder, original runner settings, catalogue and exclusions. In the following examples the array `full` holds the exact reference options including inputs, target, `--stage282 --mechanics both --stage31 full --social --invitations-disabled --stage33 full` and a positive `--thought-archive-mib`. Leave out `--output`. Use independent calibration and comparison histories with the same frozen encoder. Keep export paths new and outside the copies.

```bash
node scripts/continual-lifetime.mjs "${full[@]}" --output "$observation_copy" --stage34 observe
python -m worldmodel.report34 calibrate "$observation_copy" --out "$outside/calibration.json"
python -m worldmodel.report34 viewer "$observation_copy" --out "$outside/observation.html"
```

Observation runs the original Full hand. The 90th percentiles use sealed free-play forecasts, split by touch, direct view and return. Equality is allowed. The median absolute error in predicted target distance uses executed actions at first eligible opportunities, including losses. Pool both visual horizons for δ. The report uses 0.01 scaled units of movement to separate still and moving samples. Sequence counts describe overlapping checks in free play. They are descriptive, since a release would change later sampling. A missing resolution sample or missing required horizon disables adoption in that channel. Inspect small samples, ties, clipped distances and persistence comparisons before interpreting results.

For diagnostic comparisons, preselect a sheet by its first decision. Use the corresponding comparison fixture's `full` options. Each invocation creates four independent copies under a new directory, replays the common prefix, and stops by the end of the selected sheet within its existing authorized plan. The driver rejects linked inputs, listeners and administrative operations. Each copy can adopt only at the first qualifying start on that sheet. Ordinary tracks the target privately. One applies priority once. Persistent keeps all guards except prediction failure. Guided uses all guards. An unpaired `--stage34 guided --pursuit-calibration FILE` without a selected sheet permits repeated pursuits. It has no fixed active time limit.

```bash
python -m worldmodel.trial34 "$comparison_copy" "$new_group" "$outside/calibration.json" "$sheet" "${full[@]}"
python -m worldmodel.report34 compare "$new_group" --out "$outside/pairs.json"
python -m worldmodel.report34 report "$new_group/guided" --out "$outside/guided.json"
python -m worldmodel.report34 viewer "$new_group/guided" --out "$outside/guided.html"
```

Supply multiple group directories to `compare` to pool preselected sheets. The report checks the parent, calibration, sensory schedule, common archive prefix and starting candidates, forecasts and random states. It checks the persistent arms through the error exit. It separates the exit from the first actual movement difference. Each eligible pair has 64 scheduled decisions left, including its first choice. Post-release and later-reminder outcomes remain visible. A verified hit survives subsequent gaps. Missing follow-up gives an unresolved outcome and contributes worst and best cases to the difference bounds. Blindness alone supplies no view. A missing prefix prevents verified pairing.

Read the offer counts, unmatched controls, all three action identities, original 16-decision and recent-cue measures, quality of play and differences together. The same-state Full alternative measures a different effect from switching the unadjusted winner. The matched alternative and simultaneous recovery measures remain downstream. Archive gaps leave committed counts available and prevent calibration. The viewer samples the first failure, a deterministic null by hash with seed 3401, up to three successes and the first twelve offers. Intervening actions are visible as individual steps.

## Verification and scope

The reference was the GitHub main merge of PR #70. No separate 3.3b runtime was available for comparison. These measurements come from small untrained fixtures with empty social catalogues. They do not estimate performance in the supplied 125,000-choice history.

- Seed 17, four 250-choice episodes on two 500-choice sheets from decision 750. Off and observation matched the reference through decision 1,750 for physical choices, tactile and retinal histories, paper hashes, forecasts, adaptive and optimizer state, original random streams, personal memory and thought state. Generation five was interrupted before journal publication. Omitting the activated mode was rejected. Resuming matched uninterrupted observation, including the compressed archive and both retained Stage 3.4 states. A damaged final generation on another disposable copy regenerated identically.
- Of ten offers, six were already present. Four reached a visual opportunity. No visual best gain exceeded 0.01. There were 822 tactile errors, 818 immediate visual errors and one return from blindness. No tactile opportunity supported δ. Mean errors exceeded the persistence baseline overall for each horizon. The attached calibration is an engineering example. It gives especially little evidence about delayed views.
- Seed 19, same frozen input files and an independent history. All four arms saw four already-present offers on the preselected sheet at 750. Zero paired starts means no estimate of benefit. The scripted timeline and unit tests cover the successful, stalled and repeated-surprise paths. A controlled motor test verifies selection, sealing and real learning with an engineered threshold.
- Capture averaged 46.5 ms per decision for restarted observation and 31.5 ms for the reference under different concurrent loads. Peak reported worker RSS was about 642 MiB on uninterrupted observation. The largest combined thought and pursuit checkpoint payload was 597,064 bytes. The compact archive grew by 486,200 bytes per 1,000 decisions versus 321,383 on the reference. Linear extrapolation gives about 58 MiB for 125,000 observation ticks, excluding checkpoints, detail, replay, traces, catalogues, constructions and reserves. Active traces can be larger. Measure them separately before sizing any pilot.
- No production pilot, trained lifetime extension, populated human catalogue, blinded visual evaluation or human tactile evaluation was performed.
