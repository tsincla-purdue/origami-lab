# Stage 3.1 · Disposable verification

Historical results for `fixture17-v1`. Use checkout `55084f4` to reproduce the examples and counts below. The [trained pilot calibration](../CLYDIE-AUTOBIOGRAPHY-STAGE31.md#pilot-calibration) changes the touch scale and can change the resulting trajectories.

Revision of aedfe2f, December 12, 2026. The unmodified combined reference is d0bc425. Linux x86-64, four CPU quota, Python 3.12.14, PyTorch 2.11.0+cpu, NumPy 2.5.5, Node 24.22.3, system Chromium. The development fixture uses the existing seed-13 untrained model and synthetic developmental cache, feature seed 17 and worker seed 17. No personal examples were seeded. No production files were used.

## Reproduction

Use the worldmodel requirements in an active virtual environment. Run in a clean checkout. The shell driver packages the individual commands used here. For this revision we reused the preserved 250-decision disposable parent and unmodified reference output, then ran the driver commands individually with independent arm copies in parallel. The script also reproduces the initial setup from scratch. Set REVIEWED_CHECKOUT to a separate built checkout at d0bc425 for the unmodified reference. Otherwise both baseline commands run flag-off in this checkout.

```bash
npm ci
node_modules/.bin/tsc --noEmit
npm test
npm run worldmodel:build
npm run social:build
python -m unittest discover -s worldmodel -t .
export ORIGAMI_CHROMIUM_PATH=/usr/bin/chromium
npm run test:browser
python -B tests/audit/test_audit.py
node scripts/test-stage282-pilot.mjs
export OFFLINE_CONTENT=1
REVIEWED_CHECKOUT="$built_d0bc425" bash scripts/verify-autobiography.sh "$new_directory"
python -m worldmodel.calibrate31 "$new_directory/parent/experiences/00000001/cache.pt"
python -m worldmodel.benchmark31 "$new_directory/newfull" 0
python -m worldmodel.benchmark31 "$new_directory/newfull" 1024
for run in newcontrol newmotor newfull missing; do
  python -m worldmodel.report31 "$new_directory/$run"
done
python -m worldmodel.example31 "$new_directory/newfull" docs/encounters
node scripts/test-autobiography.mjs "$new_directory/full.html" docs/encounters/*.html
node scripts/test-autobiography-flip.mjs
```

Type checking, both builds, 306 TypeScript tests, 102 worldmodel Python tests, 66 Playwright tests, 11 independent material audits and the Stage 2.8.2 shared pilot passed. The material audit needs the build produced by test:browser. An initial attempt before build failed to load the fixture exporter. The pilot verified cancellation, two pulls, pointer opening, transfer and replay. It exercised the existing shared pilot separately from Stage 3.1.

The driver interrupts generation 2 to retain the verified 250-decision parent and runs to 750, with 250-decision episodes, train-every 2, one optimizer step, trace-every 1 and diagnostics skipped. The reviewed code, current flag-off code and Control matched motor, tactile, retina and forecast hashes, decompressed material histories, observations and retinal bytes, behavior, optimizer and decoded policy, temporal and Stage 2.8.1/2.8.2 state. A separate generation-3 interruption before ledger commit regenerated the identical Full checkpoint contents, including memory RNG, IDs and evidence digest. A corrupt latest generation also rolled back and reproduced Full. Silent disabling and changing arms failed. Removing playback allowed policy loading and export with gaps. Tests cover simulated low storage, missing evidence, writer exclusion, unchanged export input timestamps and bytes, an active partial block with a pending observation, overlap attribution, no-op removal, random choice and independently calculated ranking changes.

## Regressions against aedfe2f

- **Fixed observations.** On the recorded Full M00004 prefix, the reviewed logic kept going after action 543 and eventually stalled after 546. The independent regression feeds touch/vision pairs .50932/.01024, .46785/.01112 and .00579/.01806 at full recorded precision. Schema 2 credits touch once after 543, with vision already present, and ends at exclusive decision 544. Reversed modalities, incomplete baselines, blind intervals, separated minima, maintenance, partial expiry and timeout priority have separate tests. Use aedfe2f to inspect old Stage 3.1 fixtures. Schema 2 refuses those fixtures and accepts the pre-3.1 parent.
- **Gradual approach.** The reviewed logic stalled at .15 on .30 → .25 → .20 → .15. The revised reference advances at .20 and .10, then recovery occurs at .05. A midway checkpoint reproduced choices, counters and outcome. Stationary, jitter, oscillation and exact-boundary traces check resets.
- **Turnover.** The reviewed export kept flap 1 at [.30, .65], rank 1 after flipping. The revised unit-square drag from (1, 0) to (.30, 0) gives that initial span, then [0, .35] at rank 0, then the original vertices and rank. The footprint remains [0, .65]. The test checks resumed and later frames, evidence equality with overlays off and on, and rendered evaluator pixels and missing-overlay behavior in offline Chromium.
- **Retention.** The reviewed report derived detailed progress from retained rows. A fixed stream across an episode boundary now gives identical scientific counts, valid denominators and paired progress under preferential failure eviction, summary-only and absent playback. This test includes matched, unmatched and censored cases and keeps the action stream fixed. In a separate copy of Full, removing the optional bundle reduced detailed coverage from 4/4 to 0/4 with identical lifetime and sheet-by-trigger results. Interrupted and corrupt-generation replay each matched uninterrupted Full, including accounting and playback digest.

## Executing the revised policy

The first sheet after activation at 250 admitted eight items per arm. All recalls occurred on the next sheet starting at 500. Each arm ended with sixteen interesting memories. Neither sheet contained an eighth complete block. The table counts spontaneous eligibility first. Associative eligibility excludes decisions already taken by spontaneous activation. Winner changes exclude exploration.

| Arm | Eligible spontaneous / associative | Activated spontaneous / associative | Failed draws | Unique | Active decisions | Offers | Movement changes | Consequence changes | Random | Personal only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 189 / 188 | 1 / 2 | 4 | 2 | 16 | 12 shadow | 1 shadow | 1 shadow | 5 | 0 |
| Motor | 176 / 173 | 3 / 1 | 4 | 4 | 14 | 6 live | 1 live | 1 shadow | 1 | 2 |
| Full | 177 / 177 | 0 / 4 | 2 | 4 | 13 | 16 live | 1 live | 1 live | 1 | 1 |

All 11 activations ended, leaving zero active. Three ended in complete recovery through touch. Eight stalled, including one partial recovery. No maintenance or insufficient cases occurred. The revised Full execution reproduced the recorded prefix through 543, with movement changing winner 24 to 64 at 542 and consequence ranking changing 47 to 13 at 543. Later actions can diverge when recall ends earlier. Vision was already near at every Full activation. M00004 at 542 and M00003 at 585 completed, while M00006 at 691 and M00002 at 720 missed. Motor's partial was M00003 at 694.

| Arm | Complete / partial / miss | Matched / unmatched | Touch progress sums, recalled / comparison | Vision progress sums, recalled / comparison | Direction agreement, touch / vision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 0 / 0 / 3 | 1 / 2 | .098493 / .098493 | .001185 / .001290 | 8/16 / 6/16 |
| Motor | 1 / 1 / 2 | 3 / 1 | .278906 / .117001 | .015111 / .014718 | 7/14 / 11/14 |
| Full | 2 / 0 / 2 | 3 / 1 | .322242 / .326174 | .010668 / .015521 | 8/13 / 8/13 |

Paired sums use the matched count in each row for both channels. Direction agreement includes no approach. A later view can reflect intervening actions. Common surface contact, already-near views and comparable progress toward other targets limit interpretation. These fixtures establish no claim of flexible recollection.

## Calibration and resources

Excluding resets and wraparound, 207 lag-43 pairs on the disposable parent gave median and 90th percentile RMS .01170 and .02589 for touch, .000167 and .005317 for vision. Neither channel clipped. At .06, .08 and .10 the near counts were 45, 48 and 56 for touch and 154 at each threshold for vision. Of 127 compatible pairs, 23 matched within .035. A .01 perturbation over one 4 × 4 patch measured .2273 versus .9091 over the full field. The .05 and .011 scales, .08 near and .06 progress settings remain provisional. See the [read-only trained calibration procedure](../CLYDIE-AUTOBIOGRAPHY-STAGE31.md#read-only-trained-coordinate-check-before-any-pilot).

The synthetic stress test duplicates a long window with separate indices. It includes checkpointing, export without optional images and 100 vectorized lookups at capacity. The RSS includes Python, PyTorch, the original fixture and synthetic copies.

| Slots | Checkpoint bytes | Export bytes | Write seconds | Export seconds | CPU seconds | Peak RSS bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 23,145 | 25,549 | .005 | .004 | .008 | 229,543,936 |
| 1,024 | 29,529,641 | 6,008,051 | 1.119 | 2.048 | 4.183 | 822,824,960 |

A vectorized cue scan plus nearest endpoint took about 8.48 ms at capacity. The real Full checkpoint was 4,032,971 bytes, collection HTML 601,029 bytes. Final capture CPU ms/decision was 53.75 Control, 56.50 Motor and 57.03 Full, with peak RSS about 526–534 MB per worker. These concurrent measurements do not establish production throughput. Check actual server headroom including both generations, serialization peaks and social storage before any pilot.

## Limits of verification

Managed Chromium rejected file URLs. The offline test loaded the exact HTML with networking disabled via Playwright setContent. It checked real and scripted selection, the augmented score, pre-reveal pause, reveal, keyboard stepping, blind handoff, fragment restoration and never-recalled filtering. Leave OFFLINE_CONTENT unset to exercise direct local opening on a machine permitting file URLs. Native Windows Edge and Chrome opening, full-capacity rendering with all images, physical disk exhaustion, a private social lineage and long-duration behavioral stability remain unverified. Some edge cases use unit fixtures rather than end-to-end replay. In particular the combined social overlap test injects candidate offers, and the blind partial-block test restores memory independently of the host. Duplicate detection uses primitive kinds and initial cues and may conflate different routes. The optional bundle deduplicates frames within a generation but rewrites changed bundles. No scientific pilot is authorized by these results.
