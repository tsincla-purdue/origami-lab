# Stage 3.1 · Disposable verification

Reviewed and fetched main both resolved to d0bc425 on December 11, 2026. Linux x86-64, four CPU quota, Python 3.12.14, PyTorch 2.11.0+cpu, NumPy 2.5.5, Node 24.22.3, system Chromium. The development fixture uses the existing seed-13 untrained model and synthetic developmental cache, feature seed 17 and worker seed 17. No personal examples were seeded. No production files were used.

## Reproduction

Use the worldmodel requirements in an active virtual environment. Run in a clean checkout. The shell driver packages the individual commands used here. The actual verification ran the arms concurrently in separate directories and repeated runs as implementation progressed. Set REVIEWED_CHECKOUT to a separate built checkout at d0bc425 for the unmodified reference. Otherwise both baseline commands run flag-off in this checkout.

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
bash scripts/verify-autobiography.sh "$new_directory"
python -m worldmodel.calibrate31 "$new_directory/parent/experiences/00000001/cache.pt"
python -m worldmodel.benchmark31 "$new_directory/newfull" 0
python -m worldmodel.benchmark31 "$new_directory/newfull" 1024
python -m worldmodel.report31 "$new_directory/newfull"
```

Type checking, both builds, 306 TypeScript tests, 93 worldmodel Python tests, 66 Playwright tests, 11 independent material audits and the Stage 2.8.2 shared pilot passed. The material audit needs the build produced by test:browser. An initial attempt before build failed to load the fixture exporter. The pilot verified cancellation, two pulls, pointer opening, transfer and replay. It exercised the existing shared pilot separately from Stage 3.1.

The driver interrupts generation 2 to retain the verified 250-decision parent and runs to 750, with 250-decision episodes, train-every 2, one optimizer step, trace-every 1 and diagnostics skipped. The reviewed code, current flag-off code and Control matched motor, tactile, retina and forecast hashes, decompressed material histories, observations and retinal bytes, behavior, optimizer and decoded policy, temporal and Stage 2.8.1/2.8.2 state. A separate generation-3 interruption before ledger commit regenerated the identical Full checkpoint contents, including memory RNG, IDs and evidence digest. A corrupt latest generation also rolled back and reproduced Full. Silent disabling and changing arms failed. Removing playback allowed policy loading and export with gaps. Tests cover simulated low storage, missing evidence, writer exclusion, unchanged export input timestamps and bytes, an active partial block with a pending observation, overlap attribution, no-op removal, random choice and independently calculated ranking changes.

On separate copies, the normal validation, check-extension and authorization switches were exercised from 750 to 1,000 decisions followed by Full launch and inspect. A paper authorization at 250 to length 500 yielded one ordinary and fifteen interesting memories across two episodes, with no same-sheet recall. These were listener-free, non-social disposable runs. See [operator notes](../CLYDIE-AUTOBIOGRAPHY-STAGE31.md).

## Observations

The first sheet after activation at 250 admitted eight items per arm. All recalls occurred on the next sheet starting at 500. Each arm ended with sixteen interesting memories. There were no eighth complete blocks in the 250-decision sheets. Quiet or repetitive admissions numbered 6, 7 and 8 for Control, Motor and Full.

| Arm | Eligible | Associative / spontaneous | Missed draws | Unique | Active decisions | Offers | Movement changes | Consequence changes | Random | Personal only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 189 | 2 / 1 | 4 | 2 | 16 | 12 shadow | 1 shadow | 1 shadow | 5 | 0 |
| Motor | 211 | 1 / 1 | 4 | 2 | 9 | 12 | 3 | 1 shadow | 2 | 4 |
| Full | 193 | 3 / 0 | 3 | 3 | 12 | 15 | 1 | 3 | 2 | 1 |

All eight attempts stalled. No joint returns. Full began with vision already near in all three cases. At decision 542 the ordinary and added movement winners had different predicted touch distances, about .46809 and .46851. At 543 a different native movement won after reranking. Direction of predicted approach agreed with realized change on 8/12 touch and 6/12 vision predictions in Full. The comparable fractions in Control were 8/16 and 6/16, and in Motor 7/9 and 4/9. These include agreements on no approach. A later view can also reflect intervening actions.

One event per arm had a matched comparison. For Full at 708, best touch improvement was .0576 versus .0203 and visual improvement was .00695 versus .00787. Control at 715 had touch improvement .0985 for both and vision .00118 versus .00129. Motor at 691 had touch .0326 versus zero with no visual improvement for either. Five events were unmatched. The first event was M00004 at 542 in each arm. Seeded uneventful cases include Control M00004 at 680, Motor M00001 at 691 and Full M00008 at 678. Histories diverged after movement offers became live. There is no basis here for a claim of flexible recovery.

## Calibration and resources

Lag-43 pairs on the disposable parent gave median and 90th percentile RMS .01170 and .02590 for touch, .000187 and .00534 for visible pooled fields. The .05 and .011 scales round approximately twice those upper quantiles, with floor 1e-8. A .01 perturbation over one 4 × 4 patch measured .2273 versus .9091 over the full field. Among 147 compatible lagged cues 24 fell within .035. Lagged pairs include recurring blank paper and contacts. They are a proxy for unrelated observations. The .08 near and .06 progress settings are provisional engineering thresholds, checked against repeat and gap fixtures. Calibration on trained sensory coordinates remains open. The proposed cadence was unchanged.

The synthetic stress test duplicates a long window with separate indices. It includes checkpointing, export without optional images and 100 vectorized lookups at capacity. The RSS includes Python, PyTorch, the original fixture and synthetic copies.

| Slots | Checkpoint bytes | Export bytes | Write seconds | Export seconds | CPU seconds | Peak RSS bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 20,969 | 24,745 | .008 | .006 | .012 | 267,472,896 |
| 1,024 | 29,425,769 | 5,319,119 | .889 | 1.513 | 3.203 | 861,528,064 |

A vectorized cue scan plus nearest endpoint took about 7.2 ms at capacity. The real Full checkpoint was 4,027,147 bytes, collection HTML 568,321 bytes. Final capture CPU ms/decision was 37.0 Control, 37.8 Motor and 39.5 Full, with peak RSS about 584–592 MB per worker. These concurrent measurements do not establish production throughput. Check actual server headroom including both generations, serialization peaks and social storage before any pilot.

## Limits of verification

Managed Chromium rejected file URLs. The offline test loaded the exact HTML with networking disabled via Playwright setContent. It checked real and scripted selection, the augmented score, pre-reveal pause, reveal, keyboard stepping, blind handoff, fragment restoration and never-recalled filtering. Leave OFFLINE_CONTENT unset to exercise direct local opening on a machine permitting file URLs. Native Windows Edge and Chrome opening, full-capacity rendering with all images, physical disk exhaustion, a private social lineage and long-duration behavioral stability remain unverified. Some edge cases use unit fixtures rather than end-to-end replay. In particular the combined social overlap test injects candidate offers, and the blind partial-block test restores memory independently of the host. Duplicate detection uses primitive kinds and initial cues and may conflate different routes. The optional bundle deduplicates frames within a generation but rewrites changed bundles. The offline report gives retained-case statistics, with lifetime counters kept separately. No scientific pilot is authorized by these results.
