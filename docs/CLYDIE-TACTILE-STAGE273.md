# Clydie Stage 2.7.3 tactile interaction fidelity

The shared playground now previews the held paper from the same tactile commands it will send to the host. The visible paper stays at its last verified state during a preview. A local drag shows the moving packet, prospective crease, aligned feature and landing. A mark shows as a solid ring at an accessible intersection, a dashed ring around an existing mark, or a neutral dashed ring at an unavailable location. The filled material mark appears after the browser verifies the host's recorded command.

## Interaction audit

| Path | Standalone | Shared and what changed |
| --- | --- | --- |
| Pointer input and scheduling | Uses the common Pointer Events adapter with one latest motion per animation frame. Its gesture interpreter receives screen points directly and can recognize a long press for pinning. | The same capture, cancellation, and animation-frame adapter drives local preview. Pointer samples still go through the Stage 2.7 bounded compiler. One coordinate conversion is reused for the frame's latest event. |
| Motion and validation | Projects the current gesture from screen position and validates interpretations through the paper engine. | A drag runs virtual tactile commands, including short motor moves, exposure checks, and accumulated snap hysteresis. The client keeps reversible checkpoints for the unchanged prefix of the compiled commands. If sampling changes any earlier command, the client discards the affected suffix and recomputes it. This keeps the held preview exact for the sampled path. |
| Release | The interpreter projects and validates the final motion. | The held preview no longer simulates a release on each frame. The complete gesture, including release, is simulated at submission. The preview prediction is compared with the unchanged host execution. |
| Snap and moving material | The paper view draws the selected packet, prospective crease, landing and relevant lines. Screen-space thresholds depend on pointer type and the view transform. | Reuses the packet, crease, landing and constraint rendering. A solid alignment guide and landing ring appear only while the tactile grip has a real snap. Their removal shows snap loss. The pilot keeps the existing 400 virtual pixels per material unit and tactile hysteresis. Its tolerance can look different on a resized display or with touch. |
| Intersections and marks | Can preview material intersections before inserting a mark through its standalone controls. | The local probe performs the canonical begin-trace command on a reversible branch and shows the exact tactile contact. The pointer still submits begin-trace followed by mark through the existing compiler. The host can refuse the mark. A covered or unresolved location stays unavailable unless the exposed tactile interpreter identifies a contact. |
| Redrawing | Keeps the paper render separate from gesture overlays. | Caches the posed paper, stable SVG layers and marks. Pointer frames update the overlay and relevant feedback, while server polling continues to reconcile lease and revision changes. |
| Autonomous playback | Displays replayed material and history. | Uses the same packet, snap, contact and mark cues for verified motor-record playback. Acquisition and loss use the recorded event coordinates. A prospective fold stays translucent until the material changes. Background catch-up may skip intermediate frames while a watched response gives significant changes time on screen. The browser alone controls playback pacing. |

Both interfaces share a geometry and snapping implementation. The shared playground uses one action vocabulary for human and autonomous play. Pinning, independent layer choice, and the standalone screen-space snap toggle are outside the shared tactile protocol.

## Reproduce the comparison

Use Node 24, install the checkout's packages, and build both browser applications. Use the Stage 2.7.2 merge revision `64aafb2369518dea58e9ba041c789dcb965a8645` for the optional before comparison. Build its shared assets separately, then pass the absolute path to that checkout's `.social-build`. Chromium is headless by default. Set `ORIGAMI_CHROMIUM_PATH` if supplying the installed executable. The benchmark uses only loopback fixtures on ports 19405–19407.

```bash
npm run build
npm run social:build
node scripts/benchmark-tactile-preview.mjs "$previous_checkout/.social-build" > pointer-preview.json
mkdir -p captures
node scripts/benchmark-tactile-preview.mjs --matched-only captures
```

The benchmark opens the same generated sheet in each interface and uses the same paper coordinates for a continuous drag toward, away from, and back to a corner. The enriched sheets have two facets, five creases, and up to 219 construction attempts, matching the maximum history count seen in the disposable Stage 2.7.2 2,500-decision run. The controlled geometry lets the benchmark measure history growth with facet and crease counts held constant.

Each case uses three repeats of 66 mouse moves. The harness measures input timestamp to completion of the animation-frame callback that updates the SVG, along with callback intervals and callback processing time. The opt-in renderer spans separate geometry, validation and other non-render processing from rendering and SVG updates. Measurements end before the compositor presents pixels. The baseline bundle supplies complete callback measurements. Run while other jobs are idle for more stable tails.

The matched fixtures exercise a corner-to-corner drag, snap acquisition, hold and loss, alignment to a retained crease, opening an accessible folded flap with and without a mark, an interior failed grab, and discovering a mark candidate. The test cancels the preview drags and checks the underlying geometry. The standalone suite and the real shared pilot fixtures additionally commit folds, mark an intersection, test unfolding and flipping a persisted marked sheet, and compare the material to replay. The real shared pilot covers mouse, touch and pen, including cancellation before a gesture is recorded.

## Measured responsiveness

Headless Chromium 156 at 1,160 × 1,060, with four logical CPUs available to the benchmark. Each interface and sheet combination recorded 198 drag frames. Values are p50 / p95 in milliseconds.

| History attempts | Interface | Input to preview | Frame interval | Geometry, validation and other computation | Rendering |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Standalone | 11.2 / 14.5 | 16.7 / 32.4 | 0.2 / 0.6 | 0.7 / 2.7 |
| 0 | Shared | 13.0 / 19.9 | 16.7 / 32.5 | 2.2 / 8.8 | 0.6 / 0.9 |
| 31 | Standalone | 13.2 / 14.2 | 16.7 / 17.0 | 0.4 / 0.7 | 0.6 / 0.9 |
| 31 | Shared | 14.6 / 32.1 | 16.8 / 33.6 | 6.1 / 22.2 | 0.6 / 1.0 |
| 127 | Standalone | 13.2 / 13.9 | 16.7 / 17.1 | 0.3 / 0.9 | 0.6 / 0.9 |
| 127 | Shared | 15.5 / 44.0 | 19.4 / 62.7 | 7.3 / 36.0 | 0.6 / 1.7 |
| 219 | Standalone | 13.4 / 14.2 | 16.7 / 16.9 | 0.3 / 0.7 | 0.6 / 0.8 |
| 219 | Shared | 15.0 / 31.6 | 16.9 / 33.6 | 6.8 / 20.3 | 0.5 / 1.1 |

On the fresh sheet, shared p95 input latency fell from 22.8 ms in Stage 2.7.2 to 19.9 ms. On the 219-attempt sheet, shared median input latency fell from 22.3 to 15.0 ms and callback processing fell from 13.2 / 22.4 ms to 7.4 / 21.1 ms. Across the enriched fixtures, shared p95 preview latency ranged from 31.6 to 44.0 ms. Most of that processing time is outside SVG rendering. The full results include maxima and the Stage 2.7.2 comparison. [Benchmark results](verification/stage273/pointer-preview.json)

## Visual evidence

- [Corner snap in the shared playground](verification/stage273/corner-snap.png)
- [Crease alignment in the shared playground](verification/stage273/crease-alignment.png) and [the matched standalone preview](verification/stage273/standalone-crease-alignment.png)
- [Available material intersection](verification/stage273/mark-ready.png) and [accepted mark](verification/stage273/mark-confirmed.png)
- [Recorded autonomous snap](verification/stage273/autonomous-snap.png)

## Scientific regression checks

The 2,750-decision no-visitor run matched the Stage 2.7.2 extended-paper run in motor, tactile, retinal, forecast, replay and material fingerprints. Both retained decoded checkpoints matched. A real browser fold committed 50 human primitives and retained 250 autonomous learning targets. Its canonical replay, Bayesian update count, human-target exclusion, catalogue eligibility and compact evidence verified. Touch and pen cancellations left the journal and gesture quota intact. The interrupted-encounter check preserved the acknowledged orphaned primitive and resumed with 250 autonomous decisions. The layered fixture restored a compact material checkpoint across an episode boundary, then verified replay and the mark's material coordinates after unfolding and flipping. Mirror unit coverage restores a checkpointed active grip and checks that a speculative release preserves it.

All verification used disposable data. Genuine interaction feel on the Surface remains a human acceptance check.
