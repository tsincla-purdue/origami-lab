# Stage 3.3 verification · December 14, 2026

**No changed physical winner in disposable natural play.** Full and Shadow each selected 117 links and learned 89 distinct question/endpoint pairs across 32 endpoints. Comparison selected 111 and learned 88. None of the three changed even one ranked action. The changed-action path worked in controlled tests. The running mean and nearest previous input both beat the Bayesian prediction on these small untrained samples.

The fetched main SHA matched the reference `bc478141b6cadaae6f5b4e140f10076bd141256c`. The [operator guide](../CLYDIE-THOUGHT-STAGE33.md) describes the limits and archive. The [viewer excerpt](../encounters/thought.html) contains seven retained decisions from a genuine run of the disposable agent. The branch has no trained or private parent. No server work, production extension, pilot, merge or human tactile evaluation was performed.

## Reproduction

Linux x86-64, AMD EPYC 9V74, four CPU quota, Python 3.12.14, torch 2.11.0+cpu, NumPy 2.5.5, Node 24.22.3, npm 11.19.1, TypeScript 6.0.3, Vite 8.3.8, Vitest 5.1.1, Playwright 1.57.0, Debian Chromium 156.0.8078.79. Use fresh paths. The scripts below consolidate the commands exercised in stages, including reruns after adding instrumentation. Only their new test directories receive synthetic plan authorizations or corruption. Run from the implementation checkout.

```bash
python -m venv /tmp/think
source /tmp/think/bin/activate
python -m pip install -r worldmodel/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu numpy==2.5.5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ORIGAMI_CHROMIUM_PATH=/usr/bin/chromium
export npm_config_cache=/tmp/npm OFFLINE_CONTENT=1
npm ci
npm run build
npm test
npm run worldmodel:build
npm run social:build
npm run test:browser
python -m unittest worldmodel.test_thought
python -m unittest discover -s worldmodel -t .
MKL_CBWR=COMPATIBLE python -m unittest discover -s worldmodel -t .

git clone --no-hardlinks . /tmp/ref33
git -C /tmp/ref33 checkout --detach bc47814
ln -s "$PWD/node_modules" /tmp/ref33/node_modules
(cd /tmp/ref33 && npm run worldmodel:build && npm run social:build)
REVIEWED_CHECKOUT=/tmp/ref33 bash scripts/verify-autobiography.sh /tmp/test31
bash scripts/verify-thought.sh /tmp/t33 /tmp/test31 /tmp/ref33
bash scripts/benchmark-thought.sh /tmp/t33 /tmp/test31
python -m worldmodel.example33 /tmp/t33/full /tmp/excerpt.html
node scripts/test-thought.mjs /tmp/excerpt.html
```

- All three builds passed. Vitest passed 306 tests across 34 files. Playwright passed 66 in 3.2 minutes including pointer and touch folding, opening, upper layers, dog-ear carry, crease retention, pinning, replay and Undo.
- The 12 disconnected and integration tests passed under default math. Default discovery initially had one failure in 113 tests before the last three cases were added. The exact dictionary comparison in `NextViewTests.test_retrieved_candidate_uses_the_same_next_view_score` saw 0.5046940200322582 versus 0.504694020032258 for single and batched tactile gain. It failed identically on untouched bc47814. With MKL compatible dispatch, final discovery passed all 116. No tolerance or legacy code change for that discrepancy. The disposable comparisons used default dispatch on both sides.
- Existing Stage 3.1 verification gave `base absent matched 750`, `base newcontrol matched 750`, `newfull interrupt matched 750` and `newfull fallback matched 750`. Missing imagery retained the same scientific totals. Chromium policy blocked direct file navigation. With the repository's OFFLINE_CONTENT approach, the tests read the HTML bytes into an offline page. Real full, compact, legacy, turnover and scripted exports passed. The new test checks pause, score, source, masks, keyboard, missing and evicted evidence and inert markup. Direct file navigation remains unverified on this machine.
- Inputs use fixture seed 13 and policy seed 17. The private generator starts at 3328. A new fork of generation 3 at 750 decisions had two verified generations, 16 retained records, ordinary retrieval enabled, invitations disabled and an empty social catalogue. The fixture uses two 500-decision sheets, four 250-decision episodes, one thread and one optimizer step every two episodes. It skipped the diagnostic battery. The learner reached three optimizer steps from one. The presence of human-derived retrieval in a populated inherited catalogue remains unverified.
- The clean reference, flag absent and Shadow agreed through 1,750. The checker compares original decisions, actions, tactile and retinal histories, forecasts, source offers, decoded adaptive and optimizer state, original generators, Stage 3.1 memory and accounting, mechanics, experimental histories and replay bytes. It excludes timings and host nonces. Every arm had one completed physical move per tick. Four generation files of compact rows decompressed to exactly 1,000 consecutive decisions, with all compressed hashes verified. Full retained 510 detailed decisions and 490 without detail. Comparison retained 511. Missing archives leave explicit gaps.
- The script interrupts generation five after serialization before ledger publication, damages generation four, rejects omission and a different mode, regenerates, interrupts again and resumes. `full retry matched 1750` included decoded thought state and identical archive bytes. Generation six also ended with active root 1484. Replacing damaged generation seven reproduced the uninterrupted final state. In a separate copy sending SIGTERM to the Node launcher during capture stopped at decision 1,000 with 250 remaining on the sheet. Resuming the same command matched through 1,750. Wrong parent, missing assets, failed optional writes, low disk and interruption during staging have unit coverage. Disk pressure was injected, without filling a filesystem.

## Engineered trace

The test pool has P at 10 with touch 0 and no view, Q at 20 with touch .15 and view .01, R at 30 with touch .6 and view .01, S at 40 with touch .6 and view .03. Each coordinate is constant within each vector. Movement starts are absent. This isolated fixture disables exploration to specify the transitions.

| Decision | Before F, A | Selected link | After F, A | Evidence |
|---|---|---|---|---|
| 100 | empty | P → Q by touch | P, Q | d=.10, gain=.34657359, score=.60653066 |
| 101 | P, Q | Q → R by view | Q, R | d=0, score=1, first promotion |
| 102 | Q, R | R → S by touch | R, S | depth 3 |
| 103 | R, S | R → Q by view | R, Q | branch and return |

The same unit input after one update has gain .20273255. The prior endpoint scores zero even through a new alias. Tests compare the direct ridge solve, both directions, hidden-answer permutations, evaluator removal, suffix gaps, missing masks, 27-proposal cap, decay, revisits, direct reminders and pending rollback. A close native ranking fixture changes candidate 4 to candidate 3 on a later decision. A real paired agent seals and learns the new move. Shadow only records it. Active recall, random draws and forced continuations suppress the change.

## Unscripted disposable findings

All rates below use 1,000 physical decisions per arm. These are single continuations under the untrained fixture. Blank-like and very common sensations are plausible confounders.

| Measurement | Full and Shadow, each | Comparison |
|---|---:|---:|
| Quiet / no surviving slot | 883 / 557 | 889 / 556 |
| Seeds / registered / no promotion | 15 / 6 / 9 | 17 / 7 / 10 |
| Median / longest ended duration | 28 / 74 | 17 / 68 |
| Promotions / renewals / branches | 68 / 41 / 36 | 58 / 46 / 42 |
| Returns to visited node / repeated destination within 8 | 54 / 18 | 41 / 24 |
| Direct duplicate reminders | 0 | 0 |
| Eligible seed / promoted | 160 / 187 | 151 / 202 |
| Suppressed by recall / random while occupied | 43 / 53 | 42 / 49 |
| Sum of age-weighted coefficients, seed / promoted | 10.797 / 18.945 | 10.508 / 19.648 |
| Registration lost slot / short follow-up | 4 / 2 | 5 / 0 |
| Sustained / strict / late changes | 0 / 0 / 0 | 0 / 0 / 0 |

Full and Shadow each had four misses and two censored follow-ups for both the target and control. Comparison had five misses and two already present, with four misses, two already present and one unmatched control. The sustained fraction was zero using either denominator. All arms had 127 random draws, nine blind ticks, one exact consecutive movement repeat, seven action types and no realized fold or opening. On the first and second sheets respectively there were 392 and 380 moves, 424 and 400 tracing decisions, six and zero grip continuation moves, and six and one unfold proposals executed. Interpret offer, action and material effect separately.

| Question | Full updates / repeats | Comparison updates / repeats | Full posterior / running mean / nearest RMS | Comparison posterior / mean / nearest RMS |
|---|---:|---:|---|---|
| Touch → view | 31 / 11 | 31 / 13 | .00500 / .00280 / .00399 | .00500 / .00279 / .00363 |
| View → touch | 31 / 10 | 31 / 4 | .02042 / .01149 / .01466 | .02034 / .01148 / .01500 |
| Movement → touch | 27 / 7 | 26 / 6 | .02116 / .01180 / .01383 | .02261 / .01192 / .01683 |

Shadow matched Full. Each question generated 2,196 proposals in Full and 2,100 in Comparison. Baselines compare first visits, excluding one cold case per question. The nearest baseline uses scaled input space. Full's mean per-selection pre-update RMS including revisits was .00458, .01731 and .01918 respectively.

A separate held-out exercise used hash seed 3313. One of just two represented sheets was withheld, starting at 500. At 1,750, eight examples per question gave Full and Shadow RMS .00265, .00965, .01178. Comparison gave .00265, .01065, .01272. This tests a shared frozen set and exclusion plumbing. It cannot estimate a curiosity advantage.

### Disposable key check before scaling changes

All 16 records supported all three questions, with 48 neighbors per question and no empty searches. The table gives normalized key distances and pairwise unit-feature separation. Low contrast means standard deviation below 5 on the retained 8-bit thumbnail. None of the 144 selected thumbnails were missing or low contrast. This proxy does not identify blank paper semantically.

| Key | Distinct | Median / max d | Exact zeros / tied queries | Nonlinear activations above .99 absolute | Median feature separation |
|---|---:|---|---:|---:|---:|
| Touch | 13 | .000162 / .00663 | 8 / 5 | 0% | .00622 |
| View | 16 | .01104 / .02081 | 0 / 0 | 33.13% | .33528 |
| Starting touch | 14 | .000630 / .00837 | 3 / 1 | 0% | .24639 |

Touch inputs were weakly separated. Visual saturation deserves review. All distances fell far inside .20. Scales and cutoffs were left unchanged. Repeat on an approved stopped parent before interpreting them.

## Cost and limits

Each measurement covers 1,000 physical decisions starting from the same disposable generation. Synthetic empty and full starting pools allow normal subsequent admissions. The full stressor repeats a real path with distinct negative synthetic dates. One worker, no warm-up discarded. Median and p95 are elapsed milliseconds inside decide. Throughput includes observation, verification and checkpoint publication. RSS is peak Python resident bytes. Other tests shared the machine, so these are indicative single runs.

| Initial pool | Arm | Median / p95 ms | Decisions/s | Peak RSS | Final checkpoint bytes |
|---|---|---:|---:|---:|---:|
| 0 | absent | 15.75 / 28.25 | 23.86 | 599552000 | 4496587 |
| 0 | Shadow | 16.08 / 33.21 | 22.45 | 652541952 | 5084763 |
| 1024 | absent | 15.86 / 32.63 | 20.06 | 1195438080 | 34864907 |
| 1024 | Shadow | 20.79 / 53.78 | 16.44 | 1260507136 | 35452891 |

Full-pool median rose 31%, p95 65%, throughput fell 18%. Instrumenting the three sequential hooks on the full pool measured mean 0.97 ms for preparing thought, 3.23 ms for observer preparation including the ordinary pool matcher and matched control search, and 2.44 ms for ranking and candidate evidence. Empty-pool means were .33, .08 and 2.27 ms. The full matcher and detailed forecast recording warrant profiling before any pilot. No cadence change was used.

| Start | Peak extra policy bytes per generation | Peak compressed detail bytes | Mean archive bytes per 500 decisions | 400 × 2500 projected archive bytes | Export seconds |
|---|---:|---:|---:|---:|---:|
| Empty | 588443 | 2582453 | 103124 | 206247000 | .535 |
| Full synthetic | 588251 | 2429542 | 78766 | 157531000 | 2.088 |
| Natural Full | 589339 | 2750968 | 150344 | 300687000 | .916 |
| Natural Comparison | 593115 | 2775939 | 145677 | 291354000 | .678 |

Projection multiplies observed per-decision rates by one million. Checkpoints and display bundles roll over two generations. Budget up to 48 MiB combined additional reachable policy and display state plus temporary publication space. SQLite, ordinary lifetime, traces and social storage remain separate. Export times cover loading, verification and HTML serialization. These short runs do not establish steady-state storage or calibration. No ceiling increase indicated here.
