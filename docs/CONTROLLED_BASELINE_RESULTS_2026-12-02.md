# Controlled AR/diffusion baseline: 2 December 2026

The standalone comparison is complete: thirty counterbalanced 120-second trials
produced 4,489 completed responses, all naturally terminated and structurally
complete, with no completed-request deadline misses. **The frozen >=95% held-out
acceptance target failed for both systems: AR 91/96 (94.79%); diffusion 76/96
(79.17%).** These are reproducible complete-system diagnostics with unequal
quality, not an equal-quality baseline or a game-scheduling result.

The best tested diffusion budget is **35 positions / 35 steps**. On calibration
it accepted the same 16/18 cases as 64/64 while reducing mean request time from
about 2.197 to 1.111 seconds (1.98x faster). A separately validated host-copy
optimization reduced diagnostic latency about 12.9% at 35/35. These improvements
do not remove the held-out decision errors.

Portable selected evidence, including each trial and all held-out responses:
[JSON](results/controlled-baseline-2026-12-02/controlled-baseline.json),
[SVG](results/controlled-baseline-2026-12-02/controlled-baseline.svg), and
[PNG](results/controlled-baseline-2026-12-02/controlled-baseline.png).
The [response-contract audit](results/controlled-baseline-2026-12-02/matrix-response-contract-audit.json)
and [corrected survival qualification](results/controlled-baseline-2026-12-02/survival-v7-qualification.json)
provide additional portable checks without publishing private images or assets.
See the [protocol](EXPERIMENT_PROTOCOL.md), [implementation record](IMPLEMENTATION_LOG.md),
and [runbook](CONTROLLED_BASELINE_RUNBOOK.md) for the executable workflow.

## 1. What an action means in this experiment

An offered action is one scheduled request containing a frozen fighter state and
instructions to choose attack, dodge or retreat and supply a complete factual
explanation. Both systems receive the same policy, three worked examples, state
and allowed explanation sentences. They use their native chat templates, with a
fixed template date, and ordinary greedy generation. Neither receives the correct
answer for the requested state or uses constrained decoding.

A useful action requires natural EOS, the exact two-line format, the correct
policy decision, the true branch explanation, and arrival-to-response latency
within 5,000 ms. The evaluator checks all these conditions. A sentence can be
fully formed yet wrong. This controlled-language task measures structured
decision/explanation service, not open-ended prose, gameplay optimality, or an
NPC controlling the survival game.

There is one outstanding request and no queue. Arrivals while busy are explicitly
skipped. All offered arrivals remain in the success-fraction denominator. A
running request drains after the arrival window and its drain time is included
in elapsed APM. Client QPC arrival-to-response latency and service time are kept
separate. HTTP success, reciprocal mean service time and parser acceptance are
not substitutes for achieved useful APM.

The held-out quality suite contains 96 states, 32 per action, disjoint from the
18 calibration states by health/distance pair. A balanced 12-state performance
subset was frozen **before any held-out outputs**. Performance repetitions reuse
that subset; they are not thousands of independent quality-test cases.

## 2. Diffusion budget selection

The selected three-example workload was tested in two shuffled calibration
rounds, with retained warmups and all outputs preserved. Repeated outputs agree;
counts below are per 18-case round, not 36 independent states.

| Positions / steps | Accepted / 18 | Naturally complete / 18 | Approximate mean seconds |
| --- | ---: | ---: | ---: |
| 32 / 32 | 14 | 18 | 0.999 |
| **35 / 35** | **16** | **18** | **1.111** |
| 40 / 40 | 14 | 17 | 1.280 |
| 48 / 48 | 15 | 17 | 1.569 |
| 64 / 64 | 16 | 18 | 2.197 |
| 35 / 24 | 15 | 18 | 0.754 |

Selection maximized the minimum acceptance fraction across rounds, then minimized
mean latency. The faster 24-step candidate lost acceptance. The selected 35/35
budget is the best **tested** setting on this task among these candidates, not a
proved global optimum. Original open-ended and zero-example tracks are retained
separately; their scores must not be mixed with this track.

The canvas covers generation positions, including special/end markers; it is
not a requirement that the user see 35 ordinary text tokens. On the 96-state
held-out suite, reported output counts were AR mean 21.00, sample SD 2.843,
range 17-23; diffusion mean 21.406, sample SD 2.886, range 17-24. Backends differ
in EOS/output-count semantics, so these are **reported counts**, not a claim of
identical visible length. The older roughly 35-token AR observation concerned a
different open-ended workload. No budget was retuned after held-out access.

## 3. What has been matched, and what remains different

| Aspect | AR | Diffusion | Interpretation |
| --- | --- | --- | --- |
| Model | Llama 3.1 8B Instruct | LLaDA-MoE-7B-A1B-Instruct | Different training and capabilities remain. |
| Learned parameters | 8,030,261,248 | 7,356,880,896 total; publisher about 1.4B active/token | Dense versus 64-expert/top-8 MoE; not equal arithmetic. |
| Weight preparation | Verified original BF16 to stock Q4_K_M, no imatrix | Verified original BF16 to stock Q4_K_M, no imatrix | Removes the earlier asymmetric imatrix procedure. |
| Engine | Same pinned llama.cpp source and isolated CUDA build/DLLs | Same, with native sampler and validated selective host copies | Backend provenance is now symmetric; algorithms differ. |
| Runtime capacity | Context/batch/microbatch 512; 8 threads; one sequence | Same | Common task capacity, explicit launch settings. |
| Placement | Full repeating/output-layer CUDA offload verified | Full offload verified | Stock input-embedding placement is separately recorded. |
| Attention | Causal; Flash Attention on | Bidirectional; Flash Attention off | Best validated per-system settings, not identical attention semantics. |
| CUDA graphs | Enabled in build/runtime configuration | Enabled; actual replay observed in separate trace | AR actual replay has not been separately traced here. |
| Cross-request cache | Disabled; `cache_n=0` checked on every response | No retained prompt cache | Cold-request primary baseline. |
| Within-request cache | Normal F16 causal K/V retained | No K/V reuse across changing bidirectional canvases | Keep the correct efficient algorithm for each. |
| Output work | Greedy until EOS, cap 64 | Fixed 35 positions / 35 steps, CPU FP64 confidence reduction | Equal useful task, different generation mechanism. |
| Offered load / deadline | Same seeded traces, single outstanding, 5 seconds | Same | Same service policy and all-offered denominator. |

Both use upstream `0a1ef309cdbb9f2024f58a38fb4c42352c5db569`, MSVC/CUDA
release builds on the same RTX 5070 Ti (16,303 MiB reported), driver 610.88, and
Ryzen 7 7700X (8 cores / 16 logical processors). EXE, model, DLL and build-info
hashes are retained in the portable evidence. The AR weight SHA256 is
`5d6d45573a5605c13a7dfdf5b60eb08ae738546aac2af26d5c98cdb4a6bcb656`;
diffusion is `ddf819707d1554b115a45007df677428517fbf4ff9086e0739d2971f0273d026`.

All 291 AR learned source tensors passed exact BF16 conversion checks after the
declared Q/K layout permutation; 64 derived RoPE constants were independently
checked. Those constants explain the historical 64-element discrepancy in the
AR parameter count. Original AR shards/config/vocabulary/index match official
hashes; the pinned public-mirror chat-template configuration is an explicitly
recorded variant. Different vocabulary, matrix shapes, routing, activation
arithmetic and sampler work remain system differences. The comparison cannot
attribute their combined effect to diffusion versus autoregression alone.

## 4. Optimization and numerical correctness

The accepted native adaptation changes only which contiguous GPU-to-host logit
ranges are copied, preserving original row offsets. It leaves transformer work,
the full output projection, GGML graph and CUDA kernels unchanged. CPU/CUDA copy
probes are bit-exact. All 18 selected calibration canvases match the preserved
stock full-readback output IDs for full, canvas-only and masked-only copies;
sampler, raw rendering and pause/stop/recovery checks pass.

Diagnostic means were 1.264409 s full, 1.111526 s canvas-only, and 1.101751 s
masked-only: about 12.9% lower latency for masked-only. First-case logical bytes
requested over a whole request were 8,846,315,520 / 770,201,600 / 396,103,680.
These are calculated copy ranges, **not a measured PCIe traffic counter**, and
these instrumented timings are separate from the sustained matrix. Earlier
projection pruning changed output IDs; a GGML row-selection variant crashed.
Both rejected variants and their failures remain available.

Publisher/native CPU float32 probes agree on 24/24 choices, maximum winning
probability discrepancy 2.57e-6 and maximum logit discrepancy 2.48e-5. This
supports conversion/equations on those probes. Reduced-precision backend parity
remains unresolved: publisher CUDA BF16 versus retained native CUDA BF16 agrees
21/24, maximum winning-probability discrepancy 0.12766. Native BF16 full raw
logits were not retained for that comparison. Publisher CPU F32 versus its own
CUDA BF16 agrees 22/24; this varies both device and arithmetic, so it does not
isolate the cause. Full-resident publisher BF16 exited while loading without a
Python exception; the successful layer-streamed diagnostic is not a throughput
baseline. Do not describe that exit as a proven OOM.

Native qualification v2 independently verifies sampling from **actual retained
CUDA logits**, tokenization, deterministic repeats, frozen progress during an
acknowledged pause, resumed output, stop/recovery and invalid requests. It does
not establish publisher CUDA probability equivalence. Manual pauses occur at
synchronized complete denoising steps, not within kernels.

A separate direct-worker Nsight diagnostic observed 1,130 kernel records and
103 `cudaGraphLaunch` calls over three 35-step requests. Actual diffusion graph
replay is established for that diagnostic. An earlier trace captured only Python
startup, so it is explicitly excluded; its zero graph calls are not evidence of
disabled replay. Profiled durations never enter benchmark timing.

## 5. Held-out quality: a blocking negative result

| System | Accepted / 96 | Acceptance | Descriptive Wilson 95% interval | Attack / 32 | Dodge / 32 | Retreat / 32 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| AR | 91 | 94.79% | 88.38%-97.76% | 27 | 32 | 32 |
| Diffusion | 76 | 79.17% | 70.00%-86.09% | 31 | 13 | 32 |

All 192 responses naturally ended and were fully formed. AR's five errors choose
dodge for attack states. Diffusion chooses attack for 14 dodge states, retreat
for five dodge states, and retreat for one attack state. The principal observed
failure is policy reasoning, especially diffusion's dodge branch, rather than
truncation. Wilson intervals are descriptive for this deliberately balanced
synthetic suite; they are not a guarantee about a population of real game states.
The gate uses the predeclared point estimate, so neither passes.

The metadata/order repair subsequently required exact repeats of all original
IDs, texts and scores. All 192 matched; this is reproducibility evidence, not an
additional independent sample. A continuation freeze records unchanged inference
parameters, workloads, model/runtime bindings and core inference hashes/function
ASTs. No test-set tuning was performed.

A six-example calibration prompt frozen before the original test was also
checked at shared 1,024 context, separate from the primary track. AR accepted
17/18 and diffusion 16/18, all complete. It failed its predeclared requirement
that both accept 18/18, so no successor held-out test was queried or promoted.

## 6. Sustained standalone results

Each of five offered rates has three adjacent AR/diffusion pairs, 120 seconds
per cell, 30 seconds preconditioning, two retained application warmups, identical
offered-case traces within pairs and first-system order alternating within every
rate. There are 30 cells. No model conversion, game, build or profiler overlapped
timed measurements. All 4,489 measured completions were complete and on time;
all cells passed coarse device-telemetry coverage. Skipped arrivals remain losses.

| Offered APM | AR useful APM, mean +/- sample SD | Diffusion useful APM, mean +/- sample SD | AR all-completed APM, mean | Diffusion all-completed APM, mean |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 11.00 +/- 0.00 | 10.00 +/- 0.00 | 12.00 | 12.00 |
| 48 | 44.00 +/- 0.00 | 40.00 +/- 0.00 | 48.00 | 48.00 |
| 96 | 88.00 +/- 0.00 | 38.83 +/- 1.15 | 96.00 | 48.00 |
| 192 | 176.00 +/- 0.00 | 39.65 +/- 1.03 | 192.00 | 47.98 |
| 384 | 175.17 +/- 2.08 | 44.37 +/- 0.47 | 192.00 | 52.01 |

Here useful means correct, complete and on time on the **12-case performance
subset**; it does not mean the separate 96-case quality gate passed. Observed
useful-APM ranges are diffusion 37.5-39.5 at96, 38.5-40.5 at192, 43.883-44.829
at384, and AR173.5-177.5 at384. Zero variation elsewhere reflects repeated
deterministic outcomes on a fixed case schedule, not absence of uncertainty.

Across three trials, skipped-arrival counts at12/48/96/192/384 are
AR 0/0/0/0/1,152 and diffusion 0/0/288/864/1,991. There are no deadline misses
**among completed requests**; dropped arrivals are still unsuccessful offers.
Reported latency quantiles condition on completed requests and cannot be read
as all-offered response-time tails.

![Standalone diagnostic throughput and all-offered success fraction](results/controlled-baseline-2026-12-02/controlled-baseline.png)

The figure shows trial means and observed ranges, not confidence intervals.
**Both systems failed the separate >=95% quality target.** Periodic no-queue
arrivals create staircase throughput: a request just exceeding an arrival period
loses another offer. Changing served-case composition at overload also changes
useful APM. Consequently, the highest measured192/52 completed APM values are
results at tested demands, not estimates of maximum hardware capacity. A denser
predeclared demand grid or a separately specified arrival process would be needed
to characterize the saturation frontier. Do not infer it from reciprocal latency.

The first matrix stopped after six drained cells because global ordering had
left one rate always diffusion-first. A Windows reader then blocked atomic STOP
status replacement. Original logs/status and the recovery annotation are retained;
those cells are excluded from this final matrix. The repaired planner balances
order per rate; bounded Windows sharing retries and delete-sharing readers were
tested on real Windows handles. A CSV-name reporting defect was also corrected
before export. No unfavorable inference outcomes were removed.

## 7. Larger game and current capture limits

The original survival map/GameMode is a populated forest/road/foliage scene with
219 actors and seven pawns in qualification, rather than the light template.
The v4 package passed same-package minimized-start rejection, foreground success,
injected focus-loss detection and visual/load checks at actual1920x1080. Thirty-
second 100/150/200% render-scale diagnostics observed mean whole-device GPU use
34.22/43.37/57.10%, peak VRAM1,711/2,032/2,408 MiB and mean power131/164/198 W.
These are coarse device observations, **not FPS, render GPU time or contention
results**. Raw screenshots contain a machine identifier and stay private.

The clock was held at16:00, player health at100/invulnerable, camera yaw3degrees/s
and movement/look ignored. Review found other gameplay inputs still enabled,
despite a broad input-lock metadata field: clicking to focus could fire a weapon.
The corrected controller disables controller/pawn input processing and reports
an independently checked input-disabled field. Scene/plan gates now require it;
matching model controls check every request setting as well as offered traces.
Two contradictory gamepad axis mappings were removed with exact source-hash
guards. A new package and fresh same-package visibility/scene gates are required
before formal capture; v4 qualification does not qualify the corrected binary.

Four inherited foliage NavCollision cooked-data errors were traced to those
assets' `bCreateOnClient=false`: cooking strips their navigation objects, and
standalone loading creates new objects without cooked data. Resave/recook and an
editor-default initialization attempt both failed; the latter was reverted.
Read-only Unreal probes confirmed the flags. The targeted repair enables client
retention of all four existing objects while preserving
`bGatherConvexGeometry=false`; all assets are backed up and input/output hashes
recorded before saving. Packaging now checks the repair, exact asset set/hashes
and repair-script hash. The fresh v7 minimized-start check passes with none of
the four runtime navigation errors or duplicate input-axis warnings. Positive
foreground/scene requalification also passed for v7. Licensed assets and
backups remain private. Inherited SetReplicates warnings remain separate. The
moving camera and controlled clock/player do not establish deterministic AI.

The corrected v7 package subsequently passed both positive/injected-loss checks
and all four visual/load cases. Actual viewport1920x1080, map/GameMode,
219 actors/seven pawns, input processing disabled, player health100 and clock16:00
were checked in every case. The screenshot was inspected after the windows
closed. All four scene startup logs have zero `Error:` entries, including none
of the four navigation errors. The 30-second scale100/150/200 measurements have
mean GPU utilization34.19/43.49/56.83%, peak device memory1,753/2,093/2,446MiB,
and mean power131.14/163.08/196.08W. These are still whole-device load checks,
not FPS measurements. Package EXE SHA256:
`25b3736e05322bfb0817398d0471d9313c2484b9d6c168952c50f4458040ee99`.

Continuation frozen04, source21ae011, SHA256
`0e7c9d1488d98f25a3309840507f9bdd89d7552740b68345372d530ac8b89e86`,
proves the game/helper changes preserve the original model service. Heldout03
again matches every original ID/text/score (91/96 and76/96); it adds no independent
quality cases. A retained-response audit of the completed matrix confirms
all3,240 AR replies have `cache_n=0` and output IDs; all1,249 diffusion replies
use35 positions/35 forwards/masked readback. Every repeated system/case has one
distinct ID sequence/text. No new inference calls were needed for that audit.

There is **no new qualified game frame capture and no renderer-controlled
diffusion admission** in these standalone results. ETW capture requires Windows
Administrator elevation and the user's foreground assistance. The prepared
unrestricted pipeline has a fresh game-only control per pair and matching
model-only control per cell, shared QPC windows, complete drain, PID/swap-chain
coverage and strict focus audits. Failed quality permits only explicitly labeled
diagnostic runs. A short integration pilot must pass before the full game matrix.

## 8. Work remaining, in dependency order

1. **Corrected game package and qualification: complete for v7.** Preserve the
   failed attempts and the successful fresh negative/positive/visual/load gates.
   All package files are bound in the new plans. Any later package change needs
   new same-package checks and fresh user foreground readiness.
2. **Run an elevated unrestricted capture pilot.** Freeze new plans against the
   corrected package and unchanged qualified model services. Collect game only,
   each model only and each model with the game at a fixed offered rate. Verify
   complete QPC/drain/frame/GPU/focus coverage and actual presentation stream.
   Repair capture defects in new directories before collecting the three-repeat
   demand matrix. Any resulting comparison remains a negative-quality diagnostic.
3. **Resolve response quality under a new prospective protocol.** Keep these
   held-out failures sealed as the current result. Diagnose precision/routing
   differences on separate numerical/calibration probes, and compare higher-
   precision controls where memory permits. Any model/prompt/budget/decoding
   change needs disjoint development data and a newly frozen blind test. Preserve
   efficient AR caching and use the same quality target/task for both. Do not
   lower the target, relabel completion as correctness, or repeatedly tune on the
   96 states now inspected. A different capable model may be necessary.
4. **Measure scheduling granularity and overhead.** Establish uninstrumented
   optimized, checkpointed-unrestricted and manually held references for each
   system, with identical model/precision/task settings. Measure synchronization,
   IPC, checkpoint and graph-replay costs separately. Whole diffusion-step pauses
   do not yet provide bounded compute compatible with a16.67ms frame budget.
5. **Implement and validate bounded chunks and renderer admission.** Use measured
   chunk costs to choose safe admission points. Connect actual game render/RHI/GPU
   state to worker admission with ownership/lifetime/drain safety; test pause,
   resume, cancellation, shutdown and output equivalence. Existing external HTTP
   controls are not this bridge. If disabling CUDA graphs is needed, charge that
   cost against a matching checkpointed-unrestricted reference.
6. **Collect the final paired tradeoff matrix.** Once quality and scheduling gates
   pass, freeze scene/settings/load/deadline and compare optimized unrestricted,
   checkpointed unrestricted, inter-frame and intra-frame policies for each
   model. Start with at least three counterbalanced120s repetitions, repeated
   render-only controls and sufficient tail samples. Report useful APM and
   all-offered success alongside FPS, p50/p95/p99 presentation intervals,
   long-frame fractions, latency, memory, power and overhead. Add trials if
   variation or rare events require them; do not average percentiles into a
   purported pooled tail.
7. **Constrain the paper's claim to the evidence.** These are two named systems,
   dense versus MoE, different trained capabilities and algorithmic work. Add
   models/workloads if making an architecture-wide claim. Real NPC/gameplay
   claims additionally require state extraction, validated action dispatch,
   stale-action handling and closed-loop task outcomes. Publish portable selected
   evidence, build/source/model hashes and all exclusions; keep licensed/private
   artifacts out of Git. Negative quality or scheduling results remain valid.

## Evidence locations and provenance

Raw directories are relative to the shared workspace's ignored
`runs/dllm-20261201/`: `controlled-three-shot-canvas-01`,
`controlled-ar-qualification-02`, `native-attention-calibration-02`,
`encoder-output-validation-04`, `controlled-native-qualification-02`,
`native-graph-profile-02`, `controlled-baseline-frozen-01`, `controlled-heldout-01`,
`controlled-baseline-frozen-03`, `controlled-heldout-02`,
`controlled-standalone-matrix-03`, `controlled-standalone-export-01`, and
`controlled-six-shot-context1024-calibration-01`.

Original pre-test freeze: source `1aedb5a60029f877d9a9fa6da1c2b8ce43888405`,
SHA256 `6beabfc65309871991048f10c3527fdf250d278af7f56e4a744f9addf4e4cebc`.
Completed corrected matrix: source `ac5e980535908f822c444f89e8a9043652cde665`,
continuation freeze SHA256
`9db1459b0da1bcbaea5fa0131cc3d4ecee1a54079881ebe3c49202c1906a9aa0`.
Model C++ adaptation source is `5d94c39`. The later game-control source
`f08fbb3` changes game qualification/control checks, not the measured model service.
New capture freezes must explicitly prove that continuation rather than amending
the measured configuration.

Game raw roots are under `runs/survival-20261202/`: `focus-positive-02`,
`scene-02`, `input-control-build-01/-02`, `navigation-cook-build-01`,
`navigation-inspection-01/-02/-03`, `navigation-client-repair-01/-02`,
`navigation-client-cook-build-01`, and `focus-v5-negative-01`,
`focus-v6-negative-01`, `focus-v7-negative-01`, `focus-positive-03`, and `scene-03`.
Build01 failed before compilation
because the sandbox account cannot load Unreal AutomationTool. Repair01 failed
before script execution because optional EditorScriptingUtilities was unbuilt;
the successful repair uses built-in UnrealEd saving instead. Inspection02 failed
on Python property naming; the explicit Unreal property-name probe succeeds.
All failures remain, and the ineffective editor preload is removed from source.
v7 built successfully with repaired assets and passed minimized-start rejection,
foreground success/injected loss, visual inspection and three render-scale gates.
New full/pilot plans02 bind frozen04/heldout03 and this package; the pilot is one
48APM pair selected before any new frame outputs. Its plan SHA256 is
`7947a62bae98e3dbe27fa94e0d62b858285c0167c78c5232f38d9f5bf30e2425`.
The full plan SHA256 is
`591b976c85e7f4ff2c155956cc37ed19f5c2305bfd1951d35c216b1f5d873b06`.
ETW frame capture has not yet run; Administrator/foreground readiness is pending.
