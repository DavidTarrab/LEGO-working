# Dream execution measurements for scheduler design

**3 December diagnostic correction:** the retained graphs-on, node-level Nsight
trace contains 1,858 severity-3 CUPTI original-graph/node-ID errors. Its output IDs
still match, but it must not be called an error-free validated GPU trace. Its
historical numerical fields are preserved below with this qualification. The
216 ordinary timings, correctness checks and pause tests did not use Nsight;
they are separate evidence. Graphs-off layer/node traces have no such errors.
Fresh graph-level replay traces and separate replay-disabled kernel traces are
reported in [the game-contention follow-up](GAME_CONTENTION_MEASUREMENTS_2026-12-03.md).

Measured on 2 December 2026. This study characterizes the qualified dense Dream
backend before choosing a new LEGO scheduling policy. The primary result is that
**whole denoising steps are too coarse for frame-scale cooperative admission, but
layer and smaller graph ranges are inexpensive enough to investigate**. Smaller
ranges still leave a roughly 5 ms output-projection unit and occasional longer
host/control delays. Those limits must remain visible in the scheduler design.

The [portable data](results/dream-execution-2026-12-02.json) contains individual
round means, distributions, step-index statistics, profiler activity aggregates,
boundary-index statistics, output-equivalence checks and provenance hashes.
Editable SVG and PNG figures are in
[the figure directory](results/dream-execution-2026-12-02/).
The [predeclared protocol](DREAM_MEASUREMENT_PROTOCOL.md) includes the later
transport follow-up and explains the distinction between these evidence stages.

## 1. What was measured and what passed

Dream-v0-Instruct-7B ran with the existing Q4_K_M weights, 64 output positions,
32 full-depth denoising forwards, masked host readback, eight CPU threads and
Flash Attention enabled. Context, batch and microbatch capacities were 512.
All 29/29 requested model layers were actually offloaded to CUDA in every
ordinary timing cell. There was one outstanding generation request.

The original worker was compared with a separate measurement executable linked
to **identical primary DLLs**. Its generated source adds timing annotations and
synchronized GGML range callbacks; it does not change the model graph, sampler,
prediction-row shift, transfer schedule or numerical settings. The five primary
native source files, primary binaries, model files and active manifest were
preserved. No game or new scheduler policy was run.

Completed evidence:

| Experiment | Coverage | Correctness outcome |
| --- | --- | --- |
| Configuration qualification | 6 configurations × all 18 calibration states | Every 64-position canvas matches the qualified original |
| Ordinary timing | 6 counterbalanced rounds × 6 configurations × 6 states = 216 requests / 6,912 steps | Every timed canvas matches |
| Warmup/preconditioning | 72 warmups and 172 preconditioning requests retained | Same reference checks applied |
| Range logging | 3 requests per configuration, separate from ordinary timing | All canvases match |
| Original HTTP pause tests | 30 trials × 4 configurations | 120/120 holds and resumed canvases pass |
| Control transport diagnosis | 4 counterbalanced rounds × 4 clients × 100 idle calls | 1,600 idle responses retained |
| Persistent-control pause tests | 30 trials × 3 configurations | 90/90 holds and resumed canvases pass |
| Input-length diagnostics | 4 lengths × 2 configurations × 3 repetitions | All 24 canvases match their original-worker references |
| Selected Nsight profiling batch | 4 configurations × 3 requests after one warmup | All 12 measured canvases match; graphs-on node trace has CUPTI errors (see correction) |

The finer-boundary qualification also passed mid-request pause/resume, stop while
paused with HTTP 409, and subsequent recovery with unchanged output IDs.
An independent retained-response audit checks 852 completed response records,
four initial shape references and 212 holds, including canvas/visible IDs,
contents, budgets, mask completion, timing/readback accounting and unchanged
current primary model/runtime hashes. These are execution checks, not extra
independent quality examples.

The timed states were the first two calibration cases for each action, selected
in workload order before these timings. They have 339–340 prompt tokens, hence
403–404 total sequence positions. Each configuration produced 36/36 complete,
policy-correct replies on these **six known states**, with mean visible length
21 tokens, range 17–23. These repeats are not 36 independent quality examples.
The broader migration calibration remains Dream 16/18 policy-correct; there is
still no fresh blind quality qualification. This is not an APM or equal-quality
AR-versus-Dream result.

## 2. Ordinary request and step timings

Each cell used a new owned worker, two retained warmups and at least ten seconds
of repeated preconditioning before its six timed requests. The six-row Williams
order balances condition position and directed adjacent pairs; case order is
seeded and shared across conditions within a round. Startup is excluded, while
normal execution costs from changing request shapes remain included. No build,
conversion, other model, game or profiler overlapped the ordinary batch.

Generation time is the worker's internal generation wall time. HTTP time also
includes request transport, tokenization and response handling. Forward time is
**host wall time**, including batch construction, submission, GPU work, copies
and synchronization; it is not pure GPU execution time.

| Configuration | Mean generation, ms | Request SD, ms | Mean HTTP, ms | Step p95, ms | Observed step max, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, graphs on | 2,412.66 | 55.00 | 2,425.00 | 81.60 | 132.34 |
| Original, graphs off | 2,480.62 | 55.93 | 2,489.85 | 83.72 | 90.12 |
| Measurement worker, observer off, graphs on | 2,400.85 | 39.54 | 2,411.89 | 80.48 | 128.44 |
| Measurement worker, observer off, graphs off | 2,447.14 | 14.88 | 2,456.26 | 80.88 | 129.66 |
| Layer checkpoints, graphs off | 2,475.25 | 30.73 | 2,486.62 | 81.88 | 92.76 |
| Eight-node checkpoints, graphs off | 2,504.97 | 31.49 | 2,514.64 | 82.72 | 117.82 |

There are 36 requests and 1,152 nested steps per row. Step percentiles do not
constitute 1,152 independent request observations. The observed maxima are
retained, including the large host-time outliers. They are not hard bounds.

![Ordinary generation time and individual round means](results/dream-execution-2026-12-02/dream-execution-overview.svg)

## 3. Cost of graphs, instrumentation and checkpoints

The following changes use paired round means and 10,000 bootstrap resamples of
the six **rounds**, rather than resampling correlated steps. Intervals are
exploratory percentile intervals conditional on this machine and study.

| Comparison | Generation-time change | Exploratory 95% interval |
| --- | ---: | ---: |
| Disable graphs in original worker | +2.82% | +2.69% to +2.93% |
| Observer-off measurement wrapper vs original, graphs on | −0.49% | −2.91% to +1.47% |
| Observer-off measurement wrapper vs original, graphs off | −1.35% | −3.26% to +0.04% |
| Layer checkpoints vs observer off, both graphs off | +1.15% | +0.36% to +2.10% |
| Eight-node checkpoints vs observer off, both graphs off | +2.36% | +1.73% to +3.08% |
| Layer checkpoints vs original primary configuration | +2.59% | +0.38% to +4.42% |
| Eight-node checkpoints vs original primary configuration | +3.83% | +1.62% to +5.23% |

The wrapper controls do not demonstrate a wrapper speedup; their intervals
include zero. The checkpoint comparisons include graph fragmentation,
synchronization, callback accounting and related execution changes, not merely
the cost of calling a function. The final two rows are the observed complete
tradeoff relative to today's primary worker.

Graphs were deliberately disabled in the observer conditions. This study does
not establish that graphs and callbacks are inherently incompatible. Bounded
graph replay is an appropriate later ablation if it preserves callback execution
and output equivalence. It has not been measured here.

The callbacks implement the same class of GGML range synchronization used by
LEGO. They are not the full existing C ABI, event logging, renderer lock or IPC
path. In particular, the existing native observer also checks admission while
upstream scans nodes; this diagnostic pauses after synchronized completion.
Do not insert these percentages directly into a production scheduler cost model
without measuring its actual integration.

## 4. GPU granularity: the main scheduling result

The historical Nsight batch traced CUDA and NVTX with node-level CUDA graph activity and CPU
sampling disabled. The measurement worker marks requests, steps, forwards,
sampling and graph ranges. Activity is assigned by target PID and timestamp
containment within synchronized forwards. Overlapping activity intervals are
unioned; the enclosing span is reported separately. An activity interval includes
stalls and is not a measurement of SM occupancy or active cycles.

The selected profiler batch has 96 measured forwards per configuration, after
one warmup request. **Profiler timings are perturbed diagnostics, not ordinary
benchmark timings.** NVIDIA documents the extra overhead of node-level graph
tracing in the [Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/).

The graphs-on row below is retained historical output from the errored node
trace, not the preferred clean timing evidence. The follow-up's two graph-level
replay traces instead observe mean forward envelopes of 67.912/67.929 ms and
maxima of 72.761/72.749 ms. Different instrumentation prevents interpreting
these differences as a runtime improvement. Graphs-off range measurements below
remain separate diagnostic evidence; none is a certified execution bound.

| Application-controlled GPU unit | Nested observations | p50, ms | p95, ms | p99, descriptive ms | Observed max, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole forward, graphs on, enclosing GPU activity span | 96 | 68.118 | 68.933 | 81.213 | 81.213 |
| Layer range containing compute, graphs off | 2,784 | 2.300 | 2.896 | 4.854 | 5.109 |
| Eight-node range containing compute, graphs off | 10,944 | 0.500 | 1.440 | 1.861 | 5.336 |

There are 29 observed boundaries per step for layer mode: 28 layer outputs and
the final projection. Eight-node mode observes 114 boundaries per step, scanning
905 GGML nodes. **GGML nodes are not CUDA kernels**: the ordinary-graph trace has
985 kernel activities per measured forward. Eight-node fragmentation adds one
kernel per forward in these traces.

The status API's `completed_chunks` counter retains its original meaning of
completed outer denoising steps. Inner range counts come from the diagnostic
measurement fields; a renderer adapter still needs an explicit boundary/phase
contract rather than interpreting that status counter as layer progress.

The large remaining range is the final `result_output` / `MUL_MAT` projection,
matched by graph order to the retained boundary names. In layer mode its GPU
span averages 4.896 ms and reaches 5.109 ms. In eight-node mode the corresponding
range averages 4.871 ms and reaches 5.336 ms. Cutting the graph every eight nodes
does not divide that operation into smaller kernels. The longest kernel family
is `mul_mat_q`; the largest individual kernel across the selected four traces is
5.566 ms. Merely choosing an even smaller node count cannot eliminate a large
single-operation kernel.

The copy-only tail after the final projection is separate: mean about 0.385 ms,
maximum 0.714 ms in layer mode. Retained callback range logs end at the observed
graph boundary and omit this final readback tail; the NVTX forward/chunk trace
captures it. Adding callback durations alone would therefore miss work.

At 60 FPS a complete frame interval is 16.67 ms; at 120 FPS it is 8.33 ms.
An available inference gap is only part of that interval, after rendering and
other work. A roughly 68 ms forward is much too coarse for cooperative admission
within such a gap. Layer and smaller ranges are plausible units to evaluate,
but **a 5 ms observed maximum does not prove a 5 ms bound under game contention**.
These callbacks do not preempt an already running kernel or CUDA graph.

## 5. CPU work, copies and the output projection

In the unchanged worker, mean generation time decomposes into 2,244.40 ms of
forward host wall time, 167.95 ms of CPU-side sampling wall time, and about
0.30 ms of remaining generation work. The sampler is about 6.96% of generation
wall time. It runs after synchronization, so its wall-time interval offers an
opportunity to overlap rendering with CPU work; it also competes for CPU cores.
It is not a guaranteed idle interval for the entire GPU or system.

CPU sampler means fall from 9.260 ms at the first step to 1.103 ms at the last.
The requested host-logit rows fall from 64 to 3. Forward host medians stay around
70 ms. Mask count is therefore a poor proxy for the dominant GPU compute cost
in this implementation.

![Step-dependent host forward and CPU sampling times](results/dream-execution-2026-12-02/dream-execution-steps.svg)

The selected graphs-on trace has mean GPU activity-union duration 67.201 ms per
forward, versus mean forward host duration 71.035 ms. Its longest host forward
is 107.155 ms, while that same forward has a 69.473 ms GPU envelope and 66.806 ms
activity union. The difference includes host submission, synchronization,
initialization and scheduling effects; it is not all CPU execution, nor all
uninterrupted GPU occupation. Host-only chunk logging similarly records maxima
of 40.729 ms for layer ranges and 33.876 ms for eight-node ranges. These outliers
must not be silently replaced by the smaller GPU spans.

Actual measured device-to-host traffic is **661,174,272 bytes per request**,
exactly matching the worker's logical selected-logit accounting: 1,087 rows
across 32 steps × 152,064 vocabulary entries × four bytes. The three measured
requests also have about 0.569 GB of host-to-device traffic per request.
The graphs-on trace sums to about 12.25 ms of device-to-host copy activities and
13.19 ms of host-to-device copy activities per request. Those sums can overlap
other activity and must not simply be added to critical-path time.

Two implementation issues deserve attention before making broad efficiency
claims:

1. **Masked readback saves host transfers only.** The current encoder patch
   deliberately preserves the full-sequence GPU graph and logits projection.
   Prompt-position logits are computed even though generation only consumes
   canvas-position logits. Selecting GPU output rows, or dividing projection
   work into resumable units, could reduce the largest admission unit. Neither
   optimization has been implemented or validated here. It requires fresh
   numerical/output checks and a separate runtime ablation.
2. **Full layer offload does not imply zero host traffic.** The remaining
   host-to-device copies should be mapped to input/activation tensors before
   deciding which transfers can be removed. Their volume is observable, but
   this study does not identify every source tensor or establish PCIe as the
   dominant standalone bottleneck.

## 6. Pause responsiveness and the HTTP measurement issue

The original client opens fresh connections for controls. Across four balanced
transport rounds, 400 idle calls per client gave:

| Control client | Median RTT, ms | p95, ms | Observed max, ms |
| --- | ---: | ---: | ---: |
| Default urllib | 15.002 | 16.072 | 16.749 |
| Explicit no-proxy urllib | 14.980 | 16.074 | 25.322 |
| Fresh direct HTTPConnection | 15.174 | 16.102 | 18.584 |
| Persistent direct HTTPConnection | 0.096 | 0.161 | 13.313 |

Explicitly bypassing proxies does not remove the delay; reusing a connection
does. This isolates a connection-lifecycle cost in the measured path. It does
not identify the precise Windows networking mechanism. Connection establishment
and rare OS/transport delays still appear in the persistent client's maximum.

The original 120 trials are retained. Whole-step/graphs-on acknowledgement p95
is 90.297 ms, layer p95 is 26.861 ms, and eight-node p95 is 24.868 ms. Those are
valid measurements of that control path, but confounded estimates of intrinsic
backend responsiveness. Subtracting a median idle RTT would not fix individual
samples.

A fresh repeat used persistent direct connections for control/status only;
generation requests, native binaries and model settings stayed the same:

| Boundary configuration | Trials passed | Ack median, ms | Ack p95, ms | Observed ack max, ms |
| --- | ---: | ---: | ---: | ---: |
| Whole step, graphs on | 30/30 | 32.191 | 65.760 | 75.811 |
| Layer, graphs off | 30/30 | 1.402 | 13.661 | 17.882 |
| Eight nodes, graphs off | 30/30 | 1.080 | 4.755 | 15.325 |

All resumed canvases match their references. Layer mode holds at inner boundaries
in all 30 trials; eight-node mode does so in 29, with one outer-step hold.
Persistent idle RTT medians during these blocks are about 0.10–0.15 ms, while
isolated idle maxima still reach 19.57–22.41 ms. A whole-step resume call also
has a 23.60 ms outlier. The roughly 5 ms compute range cannot explain every
observed control tail. Reconnection, CPU scheduling and transport effects need
further isolation; a per-frame controller should use the actual native/event
path and measure its tails.

The nominal hold is 100 ms, but the report preserves actual durations. The
verification status request occurs during the hold, so the original slow path
extends holds to roughly 115–118 ms on average; the persistent blocks average
about 100.6–101.1 ms. HTTP acknowledgement and resume RTT are not direct GPU-idle
or first-resumed-kernel timestamps. No inference follows that every game frame
would meet its deadline.

![Profiled GPU granularity and separate persistent-control pause measurements](results/dream-execution-2026-12-02/dream-execution-granularity.svg)

## 7. Dependence on input length

Synthetic raw prompts have exact HF-verified lengths, also checked against the
server's reported prompt count. They are repeated `x` tokens rather than the
fighter task; output quality and achieved APM are not evaluated. Original-worker
references are established and retained before comparing repeated/finer results.

| Input positions | Total including 64-position canvas | Original graphs-on mean generation, ms | Layer graphs-off mean, ms |
| --- | ---: | ---: | ---: |
| 64 | 128 | 895.66 | 984.57 |
| 128 | 192 | 1,203.21 | 1,287.49 |
| 256 | 320 | 1,873.98 | 1,941.48 |
| 448 | 512 | 2,652.38 | 2,734.56 |

There are only three requests per cell. These are scaling diagnostics, not tail
estimates. The core kernel/chunk profiles cover 403–404 total positions; they do
not establish maximum chunk durations at 512 or for arbitrary future prompts.
An admission cost model must condition on total sequence length and boundary
type, rather than assigning one constant cost to every denoising step or layer.

## 8. Current limits and issues to resolve

* **Renderer admission remains unimplemented for Dream.** This is standalone
  execution characterization plus manual controls, not successful game-controlled
  scheduling, frame improvement or unrestricted contention data.
* **Whole steps are unsuitable as the only cooperative unit.** The roughly
  68 ms GPU span needs subdivision for frame-scale admission.
* **The output projection remains a long unit.** Uniformly shrinking the node
  count leaves its approximately 5 ms kernel/range intact. Admission must allow
  for it, or a separately validated runtime change must subdivide/reduce it.
* **Control tails remain material.** Persistent HTTP improves the typical path,
  but layer acknowledgement exceeds 16.67 ms in one observed trial and even
  idle controls have long outliers. Native control-path and wakeup measurements
  are needed before setting frame-level guarantees.
* **Game slack and contention inflation are unknown.** A complete frame interval
  is not all available for inference. Standalone kernel maxima cannot bound
  execution while rendering shares compute, memory and scheduling resources.
* **Clock/background conditions are not locked.** The Windows desktop uses
  dynamic clocks; telemetry includes SM clocks up to 2,857 MHz and memory clocks
  at both 13,801 and 14,001 MHz, plus idle states. Original-worker round means
  range from 2,373.46 to 2,515.93 ms. Counterbalancing and paired rounds help,
  but percent-level cost estimates remain conditional, exploratory results.
  CPU affinity and unrelated OS activity were not isolated.
* **Memory fit with the game is not demonstrated.** There are 6,524 whole-device
  NVML samples in the ordinary batch. The largest sampled allocation is
  6,089.68 MiB; temperature reaches 78 C and sampled power 295.63 W. These include
  startup, background display work and idle gaps. They are neither exact model
  peaks nor proof of simultaneous game/model residency without paging.
* **Paper quality and throughput remain separate.** The 64/32 Dream budget is a
  migration starting point, not a newly tuned optimum. Fresh blind quality,
  achieved useful on-time APM, and matched Qwen game experiments are outstanding.
  No AR performance conclusion follows from this Dream-only study.

The small request/run counts do not support a reliable request p99, a certified
worst-case execution time or extrapolation to other GPUs. Repeated deterministic
states do not enlarge the independent quality sample. Numerical equivalence is
the observed output-ID agreement at the tested inputs/settings, not a general
proof of probability equivalence across all possible graphs and inputs.

## 9. What these results suggest for the design discussion

1. **Start with measured boundaries and a low-overhead control contract.** Layer
   boundaries already give about 2.3 ms typical compute spans for modest observed
   generation overhead. Eight-node cuts reduce most spans further, but pay more
   overhead and retain the same projection limit. The evidence supports comparing
   both; it does not yet select a universally best quantum.
2. **Measure actual game GPU windows before choosing an admission rule.** Collect
   game-only and unrestricted-contention traces using the current qualified game
   and dense pair. Align game queue/fence timing, inference submissions, activity
   completion and frame intervals. Measure native/event control latency and CPU
   wakeup tails. Establish the game's residual budget and interference inflation.
3. **Predict cost by sequence length and operation/range type.** Keep a distinct
   estimate for the first range, ordinary layers, projection and readback tail.
   Later denoising masks reduce sampler/copy work, not most GPU computation in
   this runtime. Add explicit uncertainty/reserve rather than admitting by mean
   duration alone.
4. **Release GPU admission during CPU-only phases.** Avoid holding the game's
   admission resource through CPU sampling, graph preparation or an HTTP round
   trip. Verify completion before signalling release; returning false from a
   GGML evaluation callback cancels evaluation and is not a resumable yield.
5. **Treat projection changes and bounded graph replay as separate ablations.**
   If a 5 ms projection will not fit the measured gaps, investigate GPU row
   selection or tiling. Requalify IDs, cancellation/recovery and logits/sampling
   behavior before collecting new timing results. Preserve a runtime-identical
   unrestricted control for every scheduler comparison.
6. **Evaluate the joint tradeoff with matched controls.** Compare game-only,
   model-only, unrestricted co-location and each admission policy, followed by a
   repeated demand sweep with fixed deadlines and quality criteria. Report frame
   tails, useful on-time completions, skipped offers and CPU/VRAM behavior. Do
   not turn reciprocal standalone latency into achieved APM or claim diffusion
   wins merely because it is interruptible.

No scheduling algorithm was implemented as part of this measurement task. These
are constraints and proposed experiments for the next design discussion.

## 10. Provenance, failures and reproduction

Model: Dream-org/Dream-v0-Instruct-7B,
revision `05334cb9faaf763692dcf9d8737c642be2b2a6ae`, 7,615,616,512 parameters.
Q4 SHA256 `d11c987286501fe8eb302440d532aa97ecb14f9c6dee2727f480127c78e70871`.
Upstream pin `0a1ef309cdbb9f2024f58a38fb4c42352c5db569`, compiled CUDA SM120.
Hardware: RTX 5070 Ti, 16,303 MiB reported memory, driver 610.88; Ryzen 7 7700X
host. Windows reports build 26300. Nsight Systems
`2026.5.1.161-265138896106v0`. Primary runtime build remains the qualified
CUDA 12.8 / MSVC 19.29 build.

Shared-workspace raw root: `runs/dream-execution-20261202/`. Selected phases:
`qualification-01`, `timing-01`, `ranges-01`, `pause-01`, `shape-01`,
`profile-02`, `transport-01`, `pause-direct-01`. Per-phase configs retain clean
Git revisions, source hashes, commands, model/runtime identities and settings.
The portable export includes these phase revisions and raw JSON/SQLite hashes.
Native diagnostic sources/binaries remained unchanged throughout the study.

Failed build attempts 01–04 are preserved separately: Windows command quoting
failed before configuration, then CMake rejected backslash escapes. Build05 fixed
the launcher and path normalization and produced the diagnostic executable.
No GPU timing result comes from the failed builds.

`profile-01` is also preserved and excluded from the selected profiler aggregate.
Its first trace and four matching responses completed, but PowerShell converted
the profiler/export's stderr progress into a terminating `NativeCommandError`.
The original orchestration status was left unfinished. An explicit interruption
record preserves it; an owned orphan NVML sampler was identified and terminated.
`profile-02` repeats all four conditions using OS-level file redirection and
completed successfully. Ordinary timing, range, pause and shape data were not
rerun or overwritten. The old chain status is superseded by `study-status.json`.

To reproduce, use fresh output/build directories and the active qualified dense
manifest. Set `LEGO_STORAGE_ROOT` before dot-sourcing the environment helpers.
Build the separate executable with
[Build-DreamMeasurements.ps1](../tools/Build-DreamMeasurements.ps1), supplying
the pinned primary compilation cache/bin directories and NVTX include path.
It generates source under the new build directory and copies the exact primary
DLLs without rebuilding or modifying them.

Run [measure_dream_execution.py](../dllm/measure_dream_execution.py) with the
manifest, migration qualification, diagnostic-bin, GPU sampler and fresh output
directory. Run `--phase qualify` first. Subsequent phases require `--gate` pointing
to that successful qualification. Use `timing`, `ranges`, `pause`, `shape`, then
`profile` with `--nsys`; the control follow-ups are `transport` and `pause-direct`.
Run one GPU phase at a time. Launch long Windows jobs with `Start-Process`,
`-WindowStyle Hidden`, direct stdout/stderr files, retained `.Handle`,
`WaitForExit()` and refreshed exit status; do not let stderr progress terminate
the supervising PowerShell pipeline.

Aggregate with [summarize_dream_execution.py](../dllm/summarize_dream_execution.py),
passing the selected profiler directory explicitly with `--profile-dir` when
retries exist. Generate the figures with
[plot_dream_execution.py](../dllm/plot_dream_execution.py). Raw traces, weights,
personal paths and licensed game assets remain outside published Git.
The separate [retained-response auditor](../dllm/audit_dream_execution.py) takes
the raw root, migration qualification, active manifest and a fresh output path;
its selected audit record is included in the portable export.

Verification: 58 Python tests, 25 JavaScript tests, two GPU-trace portable tests,
PowerShell parsing, publication and whitespace checks pass. GPU evidence above
is from the actual model runs; portable tests alone do not establish it.
