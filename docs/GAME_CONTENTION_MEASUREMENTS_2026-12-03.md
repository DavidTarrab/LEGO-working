# Game contention measurements: Dream and Qwen

**4 December update:** these measurements retain the historical Dream 64/32
CPU sampler and original client. The active service now uses a static 32-position
canvas, compact GPU predictions and corrected client setup timing; see
[the new standalone study](DREAM_STATIC_CANVAS_RESULTS_2026-12-04.md).
Do not apply the new manifest to this pending continuation. Fresh game controls
are required before claiming a game improvement for the updated service.

Measured 2–3 December 2026. **Two complete matched rounds show that the game
roughly doubles each model's response time, while Dream produces substantially
worse frame-time tails at the tested demand.** Dream's full denoising forward is
also much longer than the observed gaps between game GPU work. These are useful
inputs for designing a scheduler, but they are an interim unrestricted-contention
result, not a test of a new scheduler or an equal-quality paper comparison.

The third round stopped after an actual foreground loss. Its incomplete cells
are excluded from the primary comparison; the original failed batch remains
failed. A full replacement third round and combined model/graphics GPU traces
are prepared for a later Administrator capture session. Those measurements are
not included here.

The [portable evidence](results/dense-game-measurements-2026-12-03.json) contains
individual runs, pooled observations, hashes, telemetry and explicit limits.
The [protocol](GAME_USAGE_MEASUREMENT_PROTOCOL.md) describes capture eligibility
and the [previous Dream study](DREAM_EXECUTION_MEASUREMENTS_2026-12-02.md) supplies
separate checkpoint and pause measurements.

## 1. What one action means

One action is one complete model response to a supplied combat-state prompt. It
must finish with EOS and satisfy the two-line `ACTION` / `REASON` contract. The
evaluator checks the chosen action and the controlled-language explanation
against that state. It is not a fixed number of generated words, a game input,
or an actual NPC control loop. The game and model share the GPU, but the model's
decisions do not control this captured game.

Each model receives the same seeded sequence of 96 offered prompts over 120
seconds: 48 offered actions per minute. There is one outstanding request and no
queue. If the model is still busy at an arrival, that arrival is recorded as
skipped. Each arrival has a five-second deadline measured from its scheduled
arrival time. An in-flight response is allowed to finish after the arrival
window; that drain is included in the throughput denominator and the matching
game-frame window.

Three different quantities must remain separate:

- **Completed APM:** complete responses per elapsed minute, including drain.
- **Useful on-time APM:** policy-correct, complete responses delivered by their
  deadline per elapsed minute. Wrong answers, late answers and skipped arrivals
  do not contribute.
- **Service time:** time from starting the HTTP request until its response
  finishes. End-to-end latency additionally includes lateness relative to the
  scheduled arrival. Neither is GPU execution time alone.

The 18 states were inspected during migration. Qwen is correct on 15/18 and
Dream on 16/18 in that calibration. Repeated occurrences of those states are
not new independent quality examples. The current comparison does not establish
a common blind quality target. The fixed five-second deadline is an application
test condition, not a claim about acceptable real-time NPC latency.

## 2. What was held fixed

Both models are dense, with **7,615,616,512 learned parameters each**. Both use
stock Q4_K_M quantization without an importance matrix, eight CPU threads,
512-token context/batch/microbatch capacities, full 29/29 CUDA offload, Flash
Attention enabled and CUDA graph replay enabled in ordinary measurements.
Weights, binaries, DLLs and settings are hash-bound to the qualified dense pair.
This study does not change their numerical implementation.

| Setting | Qwen AR | Dream diffusion |
| --- | --- | --- |
| Model | Qwen2.5-7B-Instruct | Dream-v0-Instruct-7B |
| Revision | `a09a35458c702b33eeacc393d103063234e8bc28` | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` |
| Output budget | Up to 64 tokens, stops at EOS | 64-position canvas, 32 denoising forwards |
| Reuse inside an action | KV cache for autoregressive decoding | Full bidirectional forwards over the sequence |
| Reuse between actions | Disabled; every saved response has `cache_n=0` | No cross-request cache |
| Diffusion details | — | Masked logit readback; publisher float32 transfer schedule, CPU float64 confidence; preceding-row prediction shift |

A 64-position canvas is not 64 visible output tokens. EOS can shorten Dream's
rendered reply. Raw server token counters also differ: Qwen's saved predicted
count includes final EOS, while Dream's visible output-ID count excludes it.
The raw output-count fields in the evidence preserve these server semantics;
they must not be treated as normalized visible lengths or used for an unqualified
tokens-per-second comparison. APM counts responses and is unaffected by this
accounting distinction.

The game is the qualified v7 survival package: `Landscape_Map`, original
GameMode, 219 actors and seven pawns observed, 1920×1080, 200% screen percentage,
60 FPS cap, 20 seconds of scene warmup and a three-degrees-per-second camera
rotation. The clock is held at 16:00, player health at 100 with invulnerability,
input processing disabled, and seed 1. Native measurement begins only after two
continuous seconds of genuine foreground visibility. Independent approximately
2 Hz focus/minimization samples provide a second gate.

Camera phase, clock and player state are controlled; **AI simulation is not
frozen**. Some early model windows waited longer for focus, allowing more AI
simulation before the measurement origin. Identical actor counts do not prove
identical actor positions. This is a residual scene-state confound.

Hardware was one RTX 5070 Ti, 16,303 MiB reported by NVML, driver 610.88, and a
Ryzen 7 7700X. The game used the NVIDIA adapter. Models ran sequentially, each
sharing that GPU with the game; they were not resident together.

## 3. Ordinary contention results

The primary comparison contains round 1 in render/Qwen/Dream order and round 2
in Qwen/Dream/render order. Each model cell has its own matching 120-second
model-only control, same arrivals and one retained warmup, before the game run.
The same server is then reused for contention. No profiler, build, conversion,
or second model overlaps these ordinary measurements.

Every game run has a genuine 180-second native window. Model arrivals start 15
seconds after its origin. Frames during arrivals and final drain are compared
with the same camera-phase slice of that round's game-only control. The first
15 seconds provide a model-resident, idle comparison. Comparing a full
180-second render control with only the active 120 seconds would mix phases;
that is not how the numbers below were produced.

| Pooled across two rounds | Qwen AR | Dream |
| --- | ---: | ---: |
| Offered arrivals | 192 | 192 |
| Completed responses | 192 | 41 |
| Skipped while busy | 0 | 151 |
| Completed responses missing deadline | 0 | 27 |
| Correct and on-time responses | 161 | 11 |
| Completed APM | 48.00 | 10.02 |
| Useful on-time APM | 40.25 | 2.69 |
| Correct/on-time fraction of all offered arrivals | 83.85% | 5.73% |
| Mean model-only service time, ms | 213.78 | 2,386.32 |
| Mean service time with game, ms | 479.56 | 5,426.77 |
| Mean matched-case slowdown across rounds | 2.243× | 2.271× |
| Mean end-to-end latency with game, ms | 479.88 | 5,427.05 |
| Active frame intervals | 14,398 | 14,724 |
| Pooled active frame p99, ms | 17.574 | 28.695 |
| Matching game-only frame p99, ms | 17.523 | 17.512 |
| Longest active interval, ms | 50.939 | 67.104 |
| Active intervals above 25 ms | 20 | 251 |
| Active intervals above 33.333 ms | 6 | 119 |

All 233 completed co-run responses are complete and EOS-terminated. Dream has
33 policy-correct completed responses, of which only 11 are also on time.
Exact saved output IDs match their standalone qualification references under
contention. Wrong known decisions remain wrong; there is no evidence here of
new numerical corruption caused by sharing the GPU.

Dream's skipped arrivals change which states it actually serves. Therefore the
slowdown calculation reweights each cell's own model-only case means to that
cell's completed case mix before taking the ratio. The table's 2.243×/2.271×
values are means of the two round-specific ratios, not a ratio of unrelated
pooled means. Useful APM still counts every offered arrival in the ledger;
case adjustment does not erase missed work.

![Ordinary contention, two complete rounds](results/dense-game-measurements-2026-12-03/dense-game-ordinary-interim.svg)

Round variation remains visible:

| Measurement | Round 1 | Round 2 |
| --- | ---: | ---: |
| Qwen mean co-run service, ms | 482.226 | 476.887 |
| Qwen case-adjusted slowdown | 2.247× | 2.239× |
| Qwen active frame p99, ms | 17.563 | 17.594 |
| Dream completed responses | 20 | 21 |
| Dream completed deadline misses | 14 | 13 |
| Dream mean co-run service, ms | 5,444.296 | 5,410.077 |
| Dream case-adjusted slowdown | 2.280× | 2.261× |
| Dream useful on-time APM | 1.984 | 3.373 |
| Dream active frame p99, ms | 34.348 | 26.862 |

The pooled Dream p99 is 28.695 ms; averaging 34.348 and 26.862 would answer a
different question. These are two repetitions, not a well-estimated tail bound.
Average FPS remains approximately 60 in both conditions because of the cap;
that average conceals the long intervals.

The resident-idle frame p99 values stay around 17.4–17.8 ms, similar to controls.
Active sampled GPU utilization is 68.6%/73.1% for Qwen and 93.8%/94.4% for Dream.
**Equal offered APM is not equal GPU pressure.** Dream performs more work per
action and stays busy far more often. Its worse frame tails cannot be assigned
solely to larger individual kernels from these measurements.

Maximum sampled total device memory use is approximately 7,394 MiB with Qwen
and 7,557 MiB with Dream, against 16,303 MiB total. These samples do not measure
instantaneous allocation peaks or rule out residency/paging effects. Mean sampled
SM clocks are about 2,792 MHz for Qwen and 2,767 MHz for Dream; maximum GPU
temperatures are 70/71°C in the Qwen cells and 76°C in the Dream cells.

## 4. What gaps the game leaves

Separate profiled game-only probes compare 100% and 200% screen percentage.
The GPU timeline is filtered to the actual game PID and aligned using the
recorded QPC origin. Overlapping recorded workload intervals are unioned rather
than added. These profiled probes are not ordinary FPS benchmarks.

| Profiled game-only quantity, about 30 seconds each | 100% | 200% |
| --- | ---: | ---: |
| Fraction covered by recorded game GPU workload union | 33.43% | 56.30% |
| Gaps at least 5 ms with no recorded game GPU work | 1,796 | 1,799 |
| Mean length conditional on such a gap, ms | 10.665 | 6.835 |

Only ten gaps in the 200% probe reach 8.33 ms. Thus the heavier scene regularly
leaves candidate gaps of several milliseconds, much shorter than an entire
Dream forward. These are absences of **recorded game work**, not proof that all
GPU engines or other processes are idle. Workload spans can include waits and
stalls; their union is not SM occupancy. Nor are these observations a safe future
admission budget. The 100% probe's roughly 79 ms long presentation interval is
retained, rather than removed to improve its tail.

Nsight reports missing MMAP symbols, unused helper profiling domains and an
unavailable merged ETL without Windows Performance Toolkit. Actual-PID DX12
workloads and QPC alignment are present; presentation timing also has a separate
DXGI capture. No claim of certified complete engine/event coverage follows.

## 5. Dream's GPU units and traffic

The profiling follow-up uncovered an important measurement problem. Tracing
individual nodes of replayed Dream CUDA graphs produces CUPTI original-graph/
node-ID errors: 18,580 severity-3 diagnostics per initial follow-up trace. The
older Dream execution study's graphs-on trace also contains 1,858 such errors.
Changing host-only/software tracing or testing a verified workspace-only older
Nsight version did not remove them. Those attempts remain preserved and are
not selected as clean GPU timing evidence.

The accepted method separates two conditions for **both** models:

1. Normal graph replay with graph-level tracing measures optimized execution
   envelopes.
2. Replay disabled with node-level tracing measures individual-kernel
   granularity as a diagnostic ablation.

NVIDIA documents the graph/node tracing distinction and additional tracing
overhead in the [Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/).
These conditions change both replay and tracing granularity. Their timings must
not be used to calculate a replay speedup.

Eight fresh sessions use symmetric condition order, two per model/condition,
three warmed cases, and 30 seconds of back-to-back persistent-HTTP requests plus
drain. Every selected trace passes actual-PID activity, exact IDs, full CUDA
offload/attention, repeated per-case counts and unexpected-error checks. Dream
has 13 requests and 416 nested forwards per trace. Generic CUDA/NVTX partial-event
warnings at stop remain disclosed. Complete measured work accounting and at
least two seconds of idle collection tail support these scopes; they do not
certify zero event loss.

| Diagnostic measurement | Session 1 | Session 2 |
| --- | ---: | ---: |
| Dream optimized whole-forward GPU envelope mean, ms | 67.912 | 67.929 |
| Dream optimized whole-forward GPU envelope p95, ms | 69.082 | 69.036 |
| Dream optimized whole-forward GPU envelope maximum, ms | 72.761 | 72.749 |
| Dream largest individual kernel, replay-disabled diagnostic, ms | 5.335 | 5.741 |
| Qwen largest individual kernel, replay-disabled diagnostic, ms | 1.093 | 1.127 |

A shape transition can execute one Dream forward directly as 985 kernels and
then replay 31 graphs; another case replays all 32. The audit counts
`replayed graphs + direct kernels / 985 = 32` per response, and checks the 32
synchronized forward annotations. Requiring exactly 32 replay graphs in every
case would incorrectly reject complete work.

Kernel percentiles alone hide a significant feature: each replay-disabled
Dream trace has **exactly one kernel longer than 4 ms in each of its 416
forwards**. Qwen has no kernel longer than 2 ms in either corresponding trace.
The prior range-annotated study locates the large Dream operation at the output
projection; the new kernel name alone does not independently label its tensor.
This recurring large operation matters even though it is a small fraction of
the thousands of kernels in each forward. Further reducing a checkpoint's node
count will not split an already-running kernel.

The replay-disabled traces record approximately 568.9 MB host-to-device and
661.2 MB device-to-host per Dream action, versus 15.9 MB and 13.4 MB per Qwen
action for these cases. These are traced copy bytes in a diagnostic condition,
not ordinary effective bus bandwidth. Internal copies inside replayed graph
events are opaque at graph granularity; their absence as individual rows is
not evidence that copying disappeared. Host sampling, synchronization and
readback also make the complete Dream request slower than just the sum of
GPU compute units.

The old Dream report is explicitly amended to mark its graphs-on node trace
as errored. Its 216 ordinary timings and pause/correctness measurements did not
use Nsight and remain separate valid evidence. Historical numerical records are
preserved instead of silently replaced.

## 6. CPU notification is a separate bottleneck

An isolated benchmark uses the actual `FLegoStateSignal` header employed by the
existing AR scheduler. Four balanced rounds provide 1,000 observations per
condition. A producer uses an independent high-resolution waitable timer; actual
producer delays are recorded. The requested timer period is restored after each
block.

| Isolated state-observation path | Median delay, ms | p99, ms | Maximum, ms |
| --- | ---: | ---: | ---: |
| Event notification, default timer period | 0.0047 | 0.0156 | 0.1332 |
| Event notification, requested 1 ms period | 0.0044 | 0.0159 | 0.0892 |
| Requested 200 µs polling timeout, default period | 14.7096 | 15.5420 | 16.1519 |
| Requested 200 µs polling timeout, requested 1 ms period | 1.0045 | 1.5051 | 1.8995 |

Requesting a 200 µs sleep does not ensure a 200 µs wakeup on this Windows setup.
Notification avoids most of this isolated delay. However, this measures CPU
state observation only: it does not include IPC, GPU completion, renderer
admission, model pause, or contention inside Unreal. Foreground Unreal timer
behavior can differ. These values must not be described as achieved GPU handoff
times. The original benchmark configuration's source placeholder is retained
with a separate provenance amendment binding the actual unchanged source,
header and executable; no timing samples were altered.

![Profiled game openings and isolated state notification](results/dense-game-measurements-2026-12-03/dense-game-control-measurements.svg)

## 7. How this relates to existing LEGO

Source inspection supplies context, not a new scheduled-AR benchmark. The
current native C ABI uses four CPU threads, automatic Flash Attention selection
and graphs compiled off, whereas the primary Qwen server uses eight threads,
Flash Attention on and graphs on. Moving the measured pair into that path
without matched controls would confound scheduler cost with backend changes.

The existing outside-frame admission branch compares remaining time with a
host high-water cost estimate plus 0.05 ms and requires GPU/RHI clearance. The
inside-frame branch checks GPU/RHI clearance without the same remaining-budget
fit check. Those estimates are not fresh measured GPU execution bounds. The
default waiting path requests a 200 µs poll; an event-notification option exists.
AR uses prefill followed by KV-cached token steps. Dream repeatedly revisits the
whole bidirectional sequence, with different phases and copy/control costs.

Existing admission callbacks can be asked after input copies have already been
queued. A future bridge must establish exactly what has completed at a release
boundary, not just whether a CPU flag says paused. The v7 external-game controller
does not yet exercise the native admission policies. None of this study's
unrestricted server results is a measurement of LEGO's scheduled AR policy.

## 8. Integrity, failures and remaining limits

The independent raw-data audit checks 521 saved responses across model-only and
concurrent controls, reference IDs, cold AR cache, quality evaluations, offered
ledgers, QPC arithmetic and same-stream presentation interval consistency.
Maximum disagreement between QPC deltas and reported intervals is approximately
1.42×10⁻¹⁴ ms. This establishes arithmetic consistency of the saved records, not
proof that ETW lost no events or that every presented frame reached the display.
Public analysis entrypoints reproduce the selected ordinary numbers, independent
audit and complete eight-trace summary exactly from retained raw inputs.

Preserved failures include the initial unattended focus timeout, a correctly
rejected 1 Hz sampling attempt with too few lead-in observations, the later real
third-round focus loss, profiler metadata failures and startup/log-encoding
failures. The sampling correction increased observation frequency to about 2 Hz
without weakening the fixed two-second lead-in, native gate or audit criteria.
The interrupted batch remains failed. Its additional successful third-round
Dream cell is auxiliary, not an extra primary repetition.

Long focus waits are another explicit limit: launch-to-native-origin delays
were approximately 121.7/71.8 seconds for Qwen and 85.0/23.5 seconds for Dream,
versus about 23.5 seconds for render controls. Phase alignment resets the camera
but does not reverse extra AI simulation. The later real-desktop activation
helper can reduce waits; it never substitutes flags for genuine focus checks.

There are only two complete ordinary repetitions and two sessions per profiler
condition. No confidence interval, hard kernel bound, complete engine-coverage
claim, fresh blind quality qualification or scheduler improvement is established.
The standalone profiling cases are three known states, not the whole task
distribution. Memory/utilization samples are coarse. No accepted combined
actual-PID CUDA/graphics trace yet identifies precisely which model work overlaps
the game's critical frame work.

## 9. Remaining work, in order

1. **Finish the declared measurement matrix.** Repeat the entire interrupted
   logical third round, keeping Dream/render/Qwen order and unchanged settings.
   Freeze selection before new data: first two complete old rounds plus all of
   the new third round. Do not splice its cells into the old incomplete round.
   Re-audit all three rounds and publish individual and pooled results.
2. **Capture the missing overlap evidence.** Collect separate profiled game-only,
   game+Qwen and game+Dream runs with one aligned QPC timeline, actual model/game
   PIDs, graph-level optimized tracing, foreground/frame coverage and explicit
   diagnostic gates. Measure model work inflation and overlap with rendering.
   System-wide CUDA may omit model NVTX; absent annotations must remain a limit,
   while complete graph/direct-kernel accounting is still required. These runs
   need physical Administrator UAC approval; none was launched while the operator
   was away.
3. **Use these results to choose a scheduling design together.** A roughly
   68 ms full forward cannot fit the observed roughly 6.8 ms candidate openings.
   Smaller validated ranges offer a starting point, but a recurring 5 ms-class
   kernel and its contention-time inflation must be respected. Decide whether
   phase/range-aware admission, graph partitioning or a larger-operation change
   is warranted after the overlap results. Observed gaps and maxima are inputs
   to testing, not safety guarantees.
4. **Build and validate the native control bridge for the chosen design.** Define
   GPU-complete release boundaries, event/IPC semantics, pause/resume, stop while
   paused and recovery. Verify exact IDs and frozen-progress behavior. Measure
   actual notification-to-GPU-release latency and checkpoint overhead under
   contention. Isolated CPU notification cannot substitute for this test.
5. **Establish fair scheduler controls.** Compare original unrestricted,
   checkpointed unrestricted and scheduled execution at identical backend
   settings. Include appropriate AR admission controls, repeated game-only and
   model-only controls, demand sweeps and matched-pressure diagnostics. The same
   48 offered APM is useful as an application comparison but does not isolate
   scheduling behavior at equal GPU duty.
6. **Complete paper-quality task selection and evaluation.** Tune Dream budget
   and any new implementation only on separate development states; then freeze
   a blind test set and common quality target. Keep complete, correct, on-time
   throughput separate. Extend scene control or quantify pre-origin AI-state
   variation, increase repetitions and test more than one game load before
   making general claims about diffusion-aware scheduling.

The measurements now support a concrete design discussion. They do not yet
select or validate a new diffusion scheduling algorithm.
