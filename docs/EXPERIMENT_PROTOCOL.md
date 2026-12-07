# Protocol for the autoregressive and diffusion comparison

## Current direction: dialogue editing, 6 December

The user now prioritizes occasional deadline-sensitive NPC dialogue edits and
Dream compared against its own unrestricted execution. APM and AR are secondary;
semantic accuracy evaluation is explicitly deferred during initial performance
engineering. The [Saria workload](SARIA_DIALOGUE_WORKLOAD_2026-12-06.md) contains
private source dialogue and angry/sad editing inputs with public provenance only.
Track event-to-available-edit latency, deadline success and frame impact during
edit bursts. Normal/forced completions, original-text fallback, unfinished output,
late output and errors remain separate. Structural completion is not semantic
accuracy. The [opt-in GPU editor](DREAM_EDITOR_RESULTS_2026-12-06.md) now implements
source IDs, editable masks, fixed tokens and16/32/64/96 length buckets. The
corrected profile uses official chat formatting, origin, temperature0.6,
top_p0.95 and a fully masked growth tail; greedy fixed-EOS v1 results are
historical controls. Pass count stays selectable. Log actual forwards separately
from scheduled passes, including seeded zero-transfer steps. Empty outputs must
be rejected as usable even if all masks are filled. Deadline finalization and
fine-grained renderer grants remain unimplemented. An initial
[game-aware prototype](DREAM_GAME_INTEGRATION_2026-12-06.md) now admits Dream
whole forwards using actual frame/RHI/fence state and game policy. Four functional
game checks match one standalone example exactly, with no foreground/capture
qualification, frame-performance result or deadline guarantee. Its idle-state
gate has no duration-fit/headroom prediction. Manual controls alone still do not
establish game admission. GPU-only routine development follows the user's preference;
synthetic independent scalar references validate new sampler arithmetic.

The action/AR protocols below remain applicable to their archived experiments
and regression checks. Their held-out95% fighter target is historical evidence,
not an already established acceptance rule for the new dialogue workload.

## Historical action/AR comparison

The paper should test whether cooperative scheduling improves the joint tradeoff
between rendering and useful on-time inference, and whether diffusion offers a
better measured tradeoff than the chosen AR system. A negative or neutral result
is valid. Meeting a frame cap in an already uncongested scene is not a scheduling
speedup. MPS results cannot establish Windows CUDA performance.

## Evidence stages

1. Environment smoke: actual CUDA and NF4 execution, versions, device capability.
2. Model correctness: publisher-equivalent output IDs, valid mask completion,
   actual quantization/placement, pause/resume and stop/recovery checks.
3. Standalone characterization: repeated warmed samples with task-quality data.
4. Unrestricted contention: game only, model only, and both, on common QPC windows.
5. Game-controlled scheduling: measured render admission and bounded compute,
   with output equivalence, shutdown safety, and checkpoint overhead controls.
6. Final paired matrix: repeated workload/demand sweeps with quality and frame
   constraints fixed before choosing a preferred configuration.

Do not relabel data from an earlier stage as a later-stage result. In particular,
manual HTTP controls and separate-process contention do not establish stage 5.

The [Dream execution study](DREAM_EXECUTION_MEASUREMENTS_2026-12-02.md) and its
[measurement protocol](DREAM_MEASUREMENT_PROTOCOL.md) characterize standalone
GPU granularity and manual checkpoint/control costs for the dense primary pair.
Profiler activity spans, host forward time, CPU sampler time and HTTP control
RTT are distinct measurements. Preserve the original fresh-connection results
alongside the persistent-control follow-up; neither establishes renderer
admission, a hard execution-time bound or fresh blind response quality.

The [4 December static-canvas study](DREAM_STATIC_CANVAS_RESULTS_2026-12-04.md)
activates 32 positions and compact CUDA predictions, retaining 32 passes as an
equal-pass reference and exposing qualified pass schedules before requests.
Its new numerical, ordinary timing, actual offered-load and single blind results
remain standalone evidence. New game captures must freeze this configuration.
Source/Git metadata and offered-case setup now run before the arrival origin;
the native game's QPC origin remains authoritative. Preserve the earlier client
records and explicit method amendment instead of adjusting old timestamps.

The [5 December compute study](DREAM_COMPUTE_REDUCTION_RESULTS_2026-12-05.md)
keeps 32 positions and 32 scheduled default passes while omitting unused model
calls: ordinary defaults execute 31 forwards. Keep logical schedules and actual
work as separate counters. First-step probes retain their observed forward.
The 24-position diagnostic is not a selected replacement canvas. This standalone
study adds no achieved APM, game-frame result or renderer admission policy.

## Workload and metric definitions

Record prompt text and token counts for each tokenizer. Use the existing fighter
prompt as a compatibility workload, then a frozen multi-state task set and a
separate dialogue workload. Chat templates and precision/quantization are part
of the model configuration. LLaDA-MoE NF4 versus Llama GGUF is a comparison of
complete systems; it does not isolate the inference architecture alone.

Latency begins at scheduled arrival and ends at final usable response. Record
dispatch lateness and service time separately. There is one outstanding request;
arrivals missed while busy are skipped, never silently queued. Retain an offered
arrival ledger and finish an already-running request after the arrival window.
The game must remain active during that drain; include drain in aligned frame
and elapsed-time measurements. Reject incomplete coverage.

Report completed APM, completed-action deadline misses, skipped arrivals, errors,
and on-time completions divided by all offered arrivals. HTTP success and an
action parser are not a semantic quality score. Quality-qualified APM additionally
requires a frozen acceptance rubric applied to every candidate completion.

Diffusion full-canvas generation time is distinct from AR prefill/decode. Actual
visible output counts exclude EOS/special tokens; requested canvas positions and
all raw IDs remain available. Per-step p95 within one request is not request p95.
Reciprocal service time is not an achieved offered-load rate.

Presentation intervals are not pure GPU render times or proof of display. Report
FPS, p50/p95/p99 intervals, long-frame fractions against declared thresholds,
capture coverage, and render-only deltas. A capped average of 60 FPS does not
prove every interval is below 16.67 ms. Coarse NVML samples cannot prove kernel
causality or overlap. Keep Nsight/full GPU tracing separate from benchmark runs.

## Controls and provenance

Freeze source/model/tokenizer/remote-code revisions, weight hashes, executable
and DLL hashes, driver, environment lock, device placement, attention/cache
settings, quantization, scene/camera, resolution, frame cap, and power/thermal
observations. No shader/build work may overlap timed runs. Store source hashes
even when a smoke run uses a dirty tree, and mark such runs explicitly.

Compare normal model-only execution, checkpointed unrestricted execution, and
each scheduled policy with identical backend settings. Measure checkpoint/IPC
overhead independently. Use a deterministic heavier scene as well as the light
smoke scene; sweep offered demand through saturation. Use matching per-model
standalone controls. Run AR and diffusion sequentially, each sharing the GPU
with the game, unless simultaneous model residency is the question being tested.

For paper measurements, begin with at least three counterbalanced 120-second
repetitions, repeated baselines, stable foreground before warmup, and sufficient
sample counts for the requested tail. Increase repetitions when variability or
rare events demand it. Publish individual trial results and run-level variation;
do not average per-run percentiles and call them a pooled tail.

## Native quantized diffusion qualification

The [2 December controlled baseline](CONTROLLED_BASELINE_RESULTS_2026-12-02.md)
uses independently verified original BF16 weights quantized to stock Q4_K_M
without imatrix for both models. Its shared three-example controlled-language
task and 95% held-out target were frozen before test outputs. Both fail the
target; complete replies and useful APM must not be relabeled equal-quality
success. Repeated frozen test outputs establish reproducibility, not extra
independent samples. Future tuning requires separate development data and a
new blind evaluation. Game qualification/capture after control-only source
changes must bind a new continuation freeze proving unchanged model service.

The selected native baseline uses Q4_K_M and the stock llama.cpp CUDA encoder;
the preserved publisher-validated PyTorch baseline uses NF4/BF16. Exact original
tensor-to-unquantized-GGUF conversion and native/HF tokenization are checked before
quantized runtime validation. Native protocol v2 independently verifies greedy
sampling/transfer from retained actual CUDA logits and requires deterministic
repeats and synchronized control/recovery. It followed failed v1 CPU/CUDA
probability-parity diagnostics, which remain visible and unresolved. This does
not establish probability or output-ID equivalence across devices/quantizations.
See [the native results](LLAMA_CPP_DIFFUSION_RESULTS_2026-12-01.md).

Treat native qualification as this explicit scoped milestone; do not relabel it
as passing the historical publisher-equivalence gate. Future numerical changes
must preserve failure records and declare acceptance criteria before selection.
Response-quality, unrestricted contention and renderer admission remain separate.
Native capture gates also bind runtime DLL hashes, numerical/graph environment
and confirmed full CUDA layer placement. Keep quantization and attention fixed
between each system's standalone, contention and scheduled controls.

## Failures and eligibility

Preserve failed and excluded directories with their status and reason. Require
complete PID-filtered frame coverage and foreground/non-minimized samples during
the measured interval and two-second lead-in. Sampling is not proof of continuous
visibility. Window switches, missing GPU/frame tails, unexplained errors, model
offload, and mixed timing semantics require investigation before inclusion.

Public summaries must contain only selected portable fields. Raw traces, model
weights, licensed engine content, process-local paths, and caches stay ignored.
The implementation log should connect each claimed result to its raw run and
state exactly which stage it supports.

## Foreground gate and external warmup records

New external captures require render measurement schema 3: the game waits for
two continuous seconds of foreground observations after scene warmup before
publishing its QPC origin. On Windows the foreground window must belong to the
game, be visible, and be non-minimized. A 120-second focus timeout produces no measurement.
The HTTP client rejects older packages when `--require-focus-gate` is supplied.
Schema 2 is rejected because its process-only foreground check could admit a
minimized window. Schema 3 records `focus_visibility_checked: true` on Windows.
The completed game record retains foreground-loss QPC transitions observed at
game ticks. Audit these through inference drain, excluding only the later unused
game tail. Continue to require the independent one-Hz foreground/non-minimized
samples across the fixed two-second lead-in and entire inference window; require
at least two samples in each portion and no sample gap above 1.5 seconds.
Neither sampling method proves visibility between observations.

An orchestrator warmup is counted only from a retained completed-response record
whose server and full request match the client request. Record its hash and
separate external/client counts; compare their total with the standalone control.
Do not amend old configurations to remove a discovered mismatch.

`node tools/Audit-LegoExternalBatch.mjs BATCH NEW_OUTPUT_JSON` audits preserved
batch windows and controls. Execution success, descriptive frame eligibility,
matched-control eligibility, and paper readiness remain separate fields.
