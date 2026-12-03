# Game usage and dense-pair contention: measurement protocol

This is a measurement stage before choosing a new scheduling algorithm. Preserve
the qualified Dream/Qwen runtime and survival-game package. No new admission
policy, quality tuning or model budget is part of this stage.

## Capture qualification first

Use the qualified v7 survival package, Landscape_Map, original GameMode,
1920×1080, 60 FPS cap, fixed clock/health, input processing disabled, seed 1,
camera yaw 3 degrees/second and 20 seconds of scene warmup. The native foreground
gate and independent foreground/minimized observations remain mandatory.
New captures sample foreground state about twice per second. A nominal
one-second wait plus probe overhead can leave only one observation in the
fixed two-second audit lead-in; the eligibility criteria remain unchanged
(at least two lead-in observations, no bad observations, maximum 1.5 s gap).
First collect short game-only diagnostic captures at 100% and 200% screen
percentage using Nsight CUDA/NVTX/DX12/WDDM and the separate minimal DXGI
presentation capture. Verify nonempty, PID-filtered GPU workloads and frame
events, full native-window coverage, trace origin/QPC alignment and trace-loss
diagnostics before designing the full batch around these fields.

The diagnostic trace deliberately has more overhead than an ordinary frame
capture. Keep GPU timelines separate from ordinary latency/FPS comparisons.
Intervals with no recorded game GPU work are candidate openings, not proof
that all engines/other processes are idle. Keep direct/compute/copy queues and
the union distinguishable. Do not add overlapping command-list durations.

## Ordinary comparison

Start with three counterbalanced repetitions of game-only, game+Qwen and
game+Dream at the 200% render load, each with a 120-second inference arrival
window. Use 48 offered actions/minute, one outstanding request, skipped busy
arrivals retained, fixed 5-second application deadline, full 18-state known
calibration workload, seed fixed per round and identical offered ledgers.
Model-only controls use matching settings, arrivals, case order and warmups.
Dream stays 64 positions/32 steps; Qwen keeps its 64-token ceiling and cold
cross-request cache. Both retain full CUDA offload and Flash Attention on.

Retain a model-resident but idle lead-in before each active period where the
capture support permits exact QPC alignment, with phase-matched game-only
controls. This distinguishes residency/scene-phase changes from active compute.
Finish in-flight requests while the game remains foreground, and include drain
in the aligned active frame interval. Missing frames, focus loss, trace loss or
unexplained runtime/capture errors require investigation with failed files kept.
Incorrect model decisions and skipped arrivals are outcomes, not exclusions.

The workload was already inspected. Its results are descriptive task correctness,
not a new blind quality test or an equal-quality paper comparison.

## Diagnostic overlap and control measurements

Collect separate short profiled runs at the same game settings. For combined
CUDA/graphics timing, start the model only after an elevated Nsight system-wide
CUDA collection has started; verify that the actual model PID has CUDA activity.
Do not assume child-process injection or merge relative timestamps from unrelated
traces. Use the recorded Windows QPC trace origin and retain all alignment checks.

Characterize observed game work spans/openings, request latency inflation,
Dream forward/kernel duration inflation, memory residency and frame tails.
Check exact output IDs against standalone references. Inspect the existing LEGO
AR admission/checkpoint code and record which components have fresh measurements
versus source-derived behavior. Native/event control-path measurements, where
added, must use synchronized model boundaries, preserve cancellation/recovery
and remain transport diagnostics rather than a new scheduler policy.

No percentile or maximum from a few traces is a certified execution bound. Use
round-level variation, retain individual runs, and explain profiling overhead,
dynamic clocks, background activity, queue coverage and remaining uncertainties.

### Trace integrity repair and separate instrumentation conditions

The 3 December follow-up found CUPTI original-graph/node-ID errors when tracing
individual nodes of replayed Dream CUDA graphs. Host-only tracing, software CUDA
tracing and an older workspace-only profiler did not remove them. Preserve those
attempts as auxiliary diagnostics; do not call them error-free timing captures.
This issue also affects the earlier graphs-on node trace in the Dream execution
report. Ordinary measurements did not use Nsight and are separate evidence.

Use **graph-level tracing with replay enabled** for optimized execution envelopes,
and **node-level tracing with replay disabled** for individual-kernel diagnostics.
Keep both models in each condition. Disabling replay is an explicit diagnostic
ablation, not a new primary configuration. Do not calculate a replay speedup from
this matrix: the tracing granularity changes at the same time. Warm all three
measured cases, then retain 30 seconds of back-to-back persistent-HTTP requests
and their drain. This is profiling stress, not offered-arrival APM performance.

`dllm/profile_primary_gpu.py` records the source snapshot, complete runtime/model
bindings, actual target PID, environment, requests and exported target logs.
`dllm/audit_primary_gpu.py` independently checks IDs/cold AR cache, profiler
diagnostics, complete synchronized Dream forwards, repeatable per-case activity
counts and at least two seconds of idle collection after the measured interval.
Generic partial-event warnings at profiler stop remain visible; these checks do
not certify zero trace loss. Each Dream forward is represented by a replay graph
or a complete 985-kernel direct launch; shape transitions can yield 31 replay
graphs plus one direct forward in an action. Never mistake that for missing work.

For example, after entering the DLLM environment and supplying real local paths:

```powershell
& $env:LEGO_PYTHON dllm/profile_primary_gpu.py --manifest $manifest --nsys $nsys --architecture qwen --mode standalone --graph-granularity graph --output-dir NEW_PROFILE_DIRECTORY
& $env:LEGO_PYTHON dllm/audit_primary_gpu.py NEW_PROFILE_DIRECTORY --manifest $manifest
```

Dream additionally requires `--diagnostic-bin` pointing to its qualified separate
measurement build with identical primary DLLs. Individual-kernel diagnostics use
`--graph-granularity node --disable-graphs`. The summarizer is
`dllm/summarize_primary_gpu.py`. All paths must be new, with failed captures kept.

Combined graphics/CUDA collection requires an Administrator session and a freshly
prepared primary contention plan passed through `--game-plan`. The game runner
now defaults its detailed capture to `graph:host-only`. It records the actual
graph tracing options. The graphics analyzer accepts actual-PID graph events as
well as kernels, rejects profiler error diagnostics, and optionally accepts an
explicit complete QPC subset through `--window-file`. That subset must be inside
the unchanged native game window with the same frequency. Verify actual CUDA
coverage before making a combined model/game timing claim.

## Isolated native state-notification primitive

Measure the actual `FLegoStateSignal` header used by the current AR scheduler,
comparing its notification path with a condition-variable 200-microsecond timeout
matching the scheduler's polling mechanism. Use four balanced rounds of 250
state changes per mode, with both process-default and temporarily requested 1 ms
timer periods (4,000 observations total). Randomize producer timing with an
independent high-resolution waitable timer; record its actual delay so a coarse
producer sleep does not artificially align both threads to the same timer tick.
Restore timer requests after each block. Run this alone, outside all GPU/game
timing. These are CPU state-observation delays, not model pause, GPU release,
renderer admission, or latency under game/model CPU contention.
