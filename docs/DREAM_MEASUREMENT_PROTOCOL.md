# Dream execution measurements: predeclared protocol

The purpose is to characterize the qualified dense Dream 7B Q4_K_M backend for
future scheduler design. No renderer admission algorithm is implemented here.
The primary runtime and its activation remain unchanged. A separate executable
is generated from the exact qualified worker and links the same runtime DLLs.

## Conditions and acceptance

Use the active Dream model, 64 positions, 32 full-depth forwards, masked readback,
Flash Attention on, context/batch/ubatch 512, eight CPU threads, one request.
Compare original graphs on/off, diagnostic observer off with graphs on/off,
diagnostic layer checkpoints with graphs off, and diagnostic eight-node
checkpoints with graphs off. A graph node is a GGML operation, not a CUDA kernel.
The diagnostic observer synchronizes graph ranges and admits manual pauses only
after synchronized completion. This measures a mechanism similar to LEGO's
observer, not the complete game/C ABI/IPC path. It cannot preempt a running kernel.

Require exact 64-position canvas IDs against the migration reference on all 18
calibration cases before timing a condition. Retain incorrect policy responses;
they are not exclusions. Any mismatch stops the ordinary matrix, with raw output
preserved. Stop/recovery through a finer checkpoint must also be qualified before
claiming cancellation support. Do not change sampler, transfer schedule or graph.

## Ordinary timing

Six counterbalanced rounds, six conditions, six fixed calibration cases per cell
(two for each action; choose in workload order before results). Use the six-row
Williams order [0,1,5,2,4,3] with cyclic relabeling, balancing positions and all
directed adjacent pairs; use the same seeded case shuffle
within each round. Retain two warmups per cell; startup is excluded. Run ten
seconds of repeated preconditioning before timed requests in each cell. Record
every request, every step, GPU telemetry, temperatures, clocks and power where
available, source/model/runtime hashes and exact configuration/environment.
No other model, game, compilation, conversion or profiler may overlap this batch.
NVTX and per-range logging are off during ordinary comparisons.

Report HTTP latency, generation/forward/sampling host times, step distributions,
paired per-round overhead and individual round means. Steps are nested in
requests and runs; pooled p99 is descriptive, not an independent-sample claim.
With only 36 requests/condition, do not assert a reliable request p99 or a hard
worst-case bound. Bootstrap paired round means, not individual steps.

## Separate diagnostics

Retain synchronized layer/eight-node host ranges on separate requests. Profile
separately with Nsight CUDA+NVTX, node-level CUDA graph tracing, CPU sampling off.
Keep load/warmup outside inference NVTX ranges when aggregating. Attribute GPU
activity using timestamp containment and process identity; use interval unions
for busy time, not sums of overlapping durations. Report kernels, copies, GPU
envelope, busy union and host forward duration separately. Residual host time is
not a measurement of CPU execution alone. Profiler timings are perturbed and
never substituted for the ordinary comparison. Check profiled output IDs too.

Measure 30 manual HTTP pause acknowledgements per condition at seeded, shuffled
stratified phases spanning the warmed request duration with a 250 ms completion
margin, beginning after one completed step. Cycle the first three selected cases;
retain actual acknowledged outer-step indices, idle control RTT, a 100 ms hold
and resumed canvas equivalence. These are HTTP request-to-response times, not a
direct timestamp of the GPU becoming idle, and the phase jitter remains visible.
Whole-step and finer checkpoint conditions remain standalone manual controls.
Report missing pauses/timeouts as failures, not discarded samples. No pause
latency is proof that a game frame met a deadline.

Optional shape diagnostics use exact raw prompt counts 64/128/256/448 plus a
64-position canvas, verified by the actual server. These synthetic lengths test
execution scaling, not response quality or achieved APM. Preserve all output IDs.

Compare observed ranges against 8.33/16.67/33.33 ms only as design constraints.
Game-only traces, unrestricted contention, renderer admission, fresh blind
quality and a demand-sweep matrix remain later evidence stages. The migration
budget is not a tuned Dream quality/position-count optimum.

## Control-path follow-up declared after the ordinary batch

The first 120 pause trials succeeded but exposed approximately 14–15 ms median
idle urllib control RTT. Diagnose this separately before attributing it to the
backend: four counterbalanced rounds of 100 idle calls for each of default
urllib, explicit no-proxy urllib, fresh direct HTTPConnection and persistent
direct HTTPConnection. Record every response; do not replay failed requests.
The native worker, model, sampler and ordinary timing results remain unchanged.
Then repeat 30 stratified pause trials for whole-step/graphs-on, layer/graphs-off
and eight-node/graphs-off using a single-threaded persistent direct control
connection. Generation requests retain the original client. This isolates the
control transport without turning it into renderer admission or a native IPC
benchmark. Preserve the original slow-transport measurements and all actual
hold durations rather than subtracting a median RTT from individual trials.
