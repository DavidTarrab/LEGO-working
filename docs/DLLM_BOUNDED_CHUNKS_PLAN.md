# Next implementation checkpoint: synchronized chunks and renderer admission

Prepared while the user-run schema-3 ETW batch is collecting at clean source
e05cc40. This is design/continuation material, not an implemented scheduling result.
Keep the maintained checkout unchanged until every capture has finished.

## Evidence driving the next change

The same-residency pilot has identical tested outputs and lower candidate means,
but high run variation. The routing change reduces synchronization calls, while
instrumented candidate MoE blocks still span roughly 35 ms on average. Full
denoising steps remain hundreds of milliseconds. Existing CooperativeGate counts
denoising steps and only acknowledges at fully synchronized step boundaries.

The pinned decoder does input norm, bidirectional attention, residual addition,
post-attention norm, routed experts, optional shared expert, residual addition.
The model additionally does embeddings/position setup, final norm and vocabulary
projection; sampling subsequently does vocabulary softmax, confidence selection,
top-k transfer, canvas updates and output extraction. A chunk implementation must
account for all GPU submissions across that complete path.

## First bounded-execution milestone

Keep the publisher and route-plan defaults unchanged. Add an explicit optional
checkpoint mode and record its complete configuration in model health, request
results, measurement configs, paired-baseline checks and exports.

For the route-plan backend, an expert-group loop is a natural initial boundary.
Preserve sorted expert order, token/slot order, weight arithmetic, index_add order,
and the same retained hidden states. Chunk grouping cannot reroute, prune or
reorder work. Empty groups should be explicit in diagnostics and skipped without
changing gate semantics. Group size is a parameter, not a promised time budget.

Every admitted interval needs a disjoint label, submission-start QPC, synchronized
completion QPC, layer/step/expert identifiers and actual group cardinality. CPU
submission span, CUDA stream span and summed kernel duration are different
measurements. Do not add nested hook times or call a profiler percentile a
production request percentile.

Before entering a gate, synchronize all CUDA work submitted by the worker. A
paused acknowledgement then means there is no unfinished submitted work from
that owner. A gate before an expert alone is insufficient if previous attention
or sampling work is still pending. Define explicit boundaries for attention,
routing, shared expert, layer remainder, embedding/projection and sampling, or
retain the unguarded interval as a clearly measured limitation. Full coverage is
required before claiming renderer-controlled admission of the complete request.

Hooks may avoid copying the whole model implementation, but verify exact call
order and restoration when generation fails or cancellation interrupts inside a
module. Do not bypass Accelerate hooks. Context-manager restoration must remove
all temporary methods/hooks. Checkpoint control belongs to the single model
owner thread; HTTP control handlers mutate only protected state.

Do not silently change completed_chunks from steps to experts. Version the
status semantics or expose separate completed_steps and completed_compute_chunks.
Keep admission wait outside compute duration while including it in application
latency. Guard GPU allocation lifetime across long holds and stop/recovery.

## Required validation and characterization

1. Pure control tests: pause before start, pause while computing, bounded wait,
   stop while paused, repeated pause/resume, request reset, status consistency,
   hook restoration, exception recovery and single-owner serialization.
2. Actual CUDA comparisons: all canvas IDs versus the original publisher path on
   multiple prompts and 4/8/16 steps. Exercise chunk sizes including one expert,
   uneven final groups, empty expert groups and grouped attention/tail paths.
3. Pause acknowledgement: progress and output tensors remain unchanged during a
   hold after synchronized acknowledgement. Resume preserves the entire canvas;
   stop releases the hold and a subsequent request succeeds. Inspect actual CUDA
   completion, not only a host-thread flag.
4. Sequential same-residency controls: original unrestricted, checkpointed
   unrestricted, and manual holds with identical backend and prompt. Measure
   synchronization/IPC overhead and retained allocation/reservation separately.
5. Uninstrumented chunk timing across prompts/context lengths and step budgets.
   Publish all observed intervals and sample counts. Do not claim a worst-case
   guarantee from the maximum of a pilot. Attention kernels can become oversized
   as context grows; admit a stated supported envelope or report that limit.

## Renderer bridge requirements after chunks are validated

Use an explicit ABI/version and per-session identity. Bind renderer and worker
PIDs, GPU identity, QPC frequency and source/config digests. Include monotonic
request and grant sequences, render/frame-state generation, estimated next chunk,
grant expiration QPC, worker completion sequence and cancellation state.

Treat a named event as a wakeup; re-read protected/versioned state and match the
sequence after every wake. Stale events and grants must never authorize another
chunk or another process/session. Publish clear ownership and memory-order rules
for any shared memory. A cross-process named mutex is easier to audit initially;
measure its cost before considering a custom lock-free ABI.

Control/health/cancellation remain independent of admission waits. Every wait is
bounded. Parent death, renderer death, worker death, stale heartbeat, mismatched
session and shutdown wake all waiters and fail closed. Avoid circular waiting
between a worker awaiting a grant and a render thread awaiting worker progress.

The existing LegoCanAdmit predicate is a conservative observed-state/remaining-
budget heuristic. A render-state snapshot can change immediately after a grant.
It cannot prove an already running CUDA kernel will not collide with newly
arriving render work. Record admission state, estimates, grant-to-dispatch delay,
actual chunk completion and late render arrivals. Define and measure violations
instead of claiming GPU preemption or strict exclusion from a host permission.

Only after these checks compare scheduled and unrestricted execution with the
same checkpoint overhead. Freeze quality and frame constraints before choosing
the preferred chunk/policy. A capped light scene cannot establish useful headroom
scheduling. AR remains a complete-system comparator with explicit model/backend/
quantization confounders. Quality-qualified on-time offered completions remain
the paper's application metric.
