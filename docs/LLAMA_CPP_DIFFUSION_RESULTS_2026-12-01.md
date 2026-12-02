# Native diffusion migration and standalone results — 1 December 2026

The LLaDA-MoE diffusion model now runs through native llama.cpp/GGML CUDA,
alongside an AR server built from the same pinned upstream source. At the same
64-position, 64-denoising-step budget, the fresh counterbalanced comparison
reduced mean complete-response application latency from **32.929 s to
2.018 s: 16.32× faster, or 93.87% less latency**. AR averaged
**0.275 s** in that same comparison. The native diffusion system remains
**7.33× slower than AR** on this workload.

This completes a native backend migration and a standalone engineering pilot.
It does not establish game-controlled scheduling, held-out task quality or a
precision-preserving architecture comparison. All original runs and failures
remain intact. Selected, portable data, every timed response and tuning-screen
response are in [the results JSON](results/native_diffusion_migration_2026-12-01.json).

## 1. Implementation and configuration

The backend uses unmodified upstream llama.cpp
`0a1ef309cdbb9f2024f58a38fb4c42352c5db569`, the revision already pinned by the
integrated AR implementation. Upstream's [merged LLaDA-MoE support](https://github.com/ggml-org/llama.cpp/pull/16003)
provides the model converter, noncausal encoder graph, quantization and CUDA MoE
execution. There is no custom CUDA kernel or fork of the model graph.

An isolated Release build targets CUDA SM120 and enables stock CUDA graphs.
It builds the diffusion worker, stock AR server, quantizer and diffusion example
together. The historical integrated scheduling build remains separate: its
graph-observation constraints are not silently imposed on this optimized baseline.
Graphs are compiled and enabled here; replay's contribution was not separately
profiled for diffusion.

The selected diffusion configuration is:

- LLaDA-MoE-7B-A1B-Instruct revision
  `783d3467f108d28ac0a78d3e41af16ab05cabd8d`; native metadata reports
  7,356,880,896 total parameters.
- Stock **Q4_K_M GGUF**, matching AR's quantization family. GGUF SHA-256 is
  `ddf819707d1554b115a45007df677428517fbf4ff9086e0739d2971f0273d026`;
  file size 4,520,660,800 bytes. The former implementation used bitsandbytes
  NF4 with BF16 computation. Those are different representations.
- All 17/17 model layers confirmed on CUDA; eight CPU threads for confidence
  reduction, one request owner and one sequence. No CPU model-layer fallback.
- Full noncausal encoder forwards, **64 output canvas positions, 64 steps**,
  no layer skipping, no prompt cache, greedy full-vocabulary confidence-based
  remasking, Flash Attention explicitly **off**.
- Exact pinned chat template and tokenizer. The six fighter calibration prompts
  occupy about 186 diffusion prompt tokens; AR has its own tokenizer/template
  and about 188 prompt tokens. Actual counts are retained for each request.
- No probe-logit file writes in timed production execution.

AR uses the preserved **Meta Llama 3.1 8B Instruct Q4_K_M** GGUF, verified from
its actual metadata and bound by SHA-256 in every launch record. Its original HF
checkpoint revision was not newly established here; preserve that artifact-level
provenance limitation for the paper rather than inventing a snapshot revision.

The small C++ HTTP/sampling layer implements the publisher's single-block greedy
rule while leaving model execution to upstream. Calling the stock example
unmodified would change two important semantics: its zero-temperature/default
filter path does not implement this reference full-vocabulary greedy confidence,
and its block arithmetic includes the prompt in the requested length. The worker
instead defines output canvas length explicitly and validates the transfer
schedule. Confidence comes from synchronized actual model logits, with an
independent parallel float64 CPU reduction. Whole-step synchronized pause/resume
and stop/recovery remain available through the existing HTTP control protocol.

`Run-LegoDllmCaptureBatch.ps1` now defaults to `-DiffusionEngine llama-cpp`,
requires an explicitly selected validated GGUF and uses AR's server from the same
build directory. `-DiffusionEngine pytorch` preserves the historical backend.
The migration does not launch or qualify a new game capture.

## 2. Correctness evidence and a numerical limitation

The original three checkpoint shards were hash checked before conversion.
Every one of **3,219 HF tensors**, including ordering of merged experts, was
compared with the **195 unquantized GGUF tensors**. Values matched exactly as
BF16 bytes or exact F32 upcasts; all source tensors were consumed and the chat
template matched. This establishes conversion integrity before lossy quantization.

Native validation `native-q4-validation-03` at clean source `629da3e` passed:

1. Native C++ sampler tests, including confidence ranking rather than raw-logit
   ranking, transfer schedule, ties and nonfinite-value rejection.
2. Eleven native/HF rendered-template and token-ID comparisons, including Unicode.
3. Independent PyTorch float64 softmax/argmax calculations on retained actual
   CUDA logits: probabilities agree within 1e-8 and first-step canvases match
   exactly for three eight-position probes.
4. Three repeated full 64/64 generations with equal output canvas IDs.
5. Pause during a synchronized step boundary, unchanged progress while paused,
   resume with equal final IDs, stop while paused and successful recovery.
6. Rejection of invalid budgets/types, unsupported stochastic/cached/skipping
   requests, prompt masks and unknown fields.

**CPU/CUDA probability equivalence remains unresolved.** Original protocol v1
failed its assumed 0.02 absolute winning-probability tolerance. Separate Q8_0,
unquantized BF16, attention, cuBLAS precision and TF32 diagnostics did not isolate
the cause. This cannot be attributed solely to GGUF quantization or conversion.
The selected final validation agrees on all 24 CPU/CUDA top-1 probe choices, but
the maximum winning-probability difference is **0.1454**. This matters because
confidence affects the order in which diffusion positions are committed.

Protocol v2 was explicitly revised **after** those failures. It keeps the
CPU/CUDA diagnostic and a 90% top-1 gross-consistency gate, and directly verifies
sampling from the actual CUDA logits instead of claiming cross-device probability
parity. The full diagnostic records, including the failed legacy tolerance, are
published in the selected JSON. Passing v2 establishes the stated native sampler
and controls; it does not prove CPU/CUDA, NF4/Q4 or publisher end-to-end numerical
equivalence. The root cause and broader task consequences need investigation.

## 3. Fresh matched comparison

Raw batch: `matched-native-migration-01`; clean source `629da3e`. RTX 5070 Ti
16 GB, driver 610.88, CUDA 12.8; PyTorch 2.7.1+cu128 and bitsandbytes 0.48.2 for
the preserved baseline. The script verifies that the critical PyTorch inference
sources still match the successful earlier publisher-validation gate.

Each model answered the same six previously inspected v2 calibration cases in
three rounds: **18 timed replies per system, 54 total**. Each of the nine model
blocks had one retained warmup. Orders were PyTorch/native/AR, native/AR/PyTorch,
then AR/PyTorch/native. Models occupied the GPU sequentially; no game, conversion,
build or profiler overlapped timing. Latency is QPC-measured HTTP dispatch through
response parsing/evaluation. This is an unpaced latency pilot, not an achieved
APM measurement or an estimate of the request tail.

| System | Mean reply latency | Naturally ended, structurally complete | Policy-correct action |
| --- | ---: | ---: | ---: |
| Diffusion, preserved PyTorch NF4/BF16 | 32.929 s | 18/18 | 12/18 |
| Diffusion, native Q4_K_M | 2.018 s | 18/18 | 12/18 |
| AR, native Q4_K_M | 0.275 s | 18/18 | 15/18 |

| Round | PyTorch diffusion | Native diffusion | Native AR | Diffusion migration speedup |
| --- | ---: | ---: | ---: | ---: |
| 1 | 32.776 s | 2.026 s | 0.280 s | 16.18× |
| 2 | 33.039 s | 2.005 s | 0.273 s | 16.48× |
| 3 | 32.973 s | 2.022 s | 0.273 s | 16.30× |

These are three repetitions of six calibration tasks, not 18 independent tasks.
No confidence interval or p95/p99 inference is justified here. Round-level ratios
and every observed latency remain available rather than only the favorable mean.
The measured speedup is for the complete system migration, including quantization,
execution engine and sampling implementation. It is not a controlled claim about
diffusion versus AR architecture or quantization in isolation.

Whole-device NVML was sampled every 200 ms. The portable JSON gives per-block
utilization, memory, power, temperature and clock summaries for timed windows,
excluding warmup. These observations include desktop/driver allocations and
cannot establish per-process GPU memory, GPU kernel timing or kernel causality.
There is no frame-time or co-scheduling result in this batch.

![Observed standalone migration latency](results/native_diffusion_migration_2026-12-01.svg)

A separate **30-second paced integration check**, `native-paced-integration-01`,
offered six requests at 12 APM through the existing measurement client. All six
naturally ended and were structurally complete, with zero skips and deadline
misses: 12 complete replies/minute and 8 policy-correct replies/minute. This is
a short pipeline check, not maximum capacity or a matched AR load experiment.
Every system also reproduced identical text for each case across all three
latency rounds. Native request timing instrumentation averaged 1.681 s across
synchronized forwards and 0.321 s in sampling/reduction; these host intervals
include their respective work and are not individual GPU kernel timings.

## 4. Tuning decisions and response-quality issues

All tuning candidates and texts are retained, including rejected settings.
Q4_K_M/automatic Flash Attention produced 2/6 correct actions at 64 steps;
disabling it produced 4/6 and became the selected configuration. Q8_0 did not
provide a dependable quality improvement: at 64 steps, automatic attention gave
3/6 correct and attention off gave only 5/6 structurally complete replies.
Higher precision is not assumed to fix task behavior.

A separate Q4/attention-off screen tested 64, 32, 16 and eight steps. At 32 steps,
generation was about 1.01 s and the structural/action scorer reported 6/6 complete
and 4/6 correct. Manual inspection nevertheless found garbled wording, including
“choose an when at this distance.” **That setting is rejected for deployment**;
its apparent speedup is not reported as successful complete-response performance.
The chosen 64-step setting retains the reference budget.

The native 64-step system still chooses dodge instead of attack for a healthy
near enemy, and retreat at health 26 even though the retreat threshold is 25.
Some correct actions have incomplete or false policy explanations. AR also has
a policy error. Structural completion means EOS plus the prescribed two-line
format; it does not certify explanation truth, grammar or useful game behavior.
Evaluator 3.0 was developed after earlier calibration outputs were inspected,
and the native configuration was selected using these same six cases. A separately
frozen held-out evaluation is essential before paper-quality conclusions.

## 5. What the migration changes, and what comes next

The native path removes the Python per-expert execution loop from model forwards
and uses stock optimized quantized MoE operations. That is consistent with the
large measured improvement, but no new profiler attribution experiment isolates
its contribution. Residual diffusion work still includes 64 full-sequence
noncausal passes, full encoder logits and synchronized CPU confidence reduction.
AR reuses a causal KV cache while generating individual tokens. These workloads
remain substantially different even with a shared optimized engine.

Continue in this order:

1. Preserve this 64/64 native baseline. Investigate cross-backend numerical
   discrepancies separately, with routing/logit diagnostics and unquantized
   references, without silently changing acceptance tolerances or timed defaults.
2. Freeze a held-out action/explanation workload and acceptance rubric before
   selecting another precision, sampler, model or step budget. Score every reply;
   add human review where the current parser cannot judge explanation quality.
3. Complete the survival game's pending positive foreground/focus-loss, viewport,
   imagery and load gates. Its minimized-start rejection passed; a larger packaged
   game alone does not establish meaningful rendering contention. Investigate the
   retained foliage navigation warnings before making AI gameplay claims.
4. Gather matched game-only, native-model-only and unrestricted game/model trials
   with aligned QPC windows, full drain coverage, frame capture, GPU telemetry,
   repeated counterbalanced conditions and fixed response-quality settings.
5. Characterize synchronized native step/checkpoint and IPC overhead. A roughly
   two-second request does not imply frame-sized compute chunks; whole-step
   control cannot interrupt an already submitted kernel.
6. Implement and validate bounded graph/expert chunks and the renderer admission
   bridge. Compare optimized stock, checkpointed unrestricted, manual pause and
   game-controlled execution separately, including graph-replay tradeoffs and
   unchanged final output IDs within each fixed configuration.
7. Run the final demand/scene matrix through saturation, with sufficient independent
   trials and samples for the chosen tails. Report useful on-time responses jointly
   with rendering impact, errors, skips, quality and memory. Negative results remain valid.

See [migration mechanics and reproduction](LLAMA_CPP_DIFFUSION_MIGRATION.md),
[the protocol](EXPERIMENT_PROTOCOL.md) and [the handoff](HANDOFF_2026-12-01.md).

Final portable checks passed: 32 diffusion Python tests, two trace tests, 24
JavaScript tests, PowerShell parsing, publication scan and whitespace checks.
The actual native capture prerequisite block also passed read-only EXE/GGUF/source/
DLL/environment checks against the retained validation and 17/17 placement log.
This is prerequisite evidence, not an elevated ETW or game integration test.
