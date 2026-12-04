# Dream with a static canvas and compact GPU predictions

4 December 2026. This study changes the standalone Dream implementation while
keeping 32 diffusion passes as a reference operating point. It does not measure
a new renderer scheduling policy or game performance.

The qualified candidate uses **32 fixed positions**, replacing the old 64-position
canvas. Its sampler now returns compact GPU token/confidence predictions, with
targeted CPU fallback near confidence ties. One server can accept separately
qualified 4/8/16/32-pass schedules **between requests**. Pass count was not
optimized in this continuation; 32 is the default reference for an equal-pass
comparison. The historical 32/16 joint-search result remains development evidence.

The primary result is 2,367.37 to 1,901.91 ms generation time: **19.7% less time,
or 1.245× service speed**, at the same 32 passes. Combined worker CPU work falls
89.9%, and accounted output device-to-host bytes fall 99.0%. The blind candidate
finishes 96/96 replies and scores 87/96 correct, compared with 84/96 for the old
canvas and 85/96 for Qwen. None reaches the separate 95% quality target.

The first load experiment exposed an initial client-clock setup confound. It is
preserved and replaced by a declared corrected batch, rather than adjusting old
timestamps. The corrected experiment achieves the same 24 completed and 21
correct on-time APM for both implementations at 48 offered APM. The qualified
32-position CUDA backend is now the primary baseline; its 95% paper-quality
target remains unmet.

## 1. Static positions and adjustable passes

The user's clarification supersedes optimizing a single combined position/pass
budget. Position count is fixed for the server's lifetime. Pass count selects an
entire publisher transfer schedule before each request; unsupported counts and
position changes return an error. Default requests use 32 passes. This is a
backend control interface, not admission controlled by the game.

At the unchanged 32-pass reference, the inspected development data are:

| Positions | Correct action/reason | Contract complete | Diagnostic mean generation |
| --- | ---: | ---: | ---: |
| 32 | 47/54 | 54/54 | 1,974 ms |
| 40 | 43/54 | 54/54 | 2,016 ms |
| 48 | 45/54 | 52/54 | 2,333 ms |
| 64 | 42/54 | 50/54 | 2,400 ms |

At 32/32 the development candidate gains five and loses zero reference-correct
cases. The candidate was frozen before the 96-state fresh evaluation.32 is a
practical qualified choice for this short controlled workload, not a universal
position optimum. It is also the smallest canvas allowed by the current native
backend's `steps <= positions` rule at the 32-pass reference. The earlier 24/16
calibration candidate lost reference-correct cases; 28-position variants and
lower pass counts remain historical development observations.

Fresh visible outputs average 21.56 tokens for Qwen (sample SD 2.57),21.31 for
Dream 64/32 (SD 2.71), and 21.13 for Dream 32/32 (SD 2.80). All have a 17-23-token range,
excluding tokenizer specials and terminal EOS. This current prescribed-response
task differs from the earlier longer-response workload.32 positions leave room
for its actual replies and EOS; this does not qualify arbitrary longer dialogue.

More passes do not guarantee higher correctness. At 32 positions, historical
development scores for 4/8/16/32 passes are 44/45/50/47 correct of 54. The 4-pass
setting has 52 contract-complete replies; the others 54. These are known
development observations, not a new search or blind qualification of every
budget. The scheduler must account for incomplete/incorrect responses at each
budget rather than treating all enabled schedules as equal-quality actions.

## 2. What changed in the sampler

The old native sampler copies each required full vocabulary row to the CPU,
then computes a greedy token and FP64 softmax confidence. The new isolated
executable keeps the original model graph at a given canvas and the original
DLLs, and reduces the actual
device-resident output rows on the GPU. It copies 16-byte prediction records
instead of full 152,064-entry float32 logit rows. It still performs every
requested model forward. Zero-transfer steps can skip prediction reduction;
steps transferring all remaining positions need only argmax.

GPU and CPU exponentials/reduction orders can differ. A 1e-8 probability-error
guard and 2e-8 boundary-gap guard trigger CPU reference computation of the
ambiguous rows, retaining definitely selected/unselected rows. This guard has a
conditional correctness argument and explicit fixtures; it is not a universal
error bound or probability-bit-equivalence claim. Verification mode recomputes
all rows from the actual CUDA logits and checks transfer selection. Production
keeps only the targeted fallback. The old CPU path remains available.

Primary constants are unchanged: dense 7,615,616,512-parameter Dream and Qwen,
Q4_K_M without imatrix, pinned weights/revisions, full 29/29 CUDA placement,
Flash Attention on, eight threads, context/batch/microbatch 512, and the ordinary
graphs-enabled environment. Dream keeps the publisher float32-derived schedule,
preceding-row alignment and greedy selection. AR cross-request prompt caching
stays off; within-request KV caching stays on. This remains a controlled
comparison of two complete systems, not a pure causal isolation of architecture.

## 3. Correctness gates

Build 05 uses the shared CUDA runtime and unchanged primary DLLs. It passes 12
real-GPU row fixtures,16 invalid-input checks,1,005 CPU confidence-guard fixtures
and eight step-schedule fixtures. The CUDA unit maximum confidence error is
1.11e-16 on its finite fixtures.

The 64/32 gate checks 18 calibration cases in CPU, CPU observer, full GPU
verification and production GPU modes. The 32/32 gate checks 72 calibration and
development cases in all four modes. Full canvases, visible IDs, content and
transfer counts match saved CPU references. Maximum observed confidence errors
in full-model verification are 3.90e-13 and 5.20e-13, respectively.

The mixed-pass gate issues 72 verification and 72 production requests on one
fixed 32-position server, rotating 4/8/16/32 budgets across 18 cases. Every result
matches the CPU reference for that request's schedule; maximum verification
error is 6.71e-13. Omitted/default steps, rejected position changes, unsupported
counts, synchronized pause/hold/resume, stop while paused and recovery pass.
Six retained actual-logit probes are independently recomputed using CPU FP64.

The fresh 96-state GPU repeat matches every CPU 32 canvas, visible ID and content.
This adds numerical coverage; it is not another 96 independent quality examples.
These checks qualify the stated native implementation/workloads, not all
possible prompts or publisher-HF versus quantized-native probability parity.

## 4. Ordinary performance, with passes fixed

Six balanced condition orders and six known warmed states per condition produce
216 timed replies. Warmup covers each distinct prompt length in the timed set.
Requests use a persistent direct HTTP connection. No build, other model, game,
profiler or test overlaps timing. Worker CPU time uses an identity-checked
Windows process handle and sums all its threads. Total generation and HTTP wall
time are measured separately from the forward/sampling phase columns.

The measured system is Windows with an RTX 5070 Ti, driver 610.88, CUDA 12.8,
Release build for sm_120. Exact model, executable, DLL and source hashes are in
the portable summary. Close-boundary fallback depends on the workload; these
timings do not establish the same speedup on arbitrary prompts.

| Condition | Generation mean (ms) | SD of six round means (ms) | Worker CPU (ms/action) | Accounted output D2H (MB/action) |
| --- | ---: | ---: | ---: | ---: |
| Original CPU 64/32 | 2,367.37 | 3.08 | 18,887.59 | 661.174 |
| CUDA 64/32 | 2,269.32 | 3.15 | 2,269.97 | 44.217 |
| Original CPU 32/32 | 1,974.51 | 3.19 | 15,744.36 | 340.015 |
| Generated CPU 32/32 | 1,972.98 | 6.84 | 15,746.09 | 340.015 |
| CPU observer 32/32 | 1,970.38 | 3.14 | 15,730.90 | 340.015 |
| CUDA 32/32 | 1,901.91 | 2.27 | 1,901.48 | 6.496 |

“CPU” in these labels means confidence sampling on the CPU. Every condition
still runs the model's full 29/29 layers on the GPU.

![Fixed-pass standalone performance](results/dream-optimization-2026-12-04/dream-fixed-pass-performance.svg)

Reducing the canvas alone saves 392.86 ms (16.6%). At 32 positions, moving from
the generated CPU reference to compact CUDA saves 71.07 ms (3.6%). Combined it
saves 465.46 ms (19.7%). Descriptive paired-round 95% t intervals for these
reductions are 388.00-397.71,63.61-78.53 and 462.91-468.01 ms. With only six
rounds and six fixed states, these describe repeated-run variation, not a
population or hard latency bound. Per-action tails remain descriptive.

The callback control differs by only 2.60 ms on average, with an interval crossing
zero(-3.26 to 8.46 ms). There is no demonstrated callback overhead beyond this
run variation. At the same 32-position canvas, CPU work falls 87.9% and accounted
D 2 H 98.1%; combined with the canvas change they fall 89.9% and 99.0%.

These bytes include full-logit fallback and compact prediction records. They are
logical API accounting, not copy-engine time or measured bandwidth. Worker CPU
seconds are not wall seconds or a thread-attribution profile. GPU reduction
runs inside the forward callback, so comparing the old/new sampling column
alone would overstate the gain. Most latency still belongs to the repeated
dense model forwards; enormous byte/CPU reductions need not give an equally
large total-latency reduction.

Coarse NVML context is retained over each server's whole lifetime, including
load/warmup. Its local timestamps do not provide per-request QPC alignment or
per-pass GPU duty/energy. No new Nsight timing is substituted for ordinary data.

## 5. Actual offered-load throughput and the client correction

Each version receives the same offered case ledger:48 APM for 120 seconds,
three alternating paired rounds, a five-second application deadline, one
outstanding request and explicit busy skips. Drain counts toward elapsed time.
Correct/on-time APM requires the frozen action/reason rubric, not HTTP success.

| Paired round | Original completed APM | CUDA 32 completed APM | Original correct/on-time APM | CUDA 32 correct/on-time APM |
| --- | ---: | ---: | ---: | ---: |
| 1 | 24.0 | 24.0 | 21.5 | 21.5 |
| 2 | 24.0 | 24.0 | 21.0 | 21.0 |
| 3 | 24.0 | 24.0 | 20.5 | 20.5 |
| Mean | 24.0 | 24.0 | 21.0 | 21.0 |

Every cell completes 48 of 96 offers, skips 48, has zero deadline misses and
finishes within the 120-second window with no drain. Both implementations
skip every other arrival at this 1.25-second cadence. The 1.90-second service
is faster than 2.37 seconds, but both still need more than one arrival period.
There is **no achieved APM improvement at this offered rate**. Reciprocal
generation time would not be the measured achieved rate. These completed known
case subsets also do not provide another independent quality evaluation.

The initial load batch is preserved separately. Its metadata snapshot ran after
the QPC origin, adding 80.86 ms before first original-model dispatch. That request
took 2,422.09 ms to serve and finished 2,502.96 ms after arrival, just past the next
2.5-second scheduling boundary. The skip phase changed and the final request
required drain. The arithmetic is correct, but this setup confounds an inference
implementation comparison. A frozen amendment moves source/hash and offered-case
planning before the clock, preserves the native game's authoritative origin,
and reruns only load trials. Two fake-clock tests fail before and pass after
the correction, including native-origin preservation. No saved time is subtracted
and neither ordinary timing nor the single blind evaluation is rerun.
The first corrected original-model dispatch is 6.30 ms late rather than 80.86 ms;
that residual dispatch cost remains in the recorded latency. Source metadata,
case ledgers and corrected client hashes are bound to the explicit amendment.

[The preserved/corrected client comparison](results/dream-optimization-2026-12-04/client-origin-comparison.json)
independently confirms identical offered case ledgers and unchanged numerical,
ordinary timing and blind inputs.

## 6. Fresh response quality

| System | EOS and finished structure | Contract complete | Correct action and prescribed reason |
| --- | ---: | ---: | ---: |
| Qwen | 96/96 | 96/96 | 85/96 (88.54%) |
| Dream 64/32 | 96/96 | 96/96 | 84/96 (87.50%) |
| Dream 32/32 CPU and matching GPU repeat | 96/96 | 96/96 | 87/96 (90.63%) |

All input IDs match across systems; every AR reply has `cache_n=0`. The
32-position candidate gains four cases and loses `blind-dodge-002`, a net gain
of three. This is descriptive paired evidence, not a statistically established
general quality improvement. The frozen deployment rule accepts aggregate
non-regression plus 96/96 EOS/structural finish; it is not casewise preservation.

All systems fail the separate 95% point target. Fully formed language therefore
does not resolve incorrect decisions. State pairs are disjoint from development,
but the controlled task/examples were already inspected; this does not measure
general dialogue, gameplay optimality or a new task. These outputs must not be
used to tune another candidate and then described as a fresh test.

![Actual throughput and fresh quality](results/dream-optimization-2026-12-04/dream-fixed-pass-throughput-quality.svg)

## 7. Activation and evidence

The primary configuration is now static 32/reference 32, compact CUDA sampling,
with 4/8/16/32 schedules enabled before requests. Qwen settings, original model
weights and runtime DLLs remain unchanged. The previous active manifest and
settings are archived byte-for-byte; the active private manifest was replaced
atomically only after validation. Actual default serve-context checks cover
omitted/default steps, each enabled budget, rejection of a 64-position request,
and unchanged Qwen output with cold prompt cache. Owned servers close afterward.

Native implementation, ordinary timing and blind evaluation use clean source
`3d6077b`. Corrected paced measurements use `a8b1f1d`; configuration activation
and the serve-context smoke use `1c50f78`. The final study index references the
same numerical/timing/blind directories and replacement `paced-03`, with the
hash-bound predeclared client amendment. The frozen blind set is evaluated once.

Portable evidence is under
[`results/dream-optimization-2026-12-04`](results/dream-optimization-2026-12-04):

- [Full summary and provenance](results/dream-optimization-2026-12-04/dream-optimization.json),
  [ordinary round means](results/dream-optimization-2026-12-04/ordinary-rounds.csv)
  and [blind cases/visible IDs](results/dream-optimization-2026-12-04/blind-cases.json).
- [Independent audit](results/dream-optimization-2026-12-04/independent-audit.json)
  and [activation proof](results/dream-optimization-2026-12-04/activation.json).
- Byte-preserved calibration/development/blind workloads, frozen selection,
  deployment acceptance and client amendment, with a
  [file hash index](results/dream-optimization-2026-12-04/file-index.json).

Repository attributes preserve these artifact bytes across checkouts, including
their original line endings. Python and maintained JSON source use LF for
stable future tool/configuration hashes; archived evidence is exempt.

Recompute aggregates using `dllm/summarize_dream_optimization.py --study STUDY
--audit AUDIT --output-dir NEW_DIRECTORY`; plot the exported JSON using
`dllm/plot_dream_optimization.py --summary SUMMARY --output-dir NEW_DIRECTORY`.
The independent auditor is `dllm/audit_dream_optimization.py`. Private raw logs,
actual logit probes, weights and build artifacts remain outside published Git.
Read [the resumed handoff](HANDOFF_2026-12-04_RESUMED.md) before new experiments.

The auditor rehashes protected runtime/model files, recomputes saved quality,
checks full output parity, actual-logit probes, QPC arithmetic, busy/deadline
ledgers, drain and worker CPU counters. Frozen config/input/selection hashes and
the explicit client-source amendment bind the combined study. Activation binds
arguments to that audited study and pins both status and configuration hashes.

Failures remain visible: builds 01/02 failed; build 03 passed tests but was excluded
for mixed CUDA runtimes; build 04 was superseded by targeted fallback. The early
user-stop left 31 selected production replies and HTTP 409, not a completed gate.
Initial strict/joint budget searches and later selection amendments remain
historical. The corrected load experiment preserves its predecessor.

## 8. What is needed next for the scheduling paper

1. Keep the fixed canvas and pinned implementation for the next baseline. Do not
   reopen position/pass tuning on this evaluated split. Retain the CPU 32 path as
   an ablation if studying the effect of moving sampling onto the GPU.
2. Measure per-pass GPU envelopes and actual pause/checkpoint costs for this
   exact compact service. Existing 64/32 CPU traces are historical. The old GPU
   profiling driver deliberately refuses compact manifests; adapt and qualify
   its instrumentation rather than accidentally profiling the old worker.
3. Collect fresh game-only, Qwen-only, Dream-only and unrestricted co-run
   controls with matched source/settings, foreground/frame coverage through
   drain, counterbalanced repetitions and several offered-demand points. A
   standalone gain does not establish improved game frames.
4. Together design renderer admission using these measurements. Selecting fewer
   passes reduces total action work but does not shorten a full forward or
   enable interruption inside it. A paused 32-pass schedule stopped after eight
   passes is not the qualified eight-pass schedule and may leave masks.
5. Distinguish request-budget selection, cooperative checkpoints and render
   admission in the implementation and evidence. If finer chunks, graph splits,
   early exit or mid-generation adaptation are introduced, requalify outputs,
   control recovery and overhead before comparing scheduling policies.
6. Measure rendering and useful on-time inference jointly at stated response
   quality. GPU sampling removes CPU work but also replaces some CPU-side GPU
   idle gaps with GPU kernels; its game benefit must be measured. Do not assume
   the standalone latency gain predicts frame-tail improvements.
7. Resolve or explicitly scope the unmet 95% quality target. Broader/longer tasks
   need new development data and a newly frozen test, not edits based on these
   blind outputs. A 32-position canvas is not qualified for arbitrary dialogue.
8. Freeze the final policy/quality rubric before a new paper test matrix, with
   new task states/game seeds, repeated controls, demand sweeps and explicit
   negative results. Manual controls and unrestricted contention remain distinct
   from a renderer-controlled scheduling result. No new scheduler exists yet.
