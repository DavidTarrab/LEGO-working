# Dream computation reduction and independent pass budgets

Dream can omit model calls whose predictions the sampler never uses. With the
existing fixed 32-position canvas and 32 scheduled passes, the qualified policy
executes 31 full forwards. In six balanced standalone rounds, mean generation
time falls from **1,916.10 to 1,855.21 ms (3.18%)**. All 168 previously saved
32-position outputs match exactly. The canvas remains 32; scheduled pass count
remains a future scheduling input, with 32 as the reference default.

The portable [summary](results/dream-compute-2026-12-05/dream-compute.json),
[rounds](results/dream-compute-2026-12-05/rounds.csv),
[output evidence](results/dream-compute-2026-12-05/regression-cases.json) and
[independent audit](results/dream-compute-2026-12-05/independent-audit.json)
support these findings. This establishes standalone computation/timing evidence.
It adds no achieved APM, game-frame improvement, finer GPU preemption or admission
controlled by the renderer. The separate 95% quality target remains unmet.
Known evaluation states were reused only for numerical regression.

## What changes and why it is correct

The old implementation required passes to be no greater than positions. That
was a shared helper restriction rather than a requirement of Dream's publisher
schedule. Dream now validates positive integer positions and passes independently,
each bounded at 2,048. The static-canvas server still rejects attempts to change
positions per request and accepts only explicitly enabled pass budgets. Legacy
LLaDA validation and protected original native reference files are unchanged.

Dream's float32 transfer schedule determines how many masked positions become
committed at each scheduled step. Some steps transfer zero positions. Previously
the worker still ran a complete forward and computed unused predictions.
`forward_policy: skip-no-transfer` omits that forward while retaining the original
transfer schedule, logical step and control checkpoint. The default 32/32 schedule
has one such step, index 0. No timestep input or cross-step KV cache carries that
unused prediction into later forwards in this deterministic native implementation.
The next useful step recomputes the complete context. This argument does not
extend automatically to stochastic/stateful generators, remasking algorithms or
hooks that observe every step.

First-step logit probes observe step 0, so they retain its forward: ordinary
32/32 requests execute 31 calls, while these diagnostic requests execute 32.
The worker reports executed, skipped and diagnostic forced step indices.
`steps_requested` means scheduled passes; `executed_forwards` means synchronized
model calls. Per-step timing arrays retain the scheduled length and record zero
forward/sampling/readback work for skipped steps. Profiling/admission consumers
must distinguish these quantities.

No pass count was selected for speed. Qualified 4/8/16/32 budgets are chosen
before requests on the same 32-position server and execute 4/8/16/31 forwards.
A shorter complete schedule differs from stopping a partial 32-pass request.
A stopped request remains an aborted action.

## Correctness before timing

The isolated worker uses the same original primary CUDA DLLs, Q4_K_M weights,
all 29/29 CUDA layers, attention, graph environment and numerical sampler as the
preceding compact implementation. New worker SHA256:
`8f9bd49e3e0a664f3ddacbb7f5120382b9a8b93e9ce26299a3813df0afd437f5`;
old worker: `b036cd20c64a4ca17dc8c9ae8cf802e80da073af8810d87b74f4e95c9935f255`.
Build source is `1a06d35`; complete measurement helpers use clean
`386e31188eeb5b01864165ee6c1b17a1f8818d65`. The old implementation uses clean
`441377df1fd04e69428744caff35bf1df742c9d2`. Runtime/model/source hashes are
independently rechecked, including physical file bytes and line endings.

The successful qualification contains 384 retained response rows:

| Check | Responses | Actual forwards | Result |
| --- | ---: | ---: | --- |
| CPU preserve, 32/32 | 18 calibration | 32 | Saved canvases/IDs/content match |
| CUDA every-forward verification, 32/32 | 72 calibration/development | 31 | Exact outputs; max confidence error 5.20e-13 |
| CUDA production, 32/32 | 168 known states | 31 | Every saved canvas/visible ID/content matches |
| Mixed 4/8/16/32 budgets, fixed 32 | 72 | 4/8/16/31 | Existing per-budget CPU references match |
| CPU preserve, 24/32 diagnostic | 18 calibration | 32 | New retained short-canvas reference |
| CUDA verified, 24/32 diagnostic | 18 calibration | 23 | Short-canvas reference matches |
| CUDA production, 24/32 diagnostic | 18 calibration | 23 | Short-canvas reference matches |

Three actual first-forward raw-logit probes pass independent Torch FP64 sampling
checks, retaining their extra diagnostic forward. Fixed32, mixed32 and diagnostic24
controls pause after a real completed forward, verify held progress, resume to
identical output, stop while paused with HTTP409 and recover to identical output.
Omitted defaults, static-position rejection and invalid budgets pass. This proves
cooperative correctness rather than renderer admission or a hard execution bound.

CPU tests include 1,005 confidence-guard fixtures, 13 schedule/bounds fixtures
and six work-policy fixtures. Actual CUDA reduction tests cover 12 rows and 16
invalid inputs, with maximum unit-probe confidence error 1.11e-16. Portable
checks pass 91 Python tests, 29 JavaScript tests, two trace tests, 24 PowerShell
parses, publication scanning and diff checks.

## Ordinary timing

RTX 5070 Ti, driver 610.88; eight CPU threads; context/batch 512; flash attention
and CUDA graphs enabled; the same 32 positions and 32 scheduled passes in every
cell. All six permutations of three conditions form six balanced rounds. Each
cell serves the same six known calibration states, with order rotated by round,
retained warmups per prompt length, persistent direct HTTP and actual worker CPU
accounting. There are 18 cells and 108 measured replies, 36 per condition. No
builds, tests, profilers, game or other model job overlap the timing chain.

| Condition | Actual forwards | Generation mean / SD ms | Generation p95 / max ms | HTTP mean ms | Worker CPU mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous worker | 32 | 1,916.10 / 16.29 | 1,947.04 / 1,965.82 | 1,917.71 | 1,916.67 |
| New worker, preserve | 32 | 1,912.82 / 16.83 | 1,949.13 / 1,955.34 | 1,914.41 | 1,911.46 |
| New worker, omit unused forward | 31 | 1,855.21 / 17.62 | 1,895.71 / 1,897.23 | 1,856.79 | 1,855.90 |

The preserve control separates bookkeeping/source changes from actual work
elision. Relative to that control, elision saves 57.61 ms, **3.01%**, with paired
round reductions 55.24–64.18 ms. The descriptive paired six-round t interval is
54.09–61.14 ms. Relative to the preceding worker, the saving is 60.90 ms,
**3.18%**, with interval 53.77–68.02 ms. The bookkeeping contrast is 3.28 ms with
interval −2.11–8.67 ms, consistent with small run variation. These intervals
describe six rounds, rather than 108 independent trials or final-paper tails.

Round-mean generation SDs are 5.76 / 3.27 / 3.34 ms, respectively. Table SD and
nearest-rank p95 describe 36 individual actions per condition. Every maximum is
retained; no slow action was excluded. Worker CPU time sums threads and differs
from CPU utilization, GPU activity time and host wall time. QPC arithmetic is
audited. NVML provides local server-lifetime context, not request-aligned GPU
utilization or kernel attribution.

![Balanced ordinary computation measurements](results/dream-compute-2026-12-05/dream-compute-reduction.svg)

## Why 24 positions remains a diagnostic

Independent limits permit 24 positions with 32 scheduled passes. Its schedule
contains nine zero-update steps, so elision executes 23 forwards instead of 32:
a 28.125% call-count reduction. This is a work-ledger result, not a measured
28.125% latency improvement; ordinary 24-position timing was outside the scope.

All 18 calibration responses finish, but only 15 choose the correct action;
the unchanged 32-position configuration gets 16 right on the same states.
CPU/CUDA produce exactly the same 24-position results. Canvas context affects
decisions even when visible replies fit. **Keep 32 positions.** No 24-position
outputs were evaluated on the inspected 96-state test split. Future canvas
selection needs a declared development procedure and new blind data.

At 32 positions, the 168-state regression has 168 complete/150 correct responses.
That combines existing calibration/development/test states, rather than providing
an independent quality estimate. Historical held-out counts remain Dream 87/96,
Qwen 85/96; both still miss the separate 95% target.

## Activation, reproduction and failures

The primary settings add only the qualified forward policy and its description.
Positions 32, reference passes 32, enabled 4/8/16/32 budgets, weights, precision,
runtime DLLs, attention and Qwen settings are retained. The manifest binds the
new executable and successful numerical/mixed-budget/execution-policy gates.
[Atomic activation](results/dream-compute-2026-12-05/activation.json) succeeds,
and [actual default serve smoke](results/dream-compute-2026-12-05/serve-smoke-status.json)
passes five Dream requests and one Qwen request. Dream defaults/explicit budgets
match stored CPU references; static-position changes are rejected. The
[additional work audit](results/dream-compute-2026-12-05/serve-work-audit.json)
checks active policy and counts 31/4/8/16/31 for omitted/4/8/16/32 requests. Qwen
IDs/content remain unchanged, with zero prompt-cache reuse. Owned servers close.
The smoke uses the preceding study's unchanged per-budget references; its
selection hash is historical provenance, not a new selection or timing claim.

Raw records: `runs/dream-compute-20261205`; `plan-01.json` and `protocol-01.md`
precede measurements. `build-01` and `study-03` succeed. Final study index:
`study-03/completed-study.json`; audit: `study-03/independent-audit-02.json`;
exports: `study-03/portable-02`. Old manifests/settings/binaries and failures are
retained. All tools require new output targets.

Public entrypoints under `dllm/` are `run_dream_compute_study.py`,
`validate_dream_compute.py`, `measure_dream_compute_cell.py`,
`audit_dream_compute.py`, `summarize_dream_compute.py`, `plot_dream_compute.py`
and `activate_dream_compute.py`. New entrypoints insert the intended source root
before project imports. The workspace embedded Python pins a project path and
otherwise imports the wrong checkout; timed children assert module origins.

For historical audit after integration, pass `--source-root CURRENT_CHECKOUT
--baseline-source-override FROZEN_441_CHECKOUT --study INDEX --output NEW_JSON`.
The frozen private source is `local/reproduction/dream-v2-441377d`; its measured
Python/builder/native bytes were copied before integration to preserve recorded
hashes. Eight unchanged maintained Python files differed only in physical line
endings after integration; they were aligned to measured LF bytes, with no Git
content change. A maintained-root replay (`independent-audit-03.json`) reproduces
audit02 byte for byte. Use the archived manifest rather than today's pointer.
Exporter and plotter accept the audited study/portable summary, respectively.

Startup attempt01 imported maintained modules because of the pinned Python path
and failed before inference. Attempt02 was rejected for dirty experimental source
before model work. Both logs remain preserved. Attempt03 binds the intended
clean source and passes the entire chain. The first final smoke omitted the
process-local environment helper and failed during tokenizer preparation before
model launch. Fresh smoke02 uses the workspace cache helper and passes. All
[failure records](results/dream-compute-2026-12-05/failures.json) are retained;
failed starts supply no timing evidence.

## Remaining computation and scheduling work

The saving is modest because 32/32 has only one unused step. More scheduled
passes than positions can create more empty steps, but inserting empty work is
not a quality improvement. Keep scheduled-pass labels and actual forwards separate.

The largest remaining exact-compute candidate is selective vocabulary projection.
The graph still computes vocabulary logits for prompt and committed positions,
while sampling uses only aligned masked-position rows. Gathering the required
hidden rows before the output matrix could reduce work. That needs a separate
graph change, row-alignment/logit/output qualification, graph replay checks and
balanced timing; no speedup is claimed here. Full bidirectional transformer work
over the context remains necessary for the current algorithm. Stale activation/KV
reuse or early-EOS termination would be approximate changes needing quality checks.

Profile this actual 31-forward service and its per-forward GPU envelopes first.
Refresh unrestricted game-only/model-only/co-run controls, preserving foreground
and QPC coverage through drain. Then discuss renderer admission with the user.
Fewer forwards do not make the remaining whole forwards fit a 16.67 ms frame gap.
Fine-grained admission/chunk boundaries and overhead remain separate work. The
old compact profiler path deliberately rejects this manifest; qualify an adapted
path before new profiles. Game captures still need elevation and foreground help.
