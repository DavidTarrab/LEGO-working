# Backend pilot and capture validation: 1 December 2026

The optional routing backend remains output-equivalent on the tested NF4 model,
and its synchronization reduction is measurable. The first native negative test
also exposed a foreground-gate bug before another performance capture was used.
That defect is corrected in a new schema-3 package. A controlled AR/diffusion
game-scheduling comparison is still outstanding.

## Same-residency backend pilot

Clean source `cde3795a4fdb90ce2a3315225acf42bbc6dd4ba3` ran four paired
repetitions at each of 4, 8 and 16 denoising steps, with 16 output canvas positions
and the fixed fighter prompt. Both variants shared the same loaded weights and
were invoked sequentially. Backend order and step-budget order alternate between
repetitions. Every one of the 24 recorded outputs matched its eager reference
canvas. The nine independent publisher comparisons and manual control checks
from the preceding validation remain successful.

| Steps | Eager mean (range), ms | Routing-plan mean (range), ms |
| --- | --- | --- |
| 4 | 2,378.23 (1,989.61–3,468.29) | 1,900.20 (1,585.91–2,822.65) |
| 8 | 5,021.77 (3,978.42–6,821.66) | 4,246.99 (3,196.52–5,536.54) |
| 16 | 10,842.37 (8,852.15–13,581.29) | 8,705.46 (6,709.36–11,363.86) |

The candidate means are lower, but variability is large. One paired 16-step
comparison reverses direction. Continuous host-load, clock and power measurements
were not collected; do not attribute all variation to the backend or report a
stable speedup, confidence interval, request p99, or general architecture result.
This single-process, single-prompt pilot is narrower than the paper protocol.
All individual samples and paired ratios are retained in the
[portable JSON](results/backend_comparison_2026-12-01.json).

![Individual requests and per-condition means](results/backend_comparison_2026-12-01.png)

The plot shows all four observations per backend/condition, with lines connecting
means. It does not show confidence intervals. A standalone
[SVG](results/backend_comparison_2026-12-01.svg) is available for export.
Reproduce these exports with `dllm/summarize_backend_comparison.py`; it refuses
failed, dirty, missing, duplicate, incorrectly labeled or non-equivalent samples.

## Mechanism evidence and scheduling implication

Separate profiler runs at the same clean source preserved output IDs. For one
denoising pass, `cudaStreamSynchronize` calls fell from 1,027 to 35 and
`cudaLaunchKernel` API calls from 15,386 to 10,234. Dynamic GPU `nonzero` calls
fell from 1,024 to zero. These counts support the intended routing mechanism:
the candidate discovers a complete route plan on the CPU, uploads packed indices,
and preserves ascending expert accumulation. It also skips empty expert groups.
Weights, selected experts and the sampling rule remain unchanged.

These are instrumented mechanism diagnostics, not benchmark requests. The
candidate's mean/max instrumented layer stream spans were 36.48/41.94 ms, and
MoE spans were 34.51/38.68 ms. Stream spans include CPU submission stalls and
nested spans cannot be summed as independent compute durations. Even these
observed layer spans are too coarse to assume admission into ordinary 60 FPS
gaps. Whole denoising passes are much longer. Bounded execution must split below
the MoE block, measure its own synchronization/checkpoint overhead, and prove
that pause acknowledgement follows completion of the worker's submitted CUDA
work. Existing manual controls acknowledge whole-step boundaries only.

The test uses RTX 5070 Ti, driver 610.88, CUDA runtime 12.8, torch 2.7.1+cu128,
bitsandbytes 0.48.2 and the pinned NF4/BF16-compute LLaDA-MoE checkpoint. Both
variants use the same quantized weights. It is not a BF16 quality comparison.
The malformed four-step `Iodge` output persists, as expected from equivalence.
Neither lower latency nor exact IDs establish useful game-action quality.

## Foreground-gate defect and correction

`focus-package-validation-01` minimized the schema-2 game while observing its
window independently. The game nevertheless published a measurement. UE4's
foreground helper compares the foreground process ID and does not reject a
minimized window; Windows sometimes retained that foreground handle. The
independent observation log recorded foreground/minimized both true. The failed
directory and original `EB6C19...` package are preserved.

The corrected Windows predicate requires a non-null, visible, non-minimized
foreground window owned by the game process. This predicate is used both during
the two-second lead-in and for focus-loss observations during measurement.
Render schema 3 additionally declares `focus_visibility_checked: true`.
Strict HTTP clients and auditors reject schema-2 and legacy packages.

The first corrected negative run, `focus-package-validation-02`, did time out
without creating a measurement. Its test harness incorrectly required a different
foreground handle as well as minimization, and rejected that valid negative
outcome. The harness was corrected to accept either background or minimization;
the failed test directory is retained separately from the real schema-2 defect.

The final package is
`local/packaged-lego-dllm-20261201-focus-v3/WindowsNoEditor/DialogueDemo/Binaries/Win64/DialogueDemo.exe`,
SHA-256 `67044EC7EBC4D9CFF82AE5D7FCB0D15708ADF4D41C377A0BE0FD1429703D5963`.
Native execution-check outcomes and external orchestration results follow below.

Three live native checks passed in `focus-package-validation-04`: a foreground
window completed its schema-3 measurement without focus loss; deliberate
minimization was recorded during measurement; and a minimized startup timed out
without publishing a measurement. The actual observation logs also passed the
fixed-window auditor's positive/negative classification. Strict-client rejection
was then checked against retained real schema-2 and legacy measurement records.
Those two compatibility checks are protocol replays, not two additional newly
launched native game tests. The combined evidence is `focus-validation-bundle-01`.

Additional failures remain preserved. Run 03 timed out while Windows blocked this
background session from activating the positive-test window; it correctly
produced no measurement. The successful positive check used user foreground
assistance. Run 04's later compatibility stage hit a transient Windows file-sharing
conflict while polling a file UE was writing. The HTTP client now retries those
conflicts within its existing bounded wait, with a regression check. The three
already successful native cases were preserved; the compatibility protocol was
checked from retained real records instead of relaunching those successful cases.

## Real-model external runner checks

At clean source `b915af6`, `external-v3-smoke-01` ran the optional diffusion
candidate and native AR server sequentially, each with its own model-only control
and corrected 1920×1080 game package. Both completed all three offered arrivals
in a seven-second arrival window at a requested 20 APM, without skips or
completed-request deadline misses. The diffusion measurement included 0.628389
seconds of in-flight drain. The game covered the complete client QPC intervals.

Each standalone control counted one client warmup. Each concurrent run counted
one completed external warmup and zero client warmups; the effective totals both
equal one. All compared settings matched, including backend identity. Both fixed
lead-in/measurement focus audits were eligible, with no native focus-loss events
through inference drain. The finite window offered three arrivals, so its
completed-per-minute rate should not be confused with a steady-state 20 APM rate.

These runs used `SkipPresentMon` and are explicitly ineligible for frame
comparison. They establish actual orchestration, warmup provenance, eligibility
labels and drain handling. They do not establish FPS, semantic action quality,
latency tails or game-controlled scheduling. Selected outputs and validation
metadata are in the
[portable validation record](results/focus_and_external_validation_2026-12-01.json).

The AR server's health response omits model identity. For the next capture batch,
the owned server-launch record now hashes the actual GGUF bytes before any timed
control or game run, in addition to the executable hash and arguments. Do not
interpret null AR model fields in the short smoke's health/config record as an
independently established model identity.

The local Administrator helper now selects the schema-3 package, checks its hash
against the successful native record, selects a matching clean CUDA validation
for the requested backend, and refuses overlapping game/build/server work. Its
preflight passed for both backends. Default capture remains publisher-eager; the
optional routing backend is explicitly selectable. Fresh Administrator ETW
captures remain pending. Keep each game window active through lead-in and
measurement, and retain any excluded run instead of trimming it.

## Remaining work toward the paper

1. Obtain eligible unrestricted ETW game/model/both captures with the corrected
   package, identical effective warmups, backend identity and full drain coverage.
   The old excluded captures must stay excluded. Debug runs without PresentMon
   establish orchestration only and supply no FPS result.
2. Instrument synchronized expert or expert-group chunks. Validate exact outputs,
   pause/stop/recovery, overhead, retained activations and worst observed chunk
   spans before implementing fine-grained renderer admission.
3. Implement sequenced native admission, cancellation and process-death handling;
   test worker and renderer failure paths, then compare checkpointed unrestricted
   execution with the same backend/checkpoints under each admission policy.
4. Freeze a multi-state task set and acceptance rubric, evaluate every response,
   and report quality-qualified on-time completions over all offered arrivals.
   Treat prompt length, canvas budget, precision and layer-skipping as explicit
   quality/latency factors.
5. Collect longer counterbalanced repetitions, repeated controls, heavier
   deterministic scenes, offered-load sweeps and sufficient samples for tails.
   Keep AR and diffusion sequential on the same GPU and describe their different
   models/backends/quantization as system-comparison confounders.
