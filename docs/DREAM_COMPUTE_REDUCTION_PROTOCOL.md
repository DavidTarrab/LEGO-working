# Dream computation reduction, 5 December 2026

The user asks to reduce computation as well as remove the artificial relation
between Dream's position and pass counts. Preserve the current active baseline
while implementing and qualifying the change in an isolated checkout.

## Fixed scope

Keep the selected canvas at32 and the reference schedule at32 passes. Do not
search for an optimal pass count. Add an explicit execution policy that omits a
model forward only when that step transfers zero positions and its predictions
are not observed. Keep every transfer count, logical step, control checkpoint,
and final canvas unchanged. First-step logit probes explicitly retain that
diagnostic forward. Record actual forward indices/counts and skipped indices;
never report scheduled passes as executed model calls.

Dream has no timestep input or cross-step KV reuse in this native graph. A
zero-transfer step does not consume predictions or change the canvas. The next
nonzero step computes a fresh full forward. The qualification establishes the
scope of this reduction for the deterministic native backend; it does not apply
to an arbitrary stochastic/stateful model or user-provided generation hook.

Separate Dream's bounded positive position/pass checks, preserving the legacy
LLaDA and original native sources. The publisher's float32 transfer schedule
supports more passes than positions. A24-position/32-pass calibration cell is
an interface/computation diagnostic, not a new quality-selected canvas. Keep
the old96-state evaluation for numerical regression at the unchanged32 canvas;
do not evaluate new canvases on it or describe repeats as fresh quality data.

No selective output projection, approximate caching, early termination, changed
precision, altered attention, new scheduler or game benefit is claimed here.

## Correctness gates before timing

1. Portable independent bounds, schedule fixtures, zero-step work ledger,
   diagnostic probe override and invalid-policy tests.
2. Compile an isolated executable against exactly the current primary DLLs.
   Keep the existing CUDA reduction/guard unit tests.
3. At32/32, check preserve CPU output against saved reference cases, actual
   GPU-logit verification on calibration/development, and production elision
   output against all168 saved calibration/development/previous-evaluation
   canvases. Verify visible IDs/content and quality stay unchanged.
4. Exercise4/8/16/32 mixed requests on one static32 server against the existing
   per-budget CPU references. Verify actual forward counts, zero-update indices,
   static-position rejection, pause after a real completed forward, held progress,
   resume equivalence, stop while paused and recovery.
5. For24 positions/32 passes, preserve and elide modes must match a newly
   retained CPU reference and independent publisher schedule. Record its
   calibration quality; do not select a replacement canvas from this diagnostic.

## Ordinary timings and activation

Use six balanced permutations of three conditions: current worker/current
policy, new worker/preserve, new worker/elide. Keep32 positions and32 scheduled
passes in every cell, six known calibration states, retained warmups per input
length, persistent direct HTTP, actual worker CPU accounting, complete response
IDs/work ledgers and owned NVML context. No build/test/analysis/profiler/model
overlap. Record individual round means and uncertainty over rounds. This is
generation/HTTP timing, not achieved APM, GPU activity time or game evidence.

Independently audit saved outputs, schedule/work counts, QPC, runtime/model/DLL
hashes and controls. Activate only after complete gates and timing, retaining
the original active manifest/settings and binary. If elision fails numerical or
control gates, retain the previous baseline and all failure records. Final
activation must bind both compute and adjustable-budget qualification hashes.
Actual default Dream/Qwen serve-context smoke follows activation. Reuse known
quality only as unchanged-output evidence; the separate95% paper target remains
unmet unless a new independently frozen evaluation establishes otherwise.
