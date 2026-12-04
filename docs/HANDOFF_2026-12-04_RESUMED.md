# Handoff: static Dream canvas and compact GPU predictions

This supersedes the early 4 December stop checkpoint. The user resumed and
clarified that **positions stay static and passes are a scheduling knob**. Do
not resume the historical joint position/pass optimization or treat 16 passes
as the new fixed default. Do not launch the old 64/32 UAC/game campaign.

## Current checkpoint

The compiled implementation and completed first measurement chain use clean
source `3d6077b`. Build 05 is the isolated `lego-dream-optimized` executable,
linked against unchanged original primary DLLs. Native reference files, weights
and AR settings are unchanged. The active primary configuration is still 64/32
with CPU predictions while the final corrected load trial is prepared.

The static candidate is **32 positions, 32 passes as reference/default**, with
4/8/16/32 pass schedules selected between requests on one fixed-canvas server.
This is an interface for later scheduling, not renderer admission or a schedule
change during generation.

Shared raw root: `runs/dream-optimization-20261203`. Important records:

- `position-selection-02.json`, `selected-numerics-02.json`: frozen candidate,
  reference pass count, enabled schedules and numerical implementation.
- `compact-build-05`: successful real CUDA tests (12 rows, 16 invalid inputs),
  1,005 conditional confidence-guard fixtures and eight schedule fixtures.
- `qualification64-02`: all four modes match all 18 saved CPU references.
- `qualification-selected-02`: all four modes match all 72 calibration/development
  CPU references. Maximum actual confidence error is about 5.2e-13.
- `qualification-steps-02`: 72 full-GPU-verification and 72 production mixed-pass
  requests match their respective CPU references; default/invalid requests,
  pause/resume, stop while paused and recovery pass.
- `timing-02`: complete six-round/six-condition matrix, 216 timed responses.
  Generation means: original64/32 2,367.37 ms, CPU32/32 1,974.51 ms, generated
  CPU32/32 1,972.98 ms, CUDA32/32 1,901.91 ms. Combined CPU work falls from
  18.888 to 1.901 CPU-seconds/request; accounted output D2H from 661.174 to
  6.496 MB/request. These are standalone results, with passes held at 32.
- `blind-02`: the one fresh 96-state evaluation is complete. Qwen85, Dream64/32
  84 and Dream32/32 87 correct; all96 replies reach EOS and finish the prescribed
  structure/contract. GPU32 matches CPU32 on all96 canvases/visible IDs/content.
  The candidate gains four and loses one reference-correct blind case. All
  systems fail the separate 95% point target. **Do not retune on this split.**
- `completed-study-02.json`, `independent-audit-02.json`, `portable-evidence-02`:
  the first chain, independent re-audit and portable export all completed.

## Measurement correction in progress

The first `paced-02` load batch also completed, but revealed a client issue:
source/Git metadata hashing ran after the arrival QPC origin. About80ms initial
dispatch delay pushed the first original-model request just beyond a 2.5-second
arrival boundary and changed its later skipped-case phase. Saved QPC arithmetic
is correct; this is a setup confound, not a model or numerical failure.

`client-origin-amendment-01.json` freezes the correction and replacement design.
Move source snapshot and offered-case planning before the origin, retain the
authoritative native game QPC, and repeat only the same three paired120s/48APM
load trials. Keep all original raw records, ordinary timing and blind results.
Do not subtract time from old records or query the blind set again.

The source correction and regression tests are being committed before the new
`paced-03` batch. The two origin regressions fail against the original code and
pass after the fix. An expanded auditor binds source, input, worker, selection
and numerical-gate hashes, and requires an explicit hash-bound amendment when
combining original timing/blind with the corrected client's source revision.

Private prepared runner: `local/run-dream-corrected-paced-20261204.ps1`. It
sequentially produces `paced-03`, `completed-study-03.json`,
`independent-audit-03.json`, and `portable-evidence-03`. It must run from clean
committed source with no tests, builds, other models or profilers overlapping.
Use durable status `corrected-paced-chain-status-03.json`; preserve any failure
and choose fresh output paths if a stage must be corrected.

## Completion order

1. Finish portable checks, commit the corrected source, then launch the prepared
   corrected load runner. Private live notes record the exact running process.
2. After its independent audit, inspect final portable evidence and plots. Keep
   initial load observations as a disclosed method amendment, not primary APM.
3. Update public primary settings to fixed32/reference32/CUDA predictions with
   enabled4/8/16/32 schedules, commit clean, then run `activate_dream_compact.py`
   against final study03/audit03. It must enforce all frozen numerical and
   deployment rules. Preserve the archived original manifest/settings.
4. Atomically replace the private active manifest only after validation, retain
   the old bytes, and run actual default primary serve-context smoke for Dream
   and unchanged Qwen. The private smoke draft checks omitted/default steps,
   all enabled budgets, fixed-position rejection, and unchanged cold-cache AR.
5. Publish the detailed report, portable JSON/CSV/figures and updated protocol,
   log and handoff. Run relevant checks, commit and push the implementation
   branch. The outer checkout must remain untouched.

The confidence guard is conditional, not a universal probability error proof.
Full-model verification is scoped to retained workloads. NVML context uses local
timestamps over server lifetimes, not per-request QPC GPU activity attribution.
CPU time sums worker threads; host forward/reduction timings are not pure GPU
times. Actual achieved APM must come from the offered ledger and drain, never
reciprocal generation time. No new game improvement or renderer scheduler has
been demonstrated. Fresh game controls and new per-pass profiling are next.

The early stop and failed builds remain preserved; its31 selected production
responses and HTTP409 are intentional user cancellation, not a completed gate.
Private live context: `local/dream-optimization-live-20261203.md` (read its tail).
