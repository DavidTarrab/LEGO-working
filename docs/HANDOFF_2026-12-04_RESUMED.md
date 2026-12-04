# Handoff: Dream static-canvas baseline activated

The 4 December continuation is complete. The user clarified that positions must
stay static and passes will be a scheduling knob. **The primary baseline now
uses 32 fixed positions, compact CUDA predictions, and 32 passes as a reference
default. Qualified 4/8/16/32-pass schedules can be selected before requests.**
Do not resume the historical joint budget search, adopt 16 as an optimized fixed
default, reuse the evaluated blind split for tuning, or launch the old 64/32
CPU UAC/game continuation. No new renderer scheduler exists.

The maintained checkout is the publication checkout described in `AGENTS.md`,
branch `implementation/dllm-correctness`. Preserve the unrelated outer checkout.
The [detailed report](DREAM_STATIC_CANVAS_RESULTS_2026-12-04.md) and
[portable evidence](results/dream-optimization-2026-12-04/dream-optimization.json)
give the results, source/configuration hashes and limitations.

## Completed implementation and measurements

- Build 05 is the isolated `lego-dream-optimized` executable, using unchanged
  original primary DLLs, native reference files and weights. Shared CUDA runtime
  only. Native implementation and original numerical/timing/blind stages use
  clean source `3d6077b`; the corrected load client uses `a8b1f1d`; activation
  and actual default serve-context smoke use `1c50f78`.
- Real CUDA tests cover 12 rows and 16 invalid inputs. The CPU guard suite has
  1,005 fixtures plus eight schedule fixtures. GPU FP64 confidence uses a
  conditional 1e-8 error guard with 2e-8 boundary trigger and targeted CPU fallback.
  This is scoped numerical qualification, not universal probability parity.
- All four sampler/control modes match 18 original 64/32 and 72 candidate 32/32
  calibration/development reference canvases, visible IDs and content. Mixed
  4/8/16/32 passes match 144 requests on one fixed-canvas server and pass default,
  invalid-request, pause/hold/resume, stop-while-paused and recovery checks.
- Six balanced ordinary rounds complete 216 timed replies. At unchanged 32
  passes, generation falls 2,367.37 to 1,901.91 ms (19.7%); total worker CPU work
  18.888 to 1.901 CPU-seconds (89.9%); accounted output D 2 H 661.174 to 6.496 MB
  (99.0%). Canvas-only saves 16.6%, sampler-only 3.6%. CPU time sums threads;
  logical copy accounting is not profiler bandwidth or GPU copy duration.
- A single fresh 96-state evaluation finishes all 96 replies for every system.
  Correct counts: Qwen 85, Dream 64/32 84, Dream 32/32 87. Candidate gains four
  and loses `blind-dodge-002`. CUDA 32 matches CPU 32 on all 96 canvases/visible
  IDs/content; this repeat adds numerical coverage, not independent quality
  examples. Shared prompt IDs match; every AR request has zero prompt-cache
  reuse. **All systems fail the separate 95% point quality target.**
- Corrected actual load measurements: three paired 120 s trials at 48 offeredAPM
  and five-second deadline. Every cell completes 48 of 96 offers, skips 48, has
  zero deadline misses and no drain:24 completedAPM for both systems. Useful
  on-timeAPM is 21.5/21.0/20.5 per round, mean 21.0 for both. Shorter service
  does not raise APM at this arrival cadence; do not substitute reciprocal time.
- Independent raw-row/logit/QPC/CPU/ledger/hash audits pass. The new primary
  manifest was validated, atomically replaced with the old bytes backed up, and
  exercised through actual Dream/Qwen serve contexts. Omitted/default and
  enabled pass budgets, static-position rejection, unchanged AR IDs and cold
  prompt cache pass. Owned model servers close afterward.

## Exact private records and reproduction

Shared raw root: `runs/dream-optimization-20261203`; dependencies/storage remain
under shared `local/`. Set `LEGO_STORAGE_ROOT` before environment helpers.

- `position-selection-02.json`, `selected-numerics-02.json` freeze 32 positions,
  reference 32 passes and numerical implementation before blind access.
- `compact-build-05`, `qualification64-02`, `qualification-selected-02`,
  `qualification-steps-02`, `timing-02`, `blind-02` are complete.
- `completed-study-03.json` is the **final** index: same original gates/timing/
  blind, replacement `paced-03`, explicit `client-origin-amendment-01.json` SHA.
  `independent-audit-03.json`, `portable-evidence-03` and
  `corrected-paced-chain-status-03.json` all succeed.
- `activation-03.json`, `primary-qualification-03`, `primary-serve-smoke-03`
  record actual activation and serve checks. Private active pointer remains
  `local/models/primary-pair.json`; candidate manifest is
  `local/models/primary-pair-static-20261204-01.json`. Its previous active bytes
  are `primary-pair.before-static-20261204-01.json` in that model directory.
- `reference-primary-manifest.json` and `reference-primary-settings.json` retain
  the original 64/32 CPU service. Historical re-audits must pass the archived
  manifest instead of reading the changed active pointer.
- `client-origin-comparison-03.json` verifies identical offered-case ledgers
  before/after the client correction; all other study inputs are unchanged.

The first `paced-02` batch correctly counted QPC/arrivals but collected source
metadata after its origin. About 80 ms initial dispatch setup could change its
skip phase. It is preserved, not adjusted or silently called failed. Source
snapshot and offered-case planning now precede the origin; the native game's
authoritative origin is unchanged. Two fake-clock tests fail before and pass
after this fix. Only load measurements repeated; blind selection did not reopen.
The expanded auditor binds all frozen inputs and requires the hash-bound source
amendment when combining original and corrected stages.

Portable source/data tools:

- `dllm/audit_dream_optimization.py --study STUDY --output NEW_JSON`
- `dllm/summarize_dream_optimization.py --study STUDY --audit AUDIT --output-dir NEW_DIR`
- `dllm/plot_dream_optimization.py --summary SUMMARY --output-dir NEW_DIR`
- `dllm/audit_dream_client_origin.py --previous-study OLD --study NEW --output NEW_JSON`
- `dllm/smoke_dream_static_primary.py --source CHECKOUT --manifest MANIFEST --study STUDY --output-dir NEW_DIR`

Do not overwrite output directories. Raw logit probes, machine paths, weights,
build products and licensed game assets stay out of published Git. Public
evidence includes byte-preserved synthetic workloads and a file hash index.

## Next work, in order

1. Keep positions 32 and the pinned numerical implementation. Pass count is a
   future policy input, not a new fixed-pass search. An eight-pass request is a
   complete eight-pass schedule; stopping an existing 32-pass run after eight
   passes is different and may leave masks. Incomplete or wrong replies must
   remain excluded from useful throughput.
2. Adapt and qualify profiling for this actual compact service. The old
   `profile_primary_gpu.py` deliberately refuses compact manifests; do not
   silently use its old 64/32 CPU diagnostic worker. Measure per-pass GPU
   envelopes and pause/checkpoint cost separately from ordinary timing. Coarse
   NVML uses local timestamps across server lifetimes, not request QPC alignment.
3. Prepare fresh game-only, Qwen-only, Dream-only and unrestricted co-run
   baselines, matched to the new settings/client. Consider a CPU 32 sampler
   ablation because GPU sampling removes CPU-side GPU-idle gaps. Preserve frame
   and focus gates, aligned drain coverage and whole-round failures. At least
   three counterbalanced repetitions and demand sweeps are still needed.
4. Ask for fresh physical readiness only when the new game batch is concrete
   and validated. Windows UAC and foreground restrictions still require the
   user's help; stale Ready replies do not authorize assuming continued focus.
5. Discuss admission policy with the user using those measurements, then
   implement and test it. Request pass budgets, manual cooperative pausing and
   admission driven by the renderer are distinct milestones. Fewer passes
   reduce total work without shortening a full forward or adding finer preemption.
6. Keep the unmet 95% quality target explicit. These are short prescribed
   replies, not arbitrary dialogue/gameplay quality. Any further task/prompt/
   model/precision selection needs new development and a newly frozen test.
   Freeze the final policy before new final-paper states/game seeds; the 96
   states above are now inspected. Negative or neutral outcomes remain valid.

The early stop and failed builds remain preserved. Builds 01/02 failed; build 03
was excluded for mixed runtimes; build 04 had an intentional user interruption
after 31 selected production replies, returning HTTP 409. None is relabeled a
successful completed gate. The historical joint-search outcome 32/16 is retained
and superseded by the user's static-position/pass-knob direction.

Current checks:86 Python tests,29 JavaScript tests, two trace tests,24 public
PowerShell parses, publication scan and diff check pass. The settings change
also passes nine focused primary/compact tests and actual GPU/AR serve smoke.
Private live context is `local/dream-optimization-live-20261203.md` (read tail).
