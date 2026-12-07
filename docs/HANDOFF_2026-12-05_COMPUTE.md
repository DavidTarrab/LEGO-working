# Handoff: exact Dream computation reduction

Read [the results](DREAM_COMPUTE_REDUCTION_RESULTS_2026-12-05.md) and
[frozen protocol](DREAM_COMPUTE_REDUCTION_PROTOCOL.md). Retain the older
[static-canvas handoff](HANDOFF_2026-12-04_RESUMED.md) for historical references.

## Current direction

Keep 32 fixed positions and 32 scheduled reference passes. Pass count remains a
scheduling knob. New `skip-no-transfer` execution omits step0's unused forward at
32/32, giving 31 actual forwards. Independent Dream position/pass bounds are
1..2048. The primary server enables only 4/8/16/32 budgets between requests and
rejects mutable positions. Diagnostic 24/32 stays inactive: all 18 calibration
replies finish, but 15 are right, versus 16 with 32 positions.

All 168 known 32-position canvases/visible IDs/content remain identical. Mixed
budgets, three actual-logit probes and pause/hold/resume/stop/recovery pass.
Six balanced ordinary rounds contain 108 replies. Previous/new-preserve/new-elide
generation means: 1916.10/1912.82/1855.21 ms. Omission alone saves 3.01%; versus
the old worker the reduction is 3.18%. No new APM, game benefit, fresh blind quality,
shorter per-forward bound or renderer admission result is established.

## Private records

- Shared storage remains `local/`; set `LEGO_STORAGE_ROOT` before environment
  helpers. Maintained checkout is `local/github-publication/LEGO`, branch
  `implementation/dllm-correctness`. Preserve the outer checkout's unrelated work.
- Work was isolated in `local/github-publication/LEGO-compute-20261205`, branch
  `experiment/dream-compute-elision`. Build/measurement source is 1a06d35/386e311;
  old implementation source is 441377d.
- New executable: `local/build/dream-compute-20261205-01/bin/lego-dream-optimized.exe`,
  SHA256 `8f9bd49e3e0a664f3ddacbb7f5120382b9a8b93e9ce26299a3813df0afd437f5`.
- Raw study: `runs/dream-compute-20261205/study-03`; `completed-study.json`, seven
  qualification modes, 18 timing cells, `independent-audit-02.json`, `portable-02`.
  The first two failed starts remain preserved and excluded.
- Baseline manifest/settings are archived at the raw root; old binaries/DLLs are
  intact. Frozen measured source bytes live at `local/reproduction/dream-v2-441377d`.
  After integration, historical audits must supply `--baseline-source-override`
  for this snapshot. Do not verify old builds against new source or use today's
  active pointer as the historical manifest.
- Active pointer is `local/models/primary-pair.json`; candidate is
  `primary-pair-compute-20261205-01.json`, backed-up prior bytes are
  `primary-pair.before-compute-20261205-01.json` beside it. `activation-01.json`
  and `primary-serve-smoke-02/status.json` under the raw root succeed. Additional
  `primary-serve-work-audit-02.json` verifies31/4/8/16/31 actual counts and cold
  Qwen prompt cache. Owned servers close. Failed smoke01 lacked the environment
  helper; it failed before model launch and remains preserved. The corrected
  private launcher is `local/run-dream-compute-smoke-20261205.ps1`.
- After integration, eight unchanged maintained Python files were aligned to the
  measured LF bytes; only line endings differed, with no Git content change.
  Maintained-root `independent-audit-03.json` reproduces audit02 byte for byte.
- Embedded Python pins a project path in `_pth`. New tools insert source root
  before imports; measurement children assert module origins. Do not change
  global Python/Git config; use process-local safe-directory settings.

## Next actions

1. Verify active forward policy, binary and successful final smoke. Default actual
   forwards:31; first-step probes:32. Per-step arrays/control counts include skipped
   logical steps. Current supported pass budgets remain 4/8/16/32.
2. Selective output projection is a separate unimplemented compute candidate:
   gather aligned masked-position hidden rows before the vocabulary matrix.
   Qualify actual logits, outputs and graph replay before timing/activation.
3. Adapt profiling to this compact service, then obtain new standalone/unrestricted
   game baselines. Old 64/32 CPU captures/replay traces do not characterize this
   service. Do not launch old UAC batches unmodified.
4. Ask fresh operator readiness once a checked game batch is ready. Elevation and
   foreground remain external. Finish measurements before designing renderer
   admission with the user; historical Ready replies do not establish focus now.
5. Preserve the unmet 95% target. The old 96 states are inspected. Use new frozen
   data for future selections/final-paper quality. Full replies alone are not
   correct decisions or useful on-time throughput.

Checks:91 Python,29 JavaScript, two trace tests,24 PowerShell parses; actual
C++/CUDA tests and independent raw audit are recorded in the report. Keep timings
separate from builds/tests/profilers. Long jobs use durable status and event waits.
