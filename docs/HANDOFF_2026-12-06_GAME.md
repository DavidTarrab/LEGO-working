# Resume checkpoint: initial game-aware Dream integration

For the next implementation task, start with the consolidated
[scheduler handoff](HANDOFF_2026-12-06_SCHEDULER.md). It includes the user's latest
pause/resume clarification, source map, tooling and ordered implementation work.
This document remains the integration artifact/lifecycle checkpoint.

Read [integration guide/results](DREAM_GAME_INTEGRATION_2026-12-06.md), the
implementation log and experiment protocol. Maintained checkout remains
`local/github-publication/LEGO`, branch `implementation/dllm-correctness`.
Keep the outer checkout and all private/licensed assets intact.

## Current milestone

- Survival-game world subsystem triggers one prepared dialogue event. Shared
  `FLegoDreamController` submits it asynchronously to the existing native worker,
  validates the game session/owner and saves/displays the completed edit.
- TaskDetector publishes existing frame/RHI/D3D12-fence state in a unique named
  mapping. TaskScheduler policy changes update it. Publisher lifetime is the
  engine module, not a world; temporary startup worlds previously closed it.
- Dream admits whole actual forwards at idle snapshots. Modes 0/1/2 are idle
  any-frame-phase / idle outside-frame / unrestricted. No duration-fit forecast,
  small sub-pass grants, adaptive passes or early output is implemented.
- Fixed 24 passes / 96 positions / 22 actual forwards on case 0876. Four real-game
  completions exactly match the standalone canvas/IDs/content. This is one example
  repeated, not a new quality evaluation. Scheduled flags are clear; control 2
  also admits during busy observations. No qualified frame/FPS/latency benchmark.
- Wrong-session 400, waiting pause/hold/stop 409 and same-worker game recovery pass.
  Post-game requests fail closed. Normal shutdown is checked; abrupt death has
  a 2-second stale-heartbeat margin. Stop remains abort, not early edited output.
- The user's prototype preference remains: focused work, no unnecessary harnesses.
  Existing tests were reused; no new broad test framework was added.

## Private paths and artifacts

- New worker: `local/build/dream-game-20261206-01/bin/lego-dream-editor.exe`;
  SHA 6661886e968ae0d6eef39277e2cdd0e0f6904bc5eb69a921978b11def31565b8.
- Shared primary manifest still SHA
  `5a31ea0dadcc3bb5446c276298d616d928272092b0627fa987d8be6d85bc8764`.
  Models, original/compact references and DLL bytes are unchanged.
- New game: `local/SurvivalBenchmark/Saved/StagedBuilds/WindowsNoEditor/SurvivalGame/Binaries/Win64/SurvivalGame.exe`;
  SHA 6121f69f763b8ae3953fbf8ce4feda434ddce9217f290fa451b73449efb9b6e8.
  Staged Development game with debug copying excluded; no immutable archive copy.
  Future staging overwrites this path. Preserve digests before another build.
- `runs/dream-game-integration-20261206/game-04/05/06` validate 0/1/2 with standalone
  references and saved controller/native logs. game07 validates session/cancel/
  recovery; its `checks.json` contains the control observations. `integration-findings.json`
  and metadata-only public evidence summarize them. Failed01/02/03 stay preserved.
- Engine compile failure logs are in `engine-build-01`; debug-copy disk failure
  in `engine-build-02`. Final successful AutomationTool logs remain under
  `local/integration-notes/logs`. Native build01 and existing unit outputs remain.
- Storage is tight (~1GiB free). Do not remove models/raw data/old packages.
  A failed generated duplicate PDB was removed; original debug symbols remain.
  Unreal packaging needs normal user profile (sandbox .NET profile fails).
  Use `-nodebuginfo` and omit an archive copy for the current staged prototype.
- Native build01's builder is recovered by exact recorded SHA from Git into
  `build-script.ps1`; current verification accepts that archive while checking
  current compiled inputs/protocol/generated files. Do not rewrite old manifests.

## Continue

`dllm/run_dream_game.py --help` and the integration guide provide the runnable
entry point. Set LEGO_STORAGE_ROOT before environment helpers. Always choose new
run/build directories. All owned game/model processes are closed now.

Next work is the user's planned scheduler development: headroom/deadline horizon,
pass-budget selection, finer execution units and useful early finalization.
The current whole-forward idle gate may overlap newly arriving rendering; do not
claim a hard frame or dialogue deadline. For performance work, freeze this exact
backend/package, take matched game-only/unrestricted/scheduled controls, and
obtain fresh operator readiness/elevation/foreground for qualified captures.

Source implementation commits are cc11b20 and 3276f2d (publisher lifetime fix).
Existing checks pass: 102 Python,29 JavaScript, two trace tests, 25 PowerShell
parses, native sampler/protocol fixtures, source/runtime verification and
publication/diff checks. Optional DialogueDemo wiring has not been packaged;
the actual tested workload is the survival game. Earlier editor/official-GPU
investigations remain historical context in the previous handoff.
