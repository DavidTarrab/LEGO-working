# Initial Dream / game-controller integration

Dream dialogue editing now runs through the survival-game controller and a naive
rendering-state admission gate. Four live-game checks complete the same fixed
example with exactly the standalone canvas, visible IDs and text. This is initial
functional integration, not a frame-performance or deadline result.

## Execution path

```mermaid
flowchart LR
    C[Game dialogue controller] -->|prepared editing request| D[Native Dream worker]
    R[Existing UE rendering hooks] -->|frame, RHI, GPU-fence state| S[Shared state and wake event]
    S -->|admit next actual forward when allowed| D
    D -->|completed dialogue and admission ledger| C
```

- `FLegoDreamController` sends one prepared edit asynchronously over loopback HTTP
  and saves the response. It checks the worker's session, owner PID and actual
  admission count. It does not load the AR model for a Dream request.
- The optional `ULegoDreamSubsystem` starts one dialogue event after survival-map
  startup and displays original/edited text on the game HUD. It is enabled by
  `-LegoDreamRequest=<bundle>`. This is a prepared-event prototype; live NPC
  interaction/state-to-prompt generation is not implemented here.
- Existing frame/RHI/D3D12-fence observations feed a per-game shared-memory
  snapshot and named wake event. `FTaskScheduler::SetOpPolicy` updates the
  published policy. No rendering thread waits for a model response.
- The separate worker checks this state before each actual denoising forward.
  The preceding forward and GPU sampling have synchronized before the next wait.
  Logical zero-transfer steps need no GPU admission. The model remains resident.
  Sampling, positions, pass budgets and model weights are unchanged.

## Deliberately naive policies

| Policy | Whole-forward admission |
|---|---|
|0|Wait until tracked game GPU/RHI work is clear; allow either frame phase.|
|1|Also require frame submission to be closed.|
|2|Unrestricted comparison while retaining a live, matching game session.|

This worker gate uses the existing scheduler's policy and rendering observations,
but does not call its AR per-node fit estimator. No forecast, duration-fit check,
adaptive pass selection, early edited-output retrieval or deadline policy is added.
Pass count is chosen before the request (24 in the checks); positions remain fixed
within it (96 for this 62-token original).

A whole forward can overrun the next frame boundary, and new rendering can arrive
immediately after an idle snapshot. These snapshots are not exclusive GPU grants.
The prototype therefore does not promise frame isolation, a latency target or an
improvement over unrestricted execution. Finer units and prediction remain later
scheduler work, as requested.

## Session and lifecycle

The runner creates a unique `Local\LEGO-Dream-...` name. The game creates the
mapping; the worker opens it read-only and checks its version, clock and heartbeat.
The game refreshes it through actual rendering/RHI transitions. A sequence counter
protects snapshot publication; an event wakes the reader, which always rereads
state. It is not a per-chunk grant protocol.

The controller includes its expected mapping in the HTTP request. A worker with
a different or missing session rejects it before inference. Missing admission
times out; closed/stale game state fails closed. The heartbeat limit is 2 seconds;
abrupt process-death behavior is not an immediate-death guarantee. Normal module
shutdown explicitly clears the alive flag. The publisher belongs to the engine
module, so transient startup worlds cannot close it. Manual pause/stop remains
responsive during game-admission waits. Stop still aborts, not returns an early edit.

Only one edit is outstanding. Future multi-NPC queues, dynamic prompt construction,
sub-pass grants and early-finalization semantics are separate work.

## Actual checks

The current survival executable and Dream Q4_K_M worker both use the RTX 5070 Ti.
Game logs select D3D12 adapter 0/NVIDIA; native logs confirm 29/29 CUDA layers and FA.
The requests use origin, temperature 0.6, top_p 0.95, seed 11 and full depth.

| Run | Policy | Actual forwards | Game-admission wait, ms | Reference canvas match |
|---|---:|---:|---:|---|
|game-04|0|22|42.867|Exact|
|game-05|1|22|58.413|Exact|
|game-06|2|22|0.041|Exact|
|game-07, after cancel/recovery|0|22|Recorded in raw response|Exact|

All scheduled admissions observe clear GPU/RHI flags and nonzero real frame and
submission counters. Policy 1 admissions are outside frame submission. In the
unrestricted control, 12/22 admissions observe busy flags, demonstrating the
policy difference in this check. No intra-frame policy 0 benefit is established: those
particular admissions occur outside frame submission too.

The three ordinary controller response times are about 2.04–2.09 seconds. These
are single startup-oriented functional samples, not warmed latency statistics.
There is no foreground qualification, PresentMon/ETW capture or frame-time claim.
All four successful edits are repetitions of one previously used development
example, not four independent quality samples.

The wrong session returns 400. Pause holds progress while waiting for an absent
game; stop returns 409 (about 15 ms in that one check), and the same worker then
successfully serves the real game. Two further requests after normal game shutdown
are rejected. These checks are private focused probes, not a new test framework.

The isolated worker build passes the existing 16 protocol, 1,005 guard, 13 budget,
six work-policy,12 actual-CUDA-row/16 invalid-input and 76 GPU-sampling fixtures.
Existing checks pass: 102 Python tests, 29 JavaScript tests, two trace tests,
25 PowerShell parses and compilation/publication/diff checks.
Selected [metadata evidence](results/dream-game-integration-2026-12-06/integration.json)
contains hashes, classifications and counters. Full dialogue, requests and logs
remain under private `runs/dream-game-integration-20261206`.

## Run the prototype

From the maintained checkout, set `$workspace` to the outer workspace and load the
environment with a process-local execution-policy bypass if needed:

```powershell
$env:LEGO_STORAGE_ROOT=Join-Path $workspace 'local'
. ./tools/Enter-LegoDllmEnvironment.ps1
& $env:LEGO_PYTHON dllm/run_dream_game.py `
  --binary (Join-Path $env:LEGO_STORAGE_ROOT 'build/dream-game-20261206-01/bin/lego-dream-editor.exe') `
  --manifest (Join-Path $env:LEGO_STORAGE_ROOT 'models/primary-pair.json') `
  --dataset (Join-Path $env:LEGO_STORAGE_ROOT 'datasets/oot-saria-20261206-04') `
  --game (Join-Path $env:LEGO_STORAGE_ROOT 'SurvivalBenchmark/Saved/StagedBuilds/WindowsNoEditor/SurvivalGame/Binaries/Win64/SurvivalGame.exe') `
  --output-dir (Join-Path $workspace 'runs/dream-game-integration-20261206/NEXT') `
  --policy 0 --steps 24 --check-reference
```

Use a new output directory. `--check-reference` runs the same edit standalone
first and requires exact output equivalence. The runner starts the resident worker,
prepares the request bundle, starts the game and closes its owned processes.
The optional DialogueDemo widget path is also wired, but only the survival-game
path was packaged and exercised in these checks.

## Build history and remaining limits

Native build: `local/build/dream-game-20261206-01`. Worker SHA256:
`6661886e968ae0d6eef39277e2cdd0e0f6904bc5eb69a921978b11def31565b8`.
Game SHA256: `6121f69f763b8ae3953fbf8ce4feda434ddce9217f290fa451b73449efb9b6e8`.
The original active primary manifest, models, native references and runtime DLL
bytes remain unchanged. The new worker is opt-in.

Engine build01 failed on UE-specific Win32 names/SharedRef use, then compiled
after fixes. Packaging then ran out of space copying duplicate PDB debug symbols.
The compiled/cooked game was successfully staged with `-nodebuginfo`, without an
extra archive copy. Only the generated failed partial debug-symbol copy was
removed; the source PDB, old packages and failure logs were preserved. Available
disk space is about 1 GiB. The staged game is mutable on future builds: preserve
its hashes and provide storage before producing archival paper packages.

Early game01/03 exposed the transient-world publisher-lifetime bug and remain
excluded. Game02's private observer failed before model launch. The lifetime
fix is in 3276f2d; successful checks follow it. Build01's original builder is
recovered byte-for-byte from Git into `build-script.ps1`; generated sources,
shared protocol and runtime hashes still verify. Future builds snapshot their
builder directly and serialize the protocol hash as a hashtable entry.
