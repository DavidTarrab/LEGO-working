# Scheduler implementation handoff — 6 December 2026

## Start here

The latest completed implementation is `1329c72` on
`implementation/dllm-correctness`, pushed to `DavidTarrab/LEGO-working`.
This handoff adds documentation after that implementation. No new scheduler
code or experiment was executed while writing it.

The next agent should implement cooperative, game-aware scheduling for the
existing Dream dialogue editor. First restore useful pause/resume granularity
inside a forward and connect it to the game signal. Headroom prediction, choosing
a diffusion pass budget and returning useful output near a dialogue deadline
are subsequent, separately measurable additions. The user has not selected a
specific predictive algorithm or numeric dialogue deadline yet. Do not invent
an agreed deadline or claim the current prototype already meets one.

Read these documents in order:

1. This handoff, checkout `AGENTS.md`, `IMPLEMENTATION_LOG.md` and
   `EXPERIMENT_PROTOCOL.md`.
2. [Current integration and launch instructions](DREAM_GAME_INTEGRATION_2026-12-06.md)
   and [artifact/lifecycle checkpoint](HANDOFF_2026-12-06_GAME.md).
3. [Earlier execution and pause measurements](DREAM_EXECUTION_MEASUREMENTS_2026-12-02.md)
   and [their protocol](DREAM_MEASUREMENT_PROTOCOL.md).
4. [Original LEGO forecasting versus current AR admission](LEGO_GAME_GPU_PREDICTION_2026-12-06.md).
   Its statement that Dream is unconnected is historical; the newer integration
   connects rendering-state admission, but still does not consume a forecast.
5. [Editor setup](DREAM_EDITOR_RESULTS_2026-12-06.md),
   [official GPU investigation](DREAM_OFFICIAL_EDITING_2026-12-06.md), and
   [older editor handoff](HANDOFF_2026-12-06_EDITOR.md) as needed.
   `DLLM_PROJECT_STATUS_2026-11-23.md` supplies older project context required by
   `AGENTS.md`; current workload/model decisions below take precedence.

## User intent and rules to preserve

- The end goal is a paper about sharing one GPU between a game and diffusion
  inference. The current task is occasional, deadline-sensitive NPC dialogue
  editing, rather than maximum actions per minute. Compare Dream against its own
  unrestricted execution first. AR/Qwen and old APM studies are secondary.
- Use dense Dream and dense Qwen, approximately 7B each. The old MoE comparison
  introduced an unwanted confound. Do not silently restore LLaDA-MoE/Llama.
- The dialogue corpus is Saria's original Ocarina of Time dialogue, with angry
  or sad tone edits. Semantic accuracy evaluation is deferred during initial
  scheduling work. Current quality limitations are accepted development context,
  not permission to label empty/masked output a usable answer.
- The user's two intended diffusion knobs are a pass budget chosen in advance
  from the available time, and a useful lower-quality output if the deadline
  approaches. Both remain to be implemented as scheduling features. Cancellation
  currently aborts; it does not provide an early edited answer.
- Pass count is a scheduler knob. Do not spend another study finding one globally
  optimal pass count. Keep it fixed while validating scheduling equivalence.
  Canvas size should be fixed within each request, selected by rounding source
  length/growth requirements into a length bucket. Do not dynamically resize it
  mid-forward. The old 32-position action configuration is not the longer editor
  configuration: the current integration example uses 96 positions.
- Correctness and reliable successful data matter most. Preserve failures and
  report their reasons. Document decisions, settings and results for future
  agents and the paper, including negative results and measurement limitations.
- Prototype efficiently. The user explicitly requested no unnecessary bloat,
  correctness scaffolding or test harnesses around everything. Reuse relevant
  existing tests and focused actual GPU checks. Avoid expensive CPU reference
  inference for routine development; use GPU development/reference paths.
- Avoid constant polling when practical: durable status files, redirected logs
  and useful completion waits. This is a bonus; correctness takes priority.
  Give concise progress updates at meaningful boundaries.
- The user can help with elevation and foreground focus, but obtain a fresh
  readiness reply immediately before qualified game captures. Historical
  readiness does not mean they are presently at the computer. Functional
  background checks can proceed without claiming foreground-qualified data.
- Do not reset the outer checkout, overwrite existing run/build directories,
  delete weights/raw data/old packages, or commit unrelated changes. Never
  publish licensed UE/game assets, model weights, full game dialogue, private
  prompts/outputs or raw/private logs. Publish selected portable metadata only.

## Workspace and available tooling

The session starts in the outer workspace, called `$workspace` below. The
maintained checkout is `$workspace/local/github-publication/LEGO`; it has a
different Git history from the outer `sjtu-epcc/LEGO` checkout. Work in the
maintained checkout. Shared dependencies are in `$workspace/local`, and private
experiment outputs in `$workspace/runs`. These are outside the maintained Git
tree and must stay private.

Windows PowerShell is the shell. From the maintained checkout:

```powershell
# Three parents above local/github-publication/LEGO is the outer workspace.
$workspace = (Resolve-Path ../../..).Path
$env:LEGO_STORAGE_ROOT = Join-Path $workspace 'local'
. ./tools/Enter-LegoDllmEnvironment.ps1

# Process-local trust only, when Git complains about checkout ownership.
$env:GIT_CONFIG_COUNT = '1'
$env:GIT_CONFIG_KEY_0 = 'safe.directory'
$env:GIT_CONFIG_VALUE_0 = (Get-Location).Path.Replace('\','/')
```

Set `LEGO_STORAGE_ROOT` **before** loading either environment helper. Otherwise
the maintained checkout can accidentally get a separate dependency tree.
`Enter-LegoEnvironment.ps1` sets workspace TEMP/cache/log roots, CUDA, VS2019,
UE paths and the Qwen model path. `Enter-LegoDllmEnvironment.ps1` additionally
sets the Python executable and workspace Hugging Face/module/pip caches.

Script execution policy has blocked this machine before. For a saved private
script use a child process, without changing global policy:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File <script-path>
```

| Tool/resource | Existing location or use |
|---|---|
| Python 3.12 | `$env:LEGO_PYTHON`, under `local/toolchains/python312/python.exe` |
| CUDA 12.8 / Blackwell target | `local/toolchains/cuda-12.8`; native builds target SM120 |
| VS2019, CMake, Ninja | `$env:LEGO_VS_ROOT`; native builder resolves executables and vcvars |
| Unreal source | `$env:LEGO_ENGINE_ROOT`, normally `local/UE427Source`, UE4.27.2 |
| Pinned llama headers | `local/llama-upstream`, commit `0a1ef309cdbb9f2024f58a38fb4c42352c5db569` |
| Native link/build tree | `local/build/llama-diffusion-selective-readback-20261202-01` |
| Primary native DLL source | `local/build/dream-qwen-20261202-01/bin` |
| PresentMon | `$env:LEGO_PRESENTMON`, normally `local/tools/PresentMon64-1.5.2.exe` |
| GPU profiling | Existing Nsight/`nsys` workflows in `dllm/measure_dream_execution.py` |
| Source and publication checks | Node, Git, PowerShell and existing Python suites |

The portable Python `_pth` configuration pins project imports to the maintained
checkout. New standalone entry points should explicitly bind their own `dllm`
directory before project imports, as `run_dream_game.py` does. Do not change
global Python or Git configuration. Keep HF cache environment variables in the
workspace before loading publisher custom model code.

In this Codex environment, use `functions.exec` to call `tools.exec_command`,
`tools.apply_patch` and other available tools. Search with `rg`/`rg --files`.
Batch independent reads/checks; perform dependent edits/builds sequentially.
Long shell jobs return a session ID for `write_stdin`; a running orchestration
cell is resumed with `functions.wait`. Keep waits short enough to communicate.
Discover connected tools through `ALL_TOOLS` names/descriptions; a GitHub app is
available for repository reads, while local Git handles the checkout and pushes.
Tool availability and permissions can change in the next session: rediscover
rather than assuming an unavailable tool. No credentials belong in this handoff.
Do not spawn subagents unless the user or applicable instructions explicitly
authorize delegation. There is no need for web browsing to reread local code;
use primary upstream sources if investigating new API/backend behavior online.

The sandbox permits workspace edits; networking and normal-user execution can
require tool escalation. Unreal AutomationTool failed under the sandbox's .NET
user profile and succeeded under the normal user via approved escalation.
ETW/PresentMon capture elevation is a separate requirement. Prefer requesting
the required tool escalation to unnecessarily asking the user to run everything.
If launching a background helper with `Start-Process`, use `-WindowStyle Hidden`.
For deletion/moving on Windows, use one shell and literal paths; verify any
recursive target is inside the intended workspace. No cleanup is currently needed.

## Current architecture and source map

```text
Prepared dialogue bundle
    -> survival-game world subsystem
    -> FLegoDreamController, async loopback HTTP
    -> resident native Dream editor
    -> whole-forward game admission -> model forward -> GPU sampler
    -> completed response/ledger -> controller validation -> HUD + private JSON

UE frame/RHI/D3D12-fence hooks -> TaskDetector snapshot + wake event
TaskScheduler policy change   -> published policy
Snapshot + event             -> native game-admission wait
```

| Maintained path | Responsibility |
|---|---|
| `dllm/run_dream_game.py` | End-to-end functional launcher; prepares bundle, owns worker/game, optional standalone reference |
| `dllm/dream_editor_backend.py` | Request construction, official chat formatting, buckets, worker lifetime/config and provenance verification |
| `tools/native-diffusion/LegoDiffusionWorker.cpp` | Original worker/HTTP control and cooperative `Gate`; source generator input |
| `tools/native-dream-optimized/generate.py` | Adds compact GPU prediction and independent pass/work handling |
| `tools/native-dream-editing/generate.py` | Adds editing, stochastic GPU sampling and current game gate |
| `tools/native-dream-editing/GameAdmission.h` | Waits for live matching game state; records whole-forward admissions |
| `tools/native-dream-editing/EditingHooks.h` | Existing GGML evaluation callback and GPU stochastic sampling; must preserve |
| `tools/native-dream-editing/CudaEditSampling.{h,cu}` | GPU nucleus/entropy sampling and compact result readback |
| `tools/native-dream-editing/DreamEditProtocol.h` | Initial canvas, editable/protected positions, schedule and completion checks |
| `tools/native-dream-optimized/CompactHooks.h` | Greedy compact prediction callback; parent of editing hooks |
| `tools/native-dream-optimized/DreamWorkPolicy.h` | Omits actual forwards for logical zero-transfer steps |
| `tools/native-dream-measurements/MeasurementHooks.h` | Earlier working layer/eight-node synchronized pause checkpoints |
| `tools/native-dream-measurements/generate.py` | Shows how measurement checkpoints were composed into a separate worker |
| `dllm/measure_dream_execution.py`, `dream_control_transport.py` | Prior characterization and persistent HTTP control transport |
| `tools/Build-DreamEditor.ps1` | Generates/builds isolated editor; copies DLLs, records provenance, runs existing native fixtures |
| `tools/Prepare-LegoIntegration.mjs` | Stages maintained engine modules/rendering hooks into private UE checkout |
| `tools/Prepare-LegoSurvival.ps1 -UpdateController` | Synchronizes benchmark plugin while protecting independent project edits |

Engine paths below are relative to
`scheduler/UnrealEngine/Engine/Source/Runtime/`:

- `SchedulingSystem/TaskDetector/Public/LegoGameAdmissionState.h`: shared ABI.
- `SchedulingSystem/TaskDetector/Private/TaskDetector.cpp`: live state/event
  publisher; real rendering/RHI transition handling.
- `SchedulingSystem/TaskDetector/Private/TaskDetectorModule.cpp`: module-lifetime
  cleanup. Never move publisher shutdown back into world cleanup.
- `SchedulingSystem/TaskScheduler/Private/TaskScheduler.cpp`: policy propagation
  and existing AR scheduling. `Public/LegoAdmission.h` contains AR admission logic.
- `SchedulingSystem/PerformanceDetector`: frame accounting and old online RLS
  forecasting. This is not an already integrated Dream predictor.
- `LegoUpstreamModel/Public/LegoDreamController.h` and
  `Private/LegoDreamController.cpp`: shared game-side Dream request/response
  controller, session checks, HTTP stop, saved results and callback.

Survival integration lives in
`scheduler/Plugins/LegoBenchmark/Source/LegoBenchmark/{Public,Private}/LegoDreamSubsystem.*`.
It waits for world startup, submits one prepared event, and shows original/edited
text. It does not yet derive prompts from live NPC/player state or queue multiple
NPC requests. Optional `scheduler/DialogueDemo` widget integration is wired but
has not been packaged/tested. The actual verified game is the survival sample,
whose private project is `local/SurvivalBenchmark`, map `/Game/Maps/Landscape_Map`.

Edit maintained source inputs, not generated files under old build directories.
The editor generator deliberately extends the original worker without rewriting
the frozen reference. Rebuild into a **new** directory after native changes.

## Exact pause/resume distinction — do not miss this

The user asked why newly arriving rendering could overlap Dream when pause/resume
already existed. The answer is that the latest integration is too coarse:

1. The original `Gate::checkpoint()` parks a CPU execution thread on a condition
   variable, preserving the request/model state. Pause/resume is cooperative.
2. Current editor/game integration reaches that gate between scheduled steps and
   checks game admission before each actual forward. It does not consult game
   activity throughout the forward. New rendering after admission can overlap
   the remaining forward and sampling work.
3. The older measurement backend **already implements finer working pauses**.
   `MeasurementHooks::evaluate` selects layer ends (`l_out-...`) or every eight
   GGML nodes plus output projection. On its `ask=false` callback, GGML has
   synchronized that selected range. It then calls the manual pause checkpoint
   and later continues the same evaluation. Intermediate activations remain.
4. That older path requires `GGML_CUDA_DISABLE_GRAPHS=1`. The current low-overhead
   editor retains CUDA graphs and has its own evaluation callback for sampling.
   Finer checkpoints have **not** yet been ported into this editing/game path.

Recommended implementation starting point: compose a small range-admission hook
with the editor's existing evaluation callback. Reuse the earlier synchronized
boundary behavior and consult the game state there, preserving manual pause,
stop and normal continuation. Do not replace `EditingHooks::evaluate` wholesale:
the output-projection callback launches GPU sampling and protects layout/count
assumptions. Distinguish selected pause-boundary callbacks from the single
sampling callback. Catch/propagate callback failures using the established
mechanism; do not let a C++ exception escape through a C callback. A callback
returning false aborts evaluation; it is not resumable preemption.

For an initial graphs-off prototype, verify same-config unrestricted output
against same-config scheduled output. Separately measure graphs-off/checkpoint
overhead versus the existing graphs-on baseline. Do not attribute graph-mode
slowdown to the scheduling policy alone. If retaining graphs later, investigate
execution segmentation explicitly; do not assert existing graph replay yields
at each selected tensor. Drain/synchronize the admitted GPU range before
acknowledging a hold, including sampling work on any additional stream.

At every boundary, already submitted work must finish before a cooperative pause
is acknowledged. Smaller boundaries reduce that residual duration; they do not
interrupt an arbitrary in-flight kernel. Layer/eight-node grouping can still
contain a large output projection. GGML nodes are operations, not CUDA kernels.
Polling, Windows scheduling and GPU queueing also affect yield latency.

Historical persistent-control measurements (different backend/workload, **not**
current editor guarantees) show the mechanism is worth recovering:

| Earlier boundary | Passed | Pause ack median / p95 / max, ms |
|---|---:|---:|
| Whole step, graphs on | 30/30 | 32.191 / 65.760 / 75.811 |
| Layer, graphs off | 30/30 | 1.402 / 13.661 / 17.882 |
| Eight nodes, graphs off | 30/30 | 1.080 / 4.755 / 15.325 |

All resumed canvases matched. Original fresh-connection HTTP tests had substantial
transport delay; use the persistent control helper for manual diagnostics. For
per-frame scheduling, use the existing native shared-memory/event path rather
than one HTTP pause request per frame. HTTP acknowledgement is not a direct
GPU-idle timestamp. An errored historical graphs-on Nsight trace has explicit
CUPTI limitations in the report; do not reuse it as clean kernel evidence.

## Game state, policies and lifecycle constraints

`LegoGameAdmissionState` is an aligned 72-byte POD, magic `0x4c474131`, version 1.
It publishes owner PID, sequence, host-QPC heartbeat/frequency, real frame and
submission counts, flags, scheduler policy, pending GPU/RHI counts and readiness.
Flags: alive=1, frame submission active=2, tracked GPU active=4, RHI active=8.
The runner supplies a unique `Local\LEGO-Dream-<uuid>` mapping name; the game
creates it plus a `-wake` event. The worker opens the mapping read-only, uses the
sequence protocol and rereads state after waking. Do not use an interlocked
read-modify-write on this read-only view. Reject incompatible ABI/session state.

Current modes:

- Policy 0: admit when tracked GPU/RHI state is clear, in either frame phase.
- Policy 1: additionally require frame submission to be closed.
- Policy 2: unrestricted compute, but still require a matching live game session.

Modes 0/1 require nonzero actual frame/submission counters. No duration-fit test
is made. A snapshot is not an exclusive grant: rendering may arrive immediately
after it is read. The current wait timeout is 10 seconds; heartbeat staleness is
2 seconds. Manual controls are serviced during the wait. Normal module shutdown
clears alive; abrupt death is subject to heartbeat detection, not immediate.
Controller/worker validate the expected mapping, owner PID and actual forward
admission count. A finer hook needs an additional range ledger/count definition;
do not silently reinterpret the existing whole-forward count.

Never make a rendering/RHI thread wait for Dream. Never close the process-wide
publisher when a temporary world deinitializes. That bug caused the first failed
checks and was fixed in `3276f2d`. Stop/cancellation should remain responsive
while waiting on an absent/busy game; the worker must recover for the next request.

The original LEGO predictor forecasts **aggregate post-frame slack** over an
action-sized window from three previous windows using RLS, forgetting factor
0.98. It historically selected AR layer skipping. Maintained AR admission does
not call that forecast; it uses current state and calibrated chunk timing for
outside-frame fit. Aggregate slack is not a contiguous gap or a future GPU
utilization timeline. Do not transplant the historical game's seeded coefficients
or APM-sized horizon as a validated dialogue predictor.

## Frozen model/editor configuration and latest evidence

The primary pair is dense Dream/Qwen, native Q4_K_M. Read the private
`local/models/primary-pair.json` for actual weights/paths; do not hardcode paths
from an older experiment. Dream revision:
`05334cb9faaf763692dcf9d8737c642be2b2a6ae`. Last verified GPU is RTX 5070 Ti,
driver 610.88, 29/29 model layers on CUDA, flash attention enabled, no prompt cache.
Editor profile uses the official chat template, origin transfer schedule,
temperature 0.6, top_p 0.95 and seed 11. Canvas buckets are 16/32/64/96; count
prompt tokens separately from canvas positions and actual visible output tokens.
Scheduled passes and actual forwards differ because seeded zero-transfer steps
are skipped. Independent pass budgets already exist; do not reintroduce
`passes <= positions` as a scheduling assumption.

Private dataset: `local/datasets/oot-saria-20261206-04`, 25 source entries / 50
angry-or-sad edit cases. Current game checks use only `oot-saria-0876-angry`, a
62-token original, 96-position canvas, 24 scheduled passes and 22 actual forwards.
The runner adds an explicit tone/preservation instruction to that case's prompt.
One outstanding edit is supported. No dynamic player-state event stream exists.

Four successful real Survival/CUDA checks are under
`runs/dream-game-integration-20261206/game-04`, `game-05`, `game-06`, `game-07`:

- Policies 0, 1, 2 and policy-0 recovery respectively; 88 admitted forwards total.
- All four completed canvases/visible IDs/text exactly match the fixed standalone
  reference. This is four repetitions of one example, not four quality samples.
- Modes 0/1 observed clear GPU/RHI admission state; mode 2 admitted while busy in
  12/22 observations. No intra-frame scheduling benefit was demonstrated.
- Ordinary controller times about 2.04–2.09 seconds are startup-oriented functional
  observations, not warmed latency statistics or an improvement claim.
- Wrong session rejects HTTP 400; pause holds during absent-game waiting; stop
  returns 409; the same worker then successfully serves the real game. Requests
  after normal game shutdown are refused. All owned game/model processes closed.
- No foreground qualification, PresentMon/ETW frames, FPS result, dialogue deadline,
  predictor accuracy or useful early-output evidence was collected in these checks.
- Failed game-01/03 exposed publisher lifetime; game-02's observer failed before
  model launch. Keep them and their exclusion reasons.

Selected public evidence and hashes are in
`docs/results/dream-game-integration-2026-12-06/`. Raw text/logs stay private.
Existing native checks passed: 16 edit-protocol, 1,005 guard, 13 budget, six
work-policy, 12 actual-CUDA-row/16 invalid-input and 76 GPU-sampling fixtures.
Repository checks passed: 102 Python, 29 JavaScript, two trace tests, 25 PowerShell
parses, compileall, publication scan and diff checks.

Current opt-in worker:
`local/build/dream-game-20261206-01/bin/lego-dream-editor.exe`, SHA256
`6661886e968ae0d6eef39277e2cdd0e0f6904bc5eb69a921978b11def31565b8`.

Current staged game:
`local/SurvivalBenchmark/Saved/StagedBuilds/WindowsNoEditor/SurvivalGame/Binaries/Win64/SurvivalGame.exe`,
SHA256 `6121f69f763b8ae3953fbf8ce4feda434ddce9217f290fa451b73449efb9b6e8`.
This path is mutable on rebuild; no immutable archive copy exists.

Active primary manifest SHA256 remains
`5a31ea0dadcc3bb5446c276298d616d928272092b0627fa987d8be6d85bc8764`.
Old primary/native references, DLL bytes and weights were preserved; game worker
selection is opt-in. Native provenance binds compiled inputs, generated files,
protocol and DLLs. Build-01's original builder was recovered byte-for-byte from
`cc11b20` into its `build-script.ps1`; its measured manifests were not rewritten.
Future builds archive their builder directly. Rebuild after relevant source
changes rather than disabling verification to run an old binary against new code.

The official original-BF16 GPU investigation also produced malformed/repetitive
edits; more passes did not reliably fix quality. Do not assume one native bug
explains everything or restart semantic tuning before scheduler work. Original
BF16 weights remain present; that diagnostic uses about 14.23 GiB allocated after
loading and should not run alongside the game/native worker. Exact same-backend
pause equivalence is a different claim from official Torch RNG/kernel parity.

## Build, launch and storage procedures

**Storage was about 1 GiB free at handoff.** Check it before any build. Do not
delete weights, original symbols, raw runs or existing packages. Packaging failed
when copying a duplicate PDB; only its new failed partial copy was removed, with
the original source PDB preserved. Successful staging omitted debug-file copying
and an extra archive. Ask for storage help if required rather than destructive
cleanup. Failed build logs remain under this session's private run root.

To build an updated native editor, after loading environment helpers:

```powershell
& ./tools/Build-DreamEditor.ps1 `
  -PrimaryBuild (Join-Path $env:LEGO_STORAGE_ROOT 'build/llama-diffusion-selective-readback-20261202-01') `
  -PrimaryBin (Join-Path $env:LEGO_STORAGE_ROOT 'build/dream-qwen-20261202-01/bin') `
  -BuildDirectory (Join-Path $env:LEGO_STORAGE_ROOT 'build/<NEW-BUILD-NAME>')
```

Do not overlap native builds, inference, profiling and game runs. The builder
enforces this, pins pristine upstream headers, archives sources and uses the
existing runtime DLLs. Keep ordinary generation off the original reference source.
Native CUDA code uses the project's own build toolchain, not a new dependency stack.

For engine/plugin changes, inspect the existing private
`local/rebuild-survival-dream-20261206.ps1` before adapting it. It stages sources,
updates the plugin, then runs AutomationTool `BuildCookRun` with Development
Win64, `-build -skipcook -stage -pak -nodebuginfo`, no archive, VS2019 and four
parallel actions. It assumes cooked map/assets already exist; recook if asset
changes require it. Do not blindly rerun older scripts whose destinations are
already populated. The engine stage command is:

```powershell
node tools/Prepare-LegoIntegration.mjs stage $env:LEGO_ENGINE_ROOT --apply
& ./tools/Prepare-LegoSurvival.ps1 -UpdateController
```

Use normal-user tool escalation for the known AutomationTool profile issue.
When subprocess Git also touches the UE checkout, add a second process-local
`safe.directory` entry (`GIT_CONFIG_COUNT=2`, key/value index 1 for engine root).
Do not trust every directory globally. UE hides some Win32 names; maintained
publisher code uses `FPlatformAtomics::InterlockedIncrement` rather than the raw
Win32 symbol. Preserve those known compile fixes.

For a focused actual game check, use `dllm/run_dream_game.py` with `--binary`,
`--manifest`, `--dataset`, `--game`, a **new** `--output-dir`, `--policy 0`,
`--steps 24` and `--check-reference`. The full command is in the integration
guide. Policy 1/2 are available. The runner owns worker/game cleanup and saves
launch hashes, controller response and status; its internal game wait is 180s.
Do not treat background functional checks as presentation measurements.

Existing quick checks, using the environment's Python:

```powershell
node --test tools/*.test.mjs
& $env:LEGO_PYTHON -m unittest discover -s dllm -p 'test_*.py'
& $env:LEGO_PYTHON -m unittest discover -s tools -p test_gpu_trace.py
node tools/Check-Publish.mjs
git diff --check
```

Run checks appropriate to the actual change; do not repeatedly broaden testing
after relevant checks pass. Existing private `local/check-dream-editor-20261206.ps1`
also performs compileall and PowerShell parsing. It is a convenience, not a new
public harness. Do not invoke old experiment scripts without inspecting output
destinations. Preserve old runtime/build manifests and stamp fresh artifacts.

## Suggested implementation and measurement order

1. Inspect current source/status and confirm artifacts/free storage. Keep the
   current whole-forward integration as a reproducible control.
2. Compose the earlier inner synchronized checkpoints with the GPU editor and
   native game-state wait. Start with a simple fixed boundary policy and fixed
   pass budget. Preserve the output callback, manual controls, worker recovery
   and publisher lifetime. Extend the small admission ledger to distinguish
   forward admissions, completed ranges, waiting and resume observations.
3. Run a focused same-config seeded reference versus pause/resume comparison,
   including a hold actually acknowledged **inside** a forward. A pause between
   requests or between whole steps does not validate the new path. Check waiting
   cancellation/recovery and game closure without creating a large test framework.
4. Exercise a real game edit. Confirm game state actually holds a range and
   resumes it, and output equals the same-backend unrestricted reference. Observe
   residual running/queued work using appropriate timestamps; admission snapshots
   alone cannot establish immediate GPU quiescence or exclusivity.
5. Freeze a modest varied, deterministic workload across relevant buckets. Collect
   paired game-only, unrestricted and scheduled samples with warmup, matched scene,
   frame cap, demand and settings. Include a graphs-off ungated control if that
   change was needed. Record all attempts and timing tails. Qualified frame
   captures require fresh operator readiness/elevation/foreground assistance.
6. Use measured cost by request shape and execution unit to design a dialogue
   deadline horizon and pass-budget policy. Separate remaining contiguous gap
   estimates from aggregate slack. Discuss the intended tradeoff/deadline with
   the user before presenting a chosen policy as final. A calibrated percentile
   is not a worst-case bound; heavy projection ranges and contention matter.
7. Add useful early finalization separately. A partially masked canvas cannot
   simply be decoded and called an edited passage. Define an explicit candidate
   construction/completion rule, its extra compute and what happens if no useful
   candidate exists; label original-text fallback separately. Returning a
   snapshot must not race mutable GPU/canvas state. Stop remains abort unless
   the API deliberately gains distinct finalize semantics. Semantic evaluation
   can remain deferred, with structural/readability limitations disclosed.
8. Report event-to-available-edit latency and tails, deadline outcomes when targets
   exist, frame-time impact/tails, scheduling overhead and actual compute. Keep
   policy-only equivalence comparisons separate from pass-budget/quality changes.
   APM is not the primary outcome. Publish portable configuration/hash/summary
   metadata and update implementation log/handoff after meaningful milestones.

Begin with step 2 after the short source/storage check, rather than repeating
model selection, the pass-count sweep, official quality investigation or the
completed whole-forward integration. The latest user clarification specifically
identified the missing finer pause integration as the immediate scheduling issue.
