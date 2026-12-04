# Complete-response baseline and survival-game integration

The larger output configuration now produces finished replies in the tested
standalone workload. Both models completed every offered request before deadline
in fresh six-minute baselines. Decision and explanation errors remain. The larger
survival game builds and loads its Landscape map/native GameMode, but its first
runtime test exposed a capture-camera crash. The corrected package passed a
minimized-start replay; positive foreground/scene checks remain pending. There
is **no validated larger-scene frame or contention result yet**.

## 1. What changed

Downloaded the author's [UE 4.27 survival sample](https://github.com/tomlooman/EpicSurvivalGame/tree/4.27)
at `3532ed5dd0720d8c9f0f7751b0f5cd4d81e4ecd6`, preserving its pristine checkout.
A separate working project uses the Landscape map and offline Null subsystem.
Only our source integration and selected evidence are published; downloaded assets,
engine files, model weights and raw/private captures remain ignored.

The `LegoBenchmark` world subsystem preserves the native survival GameMode and
records schema-3 QPC windows, actual camera/viewport/render scale, held time of
day, scene population and foreground losses. Preparation checks source hashes
before updating its managed controller. Packaging preserves earlier archives.
The held 16:00 clock disables new night-only zombie spawning: this is initially
a daytime landscape/rendering preset, not an evaluated AI combat workload.

The response client now cycles six frozen policy-calibration cases, renders each
model's actual chat template, retains warmups and every reply, and separates
natural completion, requested word style and policy correctness. Invalid replies
and skipped arrivals stay in the ledgers. Validation time is included in latency.
Standalone completion/deadline checks precede new game comparisons. Canvas/step
settings and critical inference hashes must match a completed clean CUDA gate.

## 2. Successful standalone data

Raw batch: `runs/dllm-20261201/complete-response-paced-v2-02`. Both systems ran
sequentially, without a game or build, at clean source `9465df4`. Each used one
retained warmup, six timed cases, a fixed 360-second arrival window, 1 APM,
60-second deadlines and 64 output positions/tokens. Diffusion used 64 steps and
the publisher-eager backend. Evaluator 3.0 was fixed before this fresh paced run.

| Metric | Diffusion | AR |
| --- | ---: | ---: |
| Offered / completed / naturally ended replies | 6 / 6 / 6 | 6 / 6 / 6 |
| Structurally complete replies | 6 / 6 | 6 / 6 |
| Skipped arrivals / deadline misses | 0 / 0 | 0 / 0 |
| Complete on-time APM | 1.000 | 1.000 |
| Correct actions under the declared rule | 4 / 6 | 5 / 6 |
| Policy-correct on-time APM | 0.667 | 0.833 |
| Mean end-to-end latency | 32.717 s | 0.440 s |
| Observed latency range | 32.514–32.946 s | 0.388–0.474 s |

These are low-demand calibration observations, not maximum throughput, held-out
quality, statistical latency tails, a matched-quality comparison or an inference
architecture effect. AR native generation timing alone is shorter than application
latency; the table consistently uses scheduled-arrival-to-validated-response QPC.
NVML thermal/power histories were not collected for these model-only controls;
add them to final measurements rather than reconstruct them afterward.

[Selected paced evidence](results/complete_response_baseline_2026-12-01.json)
retains all 12 timed texts, their evaluations, warmups, individual application
latencies, diffusion canvas IDs, source/configuration and raw-file hashes. AR
executable/GGUF hashes bind the otherwise sparse `/health` metadata. This remains
the previously identified Meta Llama 3.1 8B Instruct Q4_K_M system; diffusion is
the pinned LLaDA-MoE NF4/BF16-compute system. Model capacity, training, tokenizer,
quantization and backend differ; this is a complete-system comparison.

`full-response-cuda-64-03` separately passed three full-canvas comparisons with
the pinned publisher sampler, pause/resume output equality and frozen progress,
stop while paused, and recovery. Three warmed compatibility-prompt samples had
identical IDs and mean request time 32.606 s. These are different prompts and
observations from the six-case paced baseline; do not pool them.
[Selected CUDA evidence](results/full_response_cuda_2026-12-01.json) includes model,
environment, source and upstream weight hashes. Matching the same NF4 weights
does not establish equivalence to unquantized BF16 response quality.

## 3. Quality issues that remain

Both systems incorrectly dodge in the healthy-near case, where the explicit
benchmark rule requires attack. Diffusion also treats health 26 as at most 25
and retreats at the range boundary. More denoising steps did not fix these errors.

Explanation quality is another axis: diffusion's outside-range case chooses the
correct action but wrongly states that health above 25 implies dodge regardless
of distance. The automatic action score therefore overstates full explanation
correctness. This is an unblinded engineering observation from retained outputs,
not an independently validated semantic judge. Do not call policy-correct APM
fully quality-qualified gameplay throughput.

Earlier calibrations remain explicit. The original 64-position/16-step, 3-APM
v1 workload failed qualification; the v2 unpaced 32-step output still contained
garbled wording. Original scorers conflated whitespace/casing and word limits
with completion. Evaluator 3.0 separates those axes **after inspecting calibration
outputs**; the [derived calibration evidence](results/response_calibration_2026-12-01.json)
preserves original scores and all 18 texts. These adaptive calibration cases
cannot serve as a held-out quality benchmark.

## 4. Game/runtime issues and validation boundary

The zero-rate held clock exposed an upstream HUD division by `TimeScale`.
Preparation now applies a hash-checked guard returning a finite integer sentinel
when time is frozen, preserving the calculation for positive rates. The build
refuses an absent or modified guard.

The first minimized-start runtime check, `focus-native-negative-01`, crashed in
camera view-target assignment before measurement. Its archive, log and crash
dump remain preserved. The controller now explicitly resets per-world state,
marks the camera transient, waits for a valid player camera manager, assigns its
view target once after warmup, preserves FOV, and fails if camera/player ownership
is lost. FOV is included in rendering-control matching. A build alone does not
prove this correction; native replay and foreground checks are required.

Rebuilt v4 subsequently passed `focus-native-negative-02`: the camera was created
after the configured five-second warmup while minimized, the gate waited for
foreground, then timed out cleanly without publishing a measurement. Executable
SHA-256 is `12EB8E77844CE2BAEF5F047A1FB09DB6F4564AA3F54BD5EEE78DF3E682951CDA`.
The [selected native evidence](results/survival_native_gate_2026-12-01.json)
records source/package hashes, expected/actual exit and preserved failure history.
This establishes the tested negative path, not positive focus behavior or a full
diagnosis of the earlier invalid view target.

Runtime also reported missing cooked navigation collision data for four foliage
meshes. The cook warns about an unavailable `CoopLandscape_Map` server default;
the selected standalone Landscape map did load. Investigate/correct cooking and
navigation before any AI/navigation or co-op claim. Do not suppress these messages
or describe the sample's feature list as tested functionality.
Runtime also reports opposite-sign duplicate gamepad-axis mappings. Input is
locked in this benchmark; repair and test those bindings before a gamepad/gameplay
claim. These configuration/asset issues remain visible in the retained logs.

Foreground positive/loss checks, actual visual/viewport validation, render load
at 100/150/200 percent scale, residency with each model, and eligible ETW frames
remain separate steps. Whole-device NVML utilization is a coarse load observation,
not GPU frame time or proof of kernel overlap. The previous light-scene captures
remain historical integration evidence and cannot be relabeled as this workload.

## 5. Ordered work toward the paper

1. Finish native camera/gate replays and preserve every failed attempt. Then check
   actual game imagery, map, native GameMode, player/pawn presence, camera/FOV,
   1920×1080 viewport, foreground coverage and source/package hashes. Resolve
   navigation/cook defects before extending to an AI-active preset.
2. Characterize rendering controls without model work at several fixed render
   scales. Select reproducible moderate/heavier presets using measured load,
   frame headroom and memory fit. Freeze them before comparative measurements;
   a larger download does not itself establish meaningful GPU contention.
3. Improve/calibrate prompt/model settings against a declared action-and-reason
   rubric, then freeze a separate held-out workload and evaluation procedure.
   Keep complete, correct-action and explanation-qualified rates distinct. Do not
   repair answers with a hidden policy oracle or exclude incorrect completions.
4. Run model-only, game-only and unrestricted co-location controls with common
   QPC windows and complete drain/frame coverage. Collect standalone GPU thermal/
   power histories too. Qualify the new package before requesting Administrator
   ETW assistance; the replacement local helper currently refuses missing gates.
5. Implement synchronized bounded compute, with complete attention/routing/
   expert/projection/sampling coverage, output preservation, cancellation safety
   and measured checkpoint overhead. Current whole-step manual pausing is too
   coarse to imply useful frame-budget admission. See
   [the chunk/admission plan](DLLM_BOUNDED_CHUNKS_PLAN.md).
6. Connect renderer admission through versioned, per-session IPC with bounded
   waits, stale-grant rejection, heartbeats and parent/renderer/worker-death
   handling. A host permission cannot preempt an in-flight GPU kernel; measure
   render arrivals during admitted work and any budget violations.
7. Compare checkpointed unrestricted and scheduled variants with identical model
   settings/quality requirements, counterbalanced order and repeated controls.
   At 1 APM a trial needs at least 360 seconds to offer all six calibration cases;
   the protocol's 120-second minimum alone is insufficient. Use at least three
   counterbalanced repeats and enough requests for the statistics claimed.
   Publish all outcomes, including quality/deadline failures and null results.

No renderer-controlled diffusion admission, live state-to-game-action loop, new
larger-scene FPS result or paper-ready scheduling advantage is claimed here.
