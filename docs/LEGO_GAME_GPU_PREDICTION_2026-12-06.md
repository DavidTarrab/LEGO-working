# How LEGO predicts available game GPU time

Source review,6 December2026. Maintained Windows implementation reviewed at
`3ae733b`; original `sjtu-epcc/LEGO` reviewed at
`7f990390654372013e233a2c874b71d745639af5`. This is code analysis, not a new game
experiment or predictor-accuracy measurement.

LEGO contains a small predictor of future inference headroom, plus an independent
gate that observes current rendering activity. It does not forecast a detailed
game GPU-utilization curve. The original forecast helps choose LLM layer skipping;
the maintained Windows AR gate does not currently consume that forecast. Dream
is not connected to either game-controlled mechanism yet.

## What is observed

The maintained engine hooks record frame begin/end, CPU-side RHI activity and
outstanding D3D12 submissions. A submission remains pending until its GPU fence
completes. See [hook insertion](../tools/Prepare-LegoIntegration.mjs#L39) and
[task state](../scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/TaskDetector/Public/TaskDetector.h#L50).
These are tracked game-work states, not SM utilization or VRAM percentages.

After frame submission closes and tracked GPU/RHI work is clear,
`FPerformanceDetector` records host elapsed time from frame begin and calculates:

```text
frame headroom = max(1000 / target_FPS - observed_frame_duration_ms, 0)
remaining headroom = max(frame headroom - time_since_observed_completion, 0)
```

Thus a nominal60-FPS frame completing its tracked work after10ms has about6.67ms
left before its16.67ms target boundary. This is an illustrative example, not a
measurement. Observation/notification delay and CPU work are included in the
completion envelope, so this is not pure GPU rendering time. The UI configures
the detector's FPS/APM and the engine FPS cap together in
[LlamaDialogueWidget.cpp](../scheduler/DialogueDemo/Source/DialogueDemo/Private/LlamaDialogueWidget.cpp#L30).

## The forecast

Frame headroom is summed over an action-sized window. Maintained code selects
approximately `target_FPS * 60 / target_APM` frames per window. At60FPS/200APM,
that is18 frames, or roughly300ms. It retains50 completed windows but uses only
the latest three values as regression inputs:

```text
next_window_headroom = bias + w1*last_window + w2*previous_window + w3*earlier_window
```

The four coefficients update online using recursive least squares with forgetting
factor0.98. Negative predictions are clamped to zero. It forecasts a total amount
of headroom; it does not say where gaps occur or whether that time is contiguous.
Its accumulated target is post-frame headroom. The original source's alternative
including measured intra-frame gaps is commented out.

The maintained predictor starts untrained and waits for history. The original
constructor seeds coefficients from a specific Black Myth/Watermills300APM setup.
Those historical coefficients are not transferable calibration for our game/GPU.
The original window formula also assumes60FPS, and its APM setter does not refresh
window length; maintained setters refresh the FPS-aware window calculation.

Sources: maintained [frame/window accounting](../scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/PerformanceDetector/Private/PerformanceDetector.cpp#L10),
[linear predictor](../scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/PerformanceDetector/Private/OnlinePredictor.cpp#L39),
and original [predictor initialization](https://github.com/sjtu-epcc/LEGO/blob/7f990390654372013e233a2c874b71d745639af5/scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/PerformanceDetector/Private/OnlinePredictor.cpp#L24).

## What the original scheduler does with it

In original `NewLlama.cpp`, automatic layer adaptation queries the forecast after
the first few actions. It passes predicted headroom and measured per-token/layer
costs to `UpdateSkipDepthAfterPrefilling`. That method assumes15 decoded tokens
for an action, estimates prefill-plus-decode time, and chooses skipped layers when
time looks insufficient. Separate code adjusts exit depth around the current
token deadline and remaining frame slack. This is inference-work adaptation.

Actual operator admission is more reactive: the original gate checks rendering
and RHI flags and whether a frame time slice exists. It does not predict the
arrival time of the next rendering command. Sources:
[forecast consumer](https://github.com/sjtu-epcc/LEGO/blob/7f990390654372013e233a2c874b71d745639af5/scheduler/UnrealEngine/Engine/Source/Runtime/NewLlamaModel/Private/NewLlama.cpp#L174)
and [skip-depth calculation/gate](https://github.com/sjtu-epcc/LEGO/blob/7f990390654372013e233a2c874b71d745639af5/scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/TaskScheduler/Private/TaskScheduler.cpp#L212).

## What our maintained Windows AR scheduler does

Repository call-site search finds the forecast definition but no active consumer.
Layer-skipping updates explicitly keep full depth. The predictor can collect and
update history while timing APIs are used, but its result is not part of the
current admission decision.

Instead, the gate combines observed game state with an estimate of the next
inference chunk's cost:

| Policy | Admission rule |
|---|---|
| Unrestricted2 | Allow regardless of game state. |
| Inter-frame1 | Frame submission closed, tracked GPU/RHI work clear, and remaining headroom exceeds estimated chunk cost plus0.05ms. |
| Intra-frame0 | Same rule outside the frame; during frame submission, permit work when tracked GPU/RHI activity is clear. There is no gap-length fit test for that intra-frame branch. |

Chunk estimates are observed high-water host completion times keyed by
prefill/decode phase and node name. Warmup initializes then calibrates them.
Unknown nodes use at least1ms, with a global smoothed estimate as fallback.
They are not game-demand predictions, hardware execution bounds, or explicit
sequence-length models. Source:
[scheduler](../scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/TaskScheduler/Private/TaskScheduler.cpp#L85),
[predicate](../scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/TaskScheduler/Public/LegoAdmission.h#L7),
[AR callback bridge](../scheduler/UnrealEngine/Engine/Source/Runtime/LegoUpstreamModel/Private/LegoExperiment.cpp#L50).
The legacy `DurationPredictor` module is an operation-duration table, not a game
GPU forecaster, and is not called by this active AR path either.

## Consequences for diffusion scheduling

- The original two-timescale idea is useful: forecast total headroom to choose
  inference work, then use current rendering state to place small execution units.
  Pass count can replace layer skipping as the amount-of-work knob.
- For occasional NPC edits, a deadline-related horizon is more appropriate than
  tying the prediction window to a high APM target. This needs a deliberate new
  policy, not simply activating the old coefficients.
- Total headroom is fragmented. Predicting20ms across several frames does not
  establish that one20ms diffusion pass fits anywhere. We need costs and safe
  boundaries at the execution-unit level, including prompt/canvas-dependent costs.
- An idle snapshot does not predict how soon new rendering arrives. A pending
  submission can also contain GPU idle gaps that the aggregate counters cannot
  expose. Intra-frame fit, uncertainty margins and actual forecast error remain
  unresolved; no hard frame-deadline guarantee follows from the current gate.
- The current Dream editor has manual controls, but receives neither the game's
  predictor output nor automatic admission grants. Existing co-location/manual
  control results do not establish that integration.

No scheduler code or configuration changed in this review. No new experiments or
test harnesses were needed to establish these call paths.
