# Complete responses and a larger game workload

The user identified two limitations of the first eligible pilot: its light Third
Person map and responses truncated/malformed at the small output budget. The
existing runs remain integration evidence. This change prepares a larger scene
and explicitly scored full responses before collecting another throughput matrix.

## Game source and controller

The author-maintained [EpicSurvivalGame UE 4.27 branch](https://github.com/tomlooman/EpicSurvivalGame/tree/4.27)
contains a landscape environment, combat, AI zombies and game systems. The pinned
revision is `3532ed5dd0720d8c9f0f7751b0f5cd4d81e4ecd6`. Its root license is MIT;
the checkout and all assets remain local. We publish the capture integration and
source/configuration provenance, not downloaded content. Using the 4.27 branch
preserves compatibility with the existing instrumented engine.

`Prepare-LegoSurvival.ps1` copies the pristine upstream project into a separate
working project, selects the Landscape map, uses the offline Null online
subsystem and installs the content-free `LegoBenchmark` plugin. The plugin is a
world subsystem, preserving the game's original GameMode. It fixes player input,
holds player health/time of day, records a camera pose and optionally rotates the
camera at a specified rate. It records actual viewport/render settings, scene
counts, seed, foreground losses and the same schema-3 QPC window as the existing
capture path. It fails closed if foreground or a player camera is unavailable.

These are explicit benchmark modifications, not unmodified gameplay or a proof
of deterministic AI replay. A fixed seed/camera does not eliminate asynchronous
AI/physics variation. Actual camera/render settings must match the rendering
control. Measure render-only frame load, GPU observations and residency before
choosing screen percentage/resolution or asserting that this scene is demanding
enough. Retain both the light control and heavier presets.

## Response contract and workload

`dllm/workloads/fighter_action_reason_v1.json` freezes six policy-calibration
states, including health/range boundaries. The prompt declares a simple policy
and requests an action first plus one explanatory sentence. The policy is an
explicit benchmark rule, not a claim about optimal combat in the downloaded game.

A response counts as valid only when all of these pass:

1. The model naturally terminates with EOS/role end; token-limit termination and
   unresolved diffusion masks are rejected.
2. Exactly two lines contain `ACTION: <allowed action>` and `REASON: <sentence>`.
   The reason has 3–40 words and ends with a period, as declared in the prompt.
3. The action follows the stated policy for that frozen case.

The evaluator does not prove grammatical correctness, explanation truthfulness,
gameplay optimality or general model quality. All output text and rejection
reasons are retained for review. Calibration selection must not be presented as
held-out quality/generalization evidence.

`measure_http.py --workload-file ...` cycles cases by offered-arrival index,
including skipped arrivals. Both systems use the same system/user messages:
diffusion applies its pinned server template, and AR renders its native template
through `/apply-template` before `/completion`. No raw-prompt fallback is allowed
if template rendering fails. Store exact requests, workload hashes and formats.

HTTP-completion APM remains available as an accounting diagnostic. The new
`valid_response_apm`, `valid_on_time_apm` and `valid_on_time_offered_fraction`
exclude invalid replies and include every offered arrival in the denominator.
Validation latency is included before the completion QPC. Failed/truncated
outputs are never silently discarded, queued or retried into successful samples.

## Candidate settings and readiness gates

The starting candidate is 64 output positions/tokens, 16 diffusion steps and
3 APM (20-second arrival deadline). These are candidate parameters until actual
CUDA and complete-response validation pass. The canvas/step configuration must
match a completed clean CUDA-reference batch, and critical inference-code hashes
must still match that batch. Revalidate larger canvases rather than extrapolate
the old 16-position checks.

The paired capture helper runs each owned server's standalone control first. It
refuses game capture if any response is invalid, any workload case was omitted,
or the baseline already skips arrivals/misses deadlines. Increase the fixed
output/step budget or lower the offered demand and repeat all calibration cases
in a new directory when a candidate fails. Do not alter results or retry only
failed requests. Render-only, model-only and concurrent runs must use identical
scene/response settings within each comparison.

Build and model timings must not overlap. New project builds/shader compilation
are isolated from model characterization. Packaging, actual foreground/viewport
checks and source/executable provenance precede claims of completed workload
integration. The native renderer-to-diffusion admission bridge remains separate.
