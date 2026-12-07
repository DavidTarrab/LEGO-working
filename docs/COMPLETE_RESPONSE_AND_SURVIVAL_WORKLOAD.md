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

The current held clock is 16:00. Upstream spawns new zombies only at night, so
this preset must be described as a daytime landscape/rendering workload, not a
validated AI combat scene. Record observed pawn counts. A distinct night/AI
preset needs separate population, warmup, stationarity and repeatability checks.

Source review found that upstream `GetRealSecondsTillSunrise` divides by
`TimeScale`; the benchmark freezes that value at zero. Preparation now applies
a hash-checked guard returning `MAX_int32` when the clock is frozen, while
preserving the original calculation for positive rates. Its patched source hash
is recorded and required by packaging. Earlier v1/v2 archives remain preserved
and should not be used for the new checks; a guarded archive must be rebuilt
after model timings finish. This patch does not by itself validate HUD behavior.

## Response contract and workload

`dllm/workloads/fighter_action_reason_v2.json` freezes six policy-calibration
states, including health/range boundaries. Version 1 remains preserved for the
first failed calibration. Version 2 states health in points and gives an ordered
policy with unambiguous input variables. The prompt declares a simple policy
and requests an action first plus one explanatory sentence. The policy is an
explicit benchmark rule, not a claim about optimal combat in the downloaded game.

A response counts as complete under evaluator 3.0 when these pass:

1. The model naturally terminates with EOS/role end; token-limit termination and
   unresolved diffusion masks are rejected.
2. Exactly two lines contain `ACTION: <allowed action>` and `REASON: <text>`.
   Labels/action are case insensitive and surrounding line whitespace is ignored.
   The reason has at least three words and ends with a period; a repeated terminal
   period is rejected. This is a structural check, not proof of a valid sentence.

Policy-correct completion additionally requires the action to follow the declared
rule. Requested 3–40-word style compliance is another recorded field. Multiple
sentences or an overlong but finished answer do not become truncation. Neither
word count nor a final period establishes grammar or explanation accuracy.

The evaluator does not prove grammatical correctness, explanation truthfulness,
gameplay optimality or general model quality. All output text and rejection
reasons are retained for review. Calibration selection must not be presented as
held-out quality/generalization evidence.

`measure_http.py --workload-file ...` cycles cases by offered-arrival index,
including skipped arrivals. Both systems use the same system/user messages:
diffusion applies its pinned server template, and AR renders its native template
through `/apply-template` before `/completion`. No raw-prompt fallback is allowed
if template rendering fails. Store exact requests, workload hashes and formats.

HTTP-completion APM remains available as an accounting diagnostic.
`complete_response_apm` and `complete_on_time_apm` count structural completion;
`valid_response_apm`, `valid_on_time_apm` and `valid_on_time_offered_fraction`
also require policy correctness. The offered fraction uses every offered arrival.
Validation latency is included before the completion QPC. Failed/truncated
outputs are never silently discarded, queued or retried into successful samples.

## Candidate settings and readiness gates

The initial candidate was 64 output positions/tokens, 16 diffusion steps and
3 APM (20-second arrival deadline). It failed response calibration. The next
candidate is 64 positions, 64 steps and 1 APM (60-second deadline), selected for
readability after screening 32 and 64 steps. These remain candidate parameters
until actual
CUDA and complete-response validation pass. The canvas/step configuration must
match a completed clean CUDA-reference batch, and critical inference-code hashes
must still match that batch. Revalidate larger canvases rather than extrapolate
the old 16-position checks.

The paired capture helper runs each owned server's standalone control first. It
refuses game capture if any response is structurally incomplete, any workload case was omitted,
or the baseline already skips arrivals/misses deadlines. Increase the fixed
output/step budget or lower the offered demand and repeat all calibration cases
in a new directory when a candidate fails. Do not alter results or retry only
failed requests. Render-only, model-only and concurrent runs must use identical
scene/response settings within each comparison.

The completion gate permits investigation of contention despite policy errors.
It does **not** certify task quality or paper readiness: all incorrect decisions
remain in the denominator of policy-correct on-time APM. Explanation review and
an independently frozen held-out workload remain necessary for a useful-output
claim. Freeze evaluator and workload versions before the final experiment matrix.

## Calibration results and scoring changes

`complete-response-pilot-01` used the original v1 prompt at 64 positions/16 steps
and 3 APM. Both systems completed six HTTP requests, but the original scorer
accepted zero diffusion responses and two AR responses. Diffusion contained
malformed wording/contradictions; AR ended naturally but repeatedly chose the
wrong action. Identical AR answers from native chat, rendered completion and a
CPU diagnostic did not identify an API-path or GPU-specific defect.

`response-v2-screen-01`, at clean source `c3bf1ed`, tested all six cases once per
configuration without paced arrivals. The original in-process scorer was case
sensitive and applied a 40-word limit to completion. Its accepted counts were
1/6 AR, 4/6 diffusion at 32 steps and 3/6 at 64 steps. These raw results are intact.
Evaluator 3.0 was written **after observing these calibration outputs**. Separate
derived rescoring finds 6/6 structurally complete outputs for each configuration,
with correct actions in 5/6 AR and 4/6 for each diffusion configuration. These are
post hoc engineering diagnostics, not preregistered or held-out quality evidence.

The 32-step output includes garbled wording such as “the 1 applies”; this illustrates
why passing a structural parser is insufficient. At 64 steps the six outputs
read as finished replies, but health/range reasoning still contains false claims,
including treating health 26 as at most 25. More steps did not fix those decisions.
All texts and policy errors must stay visible in selected evidence. The 64-step
screen took approximately 32.7–33.4 seconds per diffusion request; reciprocals
of these times are not achieved offered-load throughput.

The survival project is packaged with the capture plugin. Runtime scene/camera,
foreground, load and residency checks remain required before any larger-scene
performance claim. Build success alone does not satisfy those checks.

The [selected calibration evidence](results/response_calibration_2026-12-01.json)
includes all 18 output texts, original evaluations, separately derived evaluator
3.0 scores, source hashes and raw-file hashes. No failed case was removed.

Build and model timings must not overlap. New project builds/shader compilation
are isolated from model characterization. Packaging, actual foreground/viewport
checks and source/executable provenance precede claims of completed workload
integration. The native renderer-to-diffusion admission bridge remains separate.
