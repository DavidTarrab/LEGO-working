# Dream budget and sampling optimization

**4 December steering:** position count is static; diffusion pass count is a
future scheduling knob. Do not continue pass-count optimization or adopt 16 as
an optimized fixed default. Preserve the earlier joint search as development
evidence. The current canvas candidate is 32 positions, with 32 passes retained
as the reference operating point to compare against 64/32 at equal pass count.
Existing 32-position CPU references at 4/8/16/32 passes qualify the adjustable
pass interface; they do not select a preferred pass count. A schedule is chosen
before each request. Mid-generation schedule changes remain unqualified.

Backend comparisons must hold pass count fixed. Report canvas effects separately
from GPU reduction/transfer effects. Additional measurements at other pass counts
are characterization for later scheduling, not a new search for a fixed budget.

**Measurement amendment:** the first offered-load batch collected source/Git
metadata after its QPC origin. Roughly80ms initial setup could cross an arrival
boundary and change the subsequent skipped-case subset. Preserve that batch and
its correct QPC accounting. Snapshot source and prepare offered cases before
the origin, retain the native game's authoritative origin, and repeat only the
same three paired120s/48APM load trials. Bind this correction to the frozen
amendment and new client source hash; reuse unchanged numerical, ordinary timing
and single blind results. Do not reopen blind selection or adjust saved times.

Authorized 3 December 2026 after the interim game study. The 64-position,
32-forward configuration was a migration starting point. Preserve its binaries,
settings, qualification and measurements while selecting a better development
budget and investigating GPU-side confidence reduction. No new renderer
scheduling policy is part of this task.

## Budget development

`dllm/optimize_dream_budget.py prepare` freezes the existing dense-pair manifest,
all runtime/model hashes, source, candidates, case splits and selection rule.
Use Dream's actual publisher float32 schedule, preceding-row prediction,
Q4_K_M, full 29/29 offload, Flash Attention on, eight threads, graphs on, masked
readback and context/batch/microbatch 512. Launch a fresh owned server for each
position/step budget, since a Dream server binds its schedule at startup.
The historical LLaDA sweep's profile/attention defaults are not appropriate.

Screen positions 24/28/32/40/48/64 with 16/24/32 steps, excluding steps greater
than positions: 16 candidates. These include comparisons that change positions
alone and comparisons that also change refinement count. Keep those effects
separate. Run all 18 known calibration states once per candidate after a retained
warmup. Store every text, full canvas, EOS/format/explanation/policy evaluation,
schedule, logical readback bytes and diagnostic latency. Quality failures remain
outcomes. Screen timings select confirmation candidates; they are not final
performance estimates.

Generate 54 balanced development and 96 balanced blind states with seed
2026120301 before any outputs. Exclude every health/distance pair from previous
controlled workloads, and keep the existing common prompt/examples. State
disjointness does not make the task itself uninspected or establish open-ended
quality. Do not query blind responses during tuning.

Confirm the 64/32 reference plus up to three fastest alternatives that complete
every calibration response and retain every reference-correct calibration case.
Freeze this shortlist and three deterministic rotated/reversed condition orders
before development outputs. Run all 54 development states per cell; retain
per-round means and verify exact repeated canvases. Choose the fastest candidate
that completes all states and retains every reference-correct development case
in every repetition. A reference-quality preservation rule does not establish a
95% quality target. If no alternative passes, retain the reference and report why.
Freeze the selected configuration before one blind evaluation; do not retune on
its outputs. Further repetitions and offered-load/game controls are separate.

## Compact prediction research

The 3–4 December development continuation adds nine lower-step candidates
(28/32/40 positions with 4/8/12 steps) before blind access. It then evaluates the
remaining calibration-passing frontier on all 54 development states. The strict
casewise rule and its failed shortlist outcomes are retained. A separately
declared development amendment requires full contract completion and no lower
aggregate score than the reference, preferring the highest development score
and then the fastest tied configuration. It discloses individual lost/gained
cases; this is development tuning, not a changed blind target. The selected
candidate is 32 positions/16 steps: 50/54 correct, all 54 contract-complete,
versus 42/54 correct and 50 contract-complete for 64/32. It gains nine cases and
loses one reference-correct case. No tested setting establishes a universal
position-count optimum or a blind 95% quality result.

Before blind outputs, a deployment acceptance rule additionally requires all 96
selected replies to reach EOS and finish the two-line sentence structure, with
correct/contract-complete counts no worse than the frozen 64/32 reference.
Failure rejects deployment and is retained; do not retune on those outputs.
EOS/structural finish, exact prescribed-reason format and policy correctness are
separate measurements. In particular the four rejected reference development
replies reached EOS with finished sentences, but used an invalid prescribed
reason and a wrong action. They are not length truncations.

Investigate reducing each requested logit row on the GPU to its lowest-index
argmax token and float64 confidence, copying back only compact predictions.
Preserve the original model graph, arithmetic, quantization, position shift and
transfer schedule. Use a separate executable with unchanged primary DLLs and
default to the CPU reference path. Validate actual GPU output tensor ownership,
layout and completion; never interpret an arbitrary host pointer as device data.

Parallel GPU reduction changes floating-point summation order and the exp
implementation. Treat it as an explicitly qualified numerical implementation,
not an assumed bit-exact probability operation. Test real CUDA logits against
the CPU float64 reference, retain close-boundary diagnostics, and fall back to
reference row readback when confidence uncertainty could alter transfer ranking.
Check full output canvases across calibration/development and selected budgets,
raw/rendered prompts, deterministic repeats and pause/stop/recovery. Retain all
divergences. Never promote a candidate on a timing result before its output and
control gates pass. Keep a CPU callback control to distinguish callback overhead
from sampler/transfer changes. Record actual and logical transfer accounting,
fallback frequency, GPU reduction time and total request wall time separately.

Compile only outside timed runs. No game, second model, profiler or build may
overlap ordinary timings. New helpers use durable status, new output directories
and owned cleanup. The pending 64/32 game continuation is historical baseline
work; do not silently apply a new budget or executable to its frozen matrix.
