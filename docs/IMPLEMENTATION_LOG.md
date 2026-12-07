# Diffusion implementation record

### 6 December: consolidated scheduler handoff and pause-granularity clarification

Created [scheduler implementation handoff](HANDOFF_2026-12-06_SCHEDULER.md),
covering user priorities, tooling/environment, source map, artifacts, known build
limits and focused implementation/measurement order. Updated the agent entrypoint.
The earlier diagnostic worker already pauses within a forward at synchronized
layer/eight-node boundaries with graphs disabled. Those hooks have not been
composed with the current GPU editing callback and game gate, which still admit
whole forwards. Porting that mechanism is the first recommended scheduler step;
newly submitted rendering can currently overlap a forward already admitted.
No source behavior change, new experiment or performance claim in this update.

### 6 December: actual Dream dialogue controller and naive game-aware admission

Connected the persistent native Dream editor to the survival-game controller
through async loopback editing requests. Existing frame/RHI/GPU-fence observations
are published to a per-game mapping/event; scheduler policy controls a whole-
forward worker gate. Actual zero-transfer steps require no admission. No new
forecast, duration-fit rule, adaptive pass selection or early edited output.

Four live-game checks complete one fixed 24-pass/96-position example, with 22
actual forwards each, all exactly matching standalone canvases/IDs/text. Idle 0
and inter-frame 1 observe clear game GPU/RHI state; unrestricted 2 admits 12/22
while busy. No intra-frame benefit, frame-time result or deadline success follows.
Wrong-session 400, pause/hold/stop 409 during admission wait, same-worker real-game
recovery and post-game refusal pass. Full source/model/DLL settings remain intact.

Fixed a real integration bug: startup-world cleanup closed the publisher before
the landscape loaded. Publisher ownership now follows the engine module.
Compile/API failures and failed game01/02/03 remain preserved. Native build01
passes existing fixtures; Unreal editor/game builds and staging succeed. Duplicate
debug-symbol copying exhausted disk, so staging omitted debug files/archive copy;
original symbols/models/raw data/old packages remain intact. Tight storage and
mutable staged-game artifact are documented. Builder archive/protocol provenance
is checked without rewriting the measured manifests.

See [guide/results](DREAM_GAME_INTEGRATION_2026-12-06.md) and
[current handoff](HANDOFF_2026-12-06_GAME.md). Existing 102 Python, 29 JavaScript,
two trace tests, 25 PowerShell parses and native fixtures pass. No new test
framework was added. Public evidence is metadata-only; all dialogue/raw logs stay
private. This is a naive functional scheduling milestone, not a paper benchmark.

### 6 December: source review of game headroom prediction and admission

Traced original public LEGO7f99039 and maintained Windows3ae733b. The original
predictor forecasts aggregate post-frame headroom from three previous windows
using online linear RLS/.98; NewLlama consumes it for layer-skip adaptation.
Maintained AR admission does not call this forecast. It uses tracked frame,
GPU-fence and RHI state, plus calibrated inference-chunk maxima and a0.05ms
outside-frame fit margin. The intra-frame branch has no predicted gap-length
test. Dream remains outside this game-controlled path. Source review only:
no new capture, forecast-accuracy result, code change or test harness. See
[findings](LEGO_GAME_GPU_PREDICTION_2026-12-06.md) for call sites, limitations
and the distinction between aggregate headroom and contiguous GPU gaps.

### 6 December: official GPU editing reference and quantized-weight comparison

User requested a focused prototype investigation without unnecessary harnesses.
Added one small runner around the unmodified publisher GPU model/generator.
Original BF16 weights fit entirely on GPU (14.23 GiB allocated after loading).
A streaming loader avoids a confirmed Windows safetensors/PyTorch storage
access violation. Original weight hashes match the pinned download manifest.

Executed72 comparison responses: ten cases/two recipes on official original
BF16, official GGUF-dequantized BF16 and native Q4; eight original96-pass
follow-ups; four fixed-suffix edits using the adapted publisher token hook.
Official original weights also produce malformed repetition. Dequantizing the
same Q4 weight source into that official generator causes other wording failures;
there is no demonstrated single native bug explaining all bad outputs. Entropy
often copies source text. High passes and fixed suffixes do not establish a
reliable tone-editing fix. Counts and all unfavorable outputs remain available.

All ten native origin24 canvases reproduce the preceding sweep. No native build,
serving default, primary manifest or weight file changed. No EOT constraint,
revision or deadline/game policy was implemented. Validation is focused Python
compilation, actual GPU runs, loaded-weight/name checks and publication/diff
checks. See [investigation](DREAM_OFFICIAL_EDITING_2026-12-06.md) and updated
handoff. Full inputs/outputs stay private; published evidence is metadata-only.

### 6 December: user-requested ten-entry diffusion-pass sweep

Frozen source93ba2e2 executes10 predeclared short/medium Saria entries at
4/8/16/24/32/64/96 scheduled passes on the same persistent GPU editor. Within
each entry, official-template prompt, origin/.6/.95, seed11, editable mask and
positions stay fixed. One sample per cell, no retries or output selection.
All70 responses are retained:67 nonempty, three empty and two source copies.
The original plus seven responses for each entry gives80 displayed cells.

Every canvas/transfer/work ledger and decoded output ID passes; all sampling
stays on GPU without full-logit D2H. Saved audit rerun is identical, source and
model/runtime hashes match, and the owned server closes cleanly. More passes
do not consistently improve the inspected text; factual drift, malformed wording
and lost instructions persist. This is qualitative development evidence, not
an accuracy score, balanced timing result or new game-scheduling milestone.
See [sweep report](DREAM_DIALOGUE_SWEEP_2026-12-06.md), its metadata-only evidence
and private `runs/dream-dialogue-sweep-20261206/study-01/comparison.md`.

### 6 December: bucketed editor and publisher-informed GPU setup correction

Added a separate native Dream editor with source IDs, editable masks, protected
tokens, identity/no-forward behavior and16/32/64/96 buckets on one loaded model.
Initial greedy fixed-EOS qualification passes30 rows across CPU confidence,
CUDA-verified and CUDA-production modes, plus controls. Short accepted edit:
“You're late, Link!” Longer edits initially return empty or unchanged text;
all attempts and launcher failures are preserved rather than called quality wins.

User requested online setup investigation and GPU-only routine development.
Publisher infilling uses origin, temperature0.6, top_p0.95 and masked padding;
author guidance also identifies low-randomness all-EOS failures. Implemented GPU
nucleus/entropy sampling and reproducible origin transfers in an isolated editor.
No full logits return to CPU on stochastic rows. Independent76 CUDA sampling
fixtures pass; no Torch RNG/full-model output equivalence is claimed. Corrected
high-level dialogue helper applies the official chat template. Low-level greedy
helper and archived source remain for numerical regression.

Eleven-condition setup ablation retains five empty outputs and unfavorable
copies/repetition/gibberish. Subsequent six predeclared origin requests on one
longer passage are all changed/nonempty, with exact same-seed repeat. Four GPU
buckets and pause/hold/resume, stop409/recovery pass. Fresh default demo11 also
works. Grammar/factual preservation remain unscored and imperfect; these are
development examples, not general accuracy or balanced latency results.

Saved audits rehash source/build/model/runtime bytes and check43 legacy and25
new setup/control responses, excluding empty outputs as usable. Original active
manifest, native references, compact worker, DLLs and weights are unchanged.
No deadline finalization or game-controlled editor admission is implemented.
See [results](DREAM_EDITOR_RESULTS_2026-12-06.md) and
[current handoff](HANDOFF_2026-12-06_EDITOR.md). Checks pass:102 Python,29
JavaScript, two trace tests,25 PowerShell parses, compileall and publication/diff
checks; native units and selected staged metadata hashes are recorded separately.

### 6 December: private Saria dialogue workload and deadline-first direction

The user replaced the primary APM/fighter benchmark direction with occasional NPC
dialogue edits, comparing Dream scheduling against Dream itself. Accuracy is
deferred for initial performance engineering. Two proposed compute controls are
predictive pass allocation and deadline-triggered finalization; neither is a new
implemented scheduler or usable early-return path yet.

Downloaded the English USA original-N64-attributed fan text-dump mirror. The
original host is suspended and exact ROM revision/mirror lineage is unverified.
Private parsed script contains2,159 message cells. Curated25 Saria entries yield
50 angry/sad rewrite requests, with source offsets/hashes, manual attribution,
fixed choice labels and two explicit source-spacing defects. Full script/prompts
remain ignored; only metadata and source-selection hashes are published.

Final private dataset is `local/datasets/oot-saria-20261206-04`; the audit in
`runs/saria-dialogue-20261206/preparation-audit-01.json` verifies all hashes,
prompt reconstruction and current Dream tokenizer bytes. Unique source lengths
are6–62 tokens (mean18.12); prompts124–182. Two originals exceed the old32 canvas;
do not truncate or silently reuse that output limit. No inference ran, no output
canvas was selected, and native editing/finalization remain next work. Source
preparation checks and five synthetic parser/selection tests pass. Earlier failed
download01 and intermediate preparation03 are preserved. See
[workload notes](SARIA_DIALOGUE_WORKLOAD_2026-12-06.md) and
[handoff](HANDOFF_2026-12-06_DIALOGUE.md). Active model/native/DLL/weight bytes are
unchanged. Previous APM/quality data remain historical regression evidence.
Checks pass:96 Python tests,29 JavaScript tests, two trace tests,24 PowerShell
parses, publication scan and diff check. Metadata-only artifact hashes and the
builder/selection bytes are verified against the staged Git blobs before commit.

### 5 December: independent Dream budgets and exact unused-forward elision

The user asked whether computation can also be reduced. The isolated Dream
worker now validates positions/passes independently (1..2048), preserves the
publisher transfer schedule and omits forwards whose zero-transfer predictions
are unused. At unchanged32/32 the default executes31 calls; diagnostic first-step
probes retain32. Actual work indices/counters are explicit, while logical steps
and cooperative checkpoints remain intact. Original native files, DLLs, weights,
precision, attention and Qwen settings remain unchanged.

Build01 and study03 pass:384 qualification rows, all168 known32-position outputs
identical,72 mixed-budget rows, three independent actual-logit probes and full
pause/hold/resume/stop/recovery. Diagnostic24/32 works with23 actual forwards but
only15/18 calibration decisions correct versus16/18 at32; keep32 active. Six
balanced ordinary rounds/108 timed replies give1916.10/1912.82/1855.21 ms for
old/new-preserve/new-elide. Elision alone saves3.01%; overall3.18%. Independent
audits rehash outputs, QPC/CPU arithmetic, runtime/models and measured source.

See [results](DREAM_COMPUTE_REDUCTION_RESULTS_2026-12-05.md),
[protocol](DREAM_COMPUTE_REDUCTION_PROTOCOL.md) and
[handoff](HANDOFF_2026-12-05_COMPUTE.md). Raw root is
`runs/dream-compute-20261205`; failed startup01/02 remain preserved. Source roots
are explicitly bound before imports after diagnosing embedded Python's pinned
project path. A frozen441 physical-source snapshot permits historical re-audits
after integration. Activation and actual serve-smoke statuses are saved separately.
Atomic activation01 and actual serve-smoke02 pass, including31/4/8/16/31 actual
Dream forwards, unchanged Qwen IDs and zero prompt-cache reuse. Failed smoke01
omitted the process-local cache helper and stopped before model launch; its
records remain intact. Eight unchanged Python files needed physical LF alignment
after integration; no Git content changed. Maintained-root audit03 reproduces
audit02 byte for byte. All owned servers close after checks.
Portable checks:91 Python,29 JavaScript, two trace tests,24 PowerShell parses.
No new game/APM/renderer-admission or fresh quality result is claimed. The95%
target remains unmet. Selective vocabulary projection remains a separate candidate.

### 4 December: resumed static-canvas study; client-clock correction

The user resumed and clarified that positions stay static while pass count is a
future scheduling knob. The activated baseline is 32 positions with 32 retained
as the reference/default pass count, superseding the historical joint-search
winner 32/16. The compact GPU implementation passes 1,005 CPU guard, eight
schedule and 12 real-CUDA-row fixtures, with 16 invalid-input checks. All four
model paths match 18 original 64/32 and 72 candidate 32/32 reference canvases.
A mixed 4/8/16/32-pass server matches 144 requests and passes controls.

Six balanced ordinary rounds complete 216 responses at unchanged 32 passes.
Generation falls 2,367.37 to 1,901.91 ms; worker CPU work 18.888 to 1.901
CPU-seconds; accounted output D2H 661.174 to 6.496 MB. The single fresh blind
evaluation finishes 96/96 replies for every system: Qwen 85, original Dream 84,
candidate Dream 87 correct. GPU candidate outputs match all 96 CPU canvases.
The candidate gains four and loses one original-correct case. All systems fail
the separate 95% point target. No game or admission claim follows.

The initial load trials exposed source/Git metadata work after the arrival
origin, about 80 ms before first dispatch, enough to change the skipped-case
phase. Two fake-clock regressions fail before and pass after moving this setup
before the clock, while preserving the native game's origin. Original records
remain intact. Three corrected paired 120-second trials at 48 offered APM give
both systems 24 completed / 21 useful on-time APM on average, with zero deadline
misses. Independent audits verify raw rows/logits/QPC/CPU/ledgers/frozen hashes,
and identical offers before/after the declared measurement amendment.

All activation gates pass. The private primary manifest is atomically replaced
with the original bytes backed up; actual default Dream/Qwen serve-context
smoke passes. Qualified schedules are selected before requests, with positions
fixed. New controls include configuration hashes, audited-study argument
bindings, portable summary/plot tools and a preserved-client comparison audit.
All 86 Python, 29 JavaScript and two trace tests pass. Read the
[detailed results](DREAM_STATIC_CANVAS_RESULTS_2026-12-04.md) and
[current handoff](HANDOFF_2026-12-04_RESUMED.md) before further experiments.

### 4 December: user-requested graceful stop during Dream optimization

The user requested an immediate graceful stop and a handoff. The owned worker
acknowledged a synchronized pause after nine steps, then stop; its active
completion returned 409 and normal cleanup closed the process. The supervising
chain exited. No model/profiler/compiler/sampler remains running. No ordinary
timing, offered-load or blind stage began. Raw cancellation/status files are
preserved as incomplete, with a separate user-interruption explanation.

Development screened 25 distinct budgets and checked 18 viable configurations
on 54 states. The frozen quality-first candidate is 32 positions/16 passes:
50/54 correct and 54 contract-complete at about 1.015 s, versus 42/54 correct
and 50 contract-complete at 64/32. It gains nine cases and loses one previously
correct case; strict and aggregate development tracks remain explicit. The
96-state blind split is untouched. Active settings/manifests remain 64/32.

The isolated CUDA reduction compiled against unchanged primary DLLs and passed
real-GPU and CPU guard unit checks. Its 64/32 model qualification fully passes.
At the selected budget, CPU, callback-control and full GPU verification pass
72 complete reference canvases; production GPU mode is interrupted after 31
completed responses. The whole selected qualification is not a pass. No new
ordinary sampler speedup, APM, game improvement or admission policy is claimed.

All-row confidence fallback still copies unnecessary data. A targeted-row
follow-up with a conservative guard and conditional-bound property fixtures
exists only as an ignored, untested draft. Preserve that distinction. Exact
resume order, current build/commits, failed build records, gate paths, acceptance
rules and next steps are in [the new handoff](HANDOFF_2026-12-04.md). Resume
experiments only after the user's next prompt.

### 3 December: interim game findings, independent reproduction and handoff

The [game measurement report](GAME_CONTENTION_MEASUREMENTS_2026-12-03.md) publishes
two complete matched ordinary rounds, the eight-session clean standalone GPU
matrix, two game-load probes and the isolated native state-signal benchmark.
AR achieves 48 completed / 40.25 useful on-time APM; Dream 10.02 / 2.69 at the
same 48 offered APM/five-second deadline. Mean co-run service is 479.56/5,426.77 ms
and case-adjusted slowdown 2.243×/2.271×. Active frame p99 is 17.574/28.695 ms.
Unequal GPU duty, known calibration quality, AI simulation during different focus
waits and only two repetitions remain explicit limits. No new scheduler exists.

Portable ordinary summarization and independent raw-row auditing reproduce all
selected numbers from unchanged raw inputs, including 521 responses, QPC
arithmetic, IDs, quality and offered ledgers. The final public GPU summarizer also
reproduces all selected numerical fields of the eight traces. New profile-window
audits reuse existing genuine frame/focus gates. Frozen whole-round selection
supports the continuation without rewriting the original failed batch. Changed
capture metadata/audit files must be explicitly hash-bound; unrelated changes
are refused. Protected primary runtime/model/source bytes are unchanged.

The historical Dream report/JSON now disclose 1,858 CUPTI graph/node-ID errors
in its graphs-on node trace. All earlier numerical fields are preserved, verified
against Git. Ordinary timings/manual pause evidence did not use Nsight. The
clean replacement method uses graph-level replay and separate replay-disabled
kernel diagnostics, not a cross-instrumentation replay-speedup estimate. Each
Dream diagnostic forward includes one kernel longer than 4 ms, despite a much
smaller pooled kernel percentile; threshold audit retains the evidence.

The interrupted third round and combined CUDA/graphics measurements remain
pending physical Administrator UAC. The user authorized unattended work while
away; UAC/security settings were not bypassed. Latest checks pass 69 Python,
29 JavaScript and two trace tests, eight negative real-layout selection checks,
26 PowerShell parses and publication/diff checks. The new handoff supersedes obsolete v4/game
qualification instructions in the prior checkpoint. Selected data and figures
contain portable evidence; weights, licensed assets and raw logs stay private.

### Dream execution characterization complete: 2 December

The [scheduler-design measurement report](DREAM_EXECUTION_MEASUREMENTS_2026-12-02.md)
records 216 timed requests/6,912 steps across six counterbalanced rounds,
separate GPU traces and range logging, 24 input-shape samples, 1,600 idle
transport calls and 210 pause trials. All six configurations match all 18
calibration canvases; finer stop/recovery passes. A separate audit checks 852
retained responses, four initial shape references, 212 holds including
qualification, and unchanged active primary model/runtime hashes. The diagnostic
worker links identical primary DLLs; primary native files/configuration stay
qualified. No game experiment or new scheduling policy was implemented.

Primary mean generation is 2,412.66 ms. Layer/eight-node checkpoints cost
+2.59%/+3.83% versus primary; disabling graphs costs +2.82%. Separate profiled
GPU range p50/max is 2.300/5.109 ms (layer), 0.500/5.336 ms (eight nodes), versus
whole-forward p50 ~68.12 ms. The final projection remains ~5 ms; masked readback
does not save GPU head computation. CPU sampling is ~7% of generation. Fresh
HTTP idle median ~15 ms was isolated from backend responsiveness: persistent
direct median is 0.096 ms; repeated pause median is 1.402 ms for layers and
1.080 ms for eight nodes, but long control tails remain. No hard frame bound or
quality/APM claim follows.

Raw root: `runs/dream-execution-20261202/`. Selected profile02 replaces preserved
incomplete profile01 after PowerShell misclassified profiler/export stderr
progress as fatal. An owned orphan NVML sampler was cleaned up with an ownership
record; OS file redirection fixed supervision. Ordinary data were preserved
without repeating. Report/JSON/SVG/PNG include provenance, individual rounds,
exclusions and limits; HANDOFF has exact resume context. All GPU jobs ended.
58 Python, 25 JavaScript and two trace tests, plus PowerShell/publication/
whitespace checks pass. Next is user design review, then actual game-gap/control
measurements before renderer-admission claims.

### Dream/Qwen replacement complete: 2 December

The new dense primary pair is converted, GPU-qualified and activated. Both have
7,615,616,512 parameters/339 exact-verified original tensors, matched stockQ4_K_M
withoutimatrix, actual29/29CUDAoffload and FlashAttention enabled. Both18/18
calibration replies fullyformed; Qwen15/18 and Dream16/18 policy-correct. Native/HF
and shared input IDs allmatch. All18 Dream full/masked canvases, retained-logit
sampler/preceding-row alignment/schedule, repeats, pause/hold/resume, cancellation,
recovery and invalidbudgets pass. ARallcache_n0. Primaryservepath selects both
newmodels and cleansup normally. NoGPU/model jobs remain. Detailed settings,
hashes, source d290359 and selected evidence are in DREAM_QWEN_MIGRATION.md.

Calibration latency214.4ms/2406.2ms is diagnostic, not achievedAPM oroldpair
speedup. Sampled device memory5554/5720MiB includes background/startup and is not
proof ofsimultaneousgamefit. No fresh blind test, gamecapture orrendereradmission
was run. The old MoEpilot is superseded. The final activation derives shared-ID
agreement after both stages; provisional per-AR metadata is corrected without
changing original rawqualifications, models, requests, IDs or scores.

### Dense primary pair migration authorized: 2 December

The user replaced the primary MoE/Llama pair with Dream7BInstruct and
Qwen2.5-7B-Instruct to focus on scheduling without expert routing. Original
snapshots are pinned and verified by LFS/Git hashes. New code supplies direct
dense tensor-conversion checks and matched stock Q4_K_M; architecture-specific
Dream prediction-row shift, mask/EOS and publisher timestep schedule; independent
actual-logit/full-readback/control qualification; and a hash-bound primary
activation/serve manifest. Old results stay historical, and the old MoE UAC
launcher is disabled. See DREAM_QWEN_MIGRATION.md for limits and reproduction.
Download/build/actual migration gates are in progress at this source checkpoint.

### Corrected game fully qualified and capture plans prepared: 2 December

v7 passes fresh minimized-start, foreground success, intentional focus loss,
visual inspection and100/150/200% load checks. All four scene logs have zero
errors; input processing is disabled; actual1920x1080/219actors/7pawns/original
GameMode are verified. Coarse mean GPU utilization34.19/43.49/56.83%, notFPS.
Portable scene/asset-repair hashes are published without licensed images/assets.
Frozen04/heldout03 prove unchanged original model service and reproduce every
original192 ID/text/score; quality remains91/96versus76/96, both fail95%, notnewn.
Post-run audit confirms all3240AR cold-cache replies,1249native35/35 masked
replies and exact per-case repeats in the completed matrix. New full/pilot
plans02 bind v7; pilot is one48APM pair selected before frames. Elevated ETW/
foreground readiness is pending. No game FPS or renderer-admission result yet.

### Navigation repair confirmed in packaged startup: 2 December

v5 resave and v6 editor-default preload did not fix the four foliage navigation
errors; both raw diagnostics remain, and the ineffective preload was reverted.
Read-only probe03 found bCreateOnClient=false on all four existing objects,
with bGatherConvexGeometry=false. The new repair backs up all targets before
mutation, enables client retention, preserves geometry settings and records all
hashes. Build guards require the successful repair and exact assets/script.
v7 built and passed minimized-start rejection with zero NavCollision errors and
zero duplicate-axis warnings. Fresh positive/scene checks are pending user
readiness. No FPS or renderer-admission claim follows. The private raw roots,
failed optional-plugin/reflection probes and reproduction steps are in the
results report/runbook; licensed assets remain unpublished.

### Completed standalone matrix and corrected game build: 2 December

The detailed [controlled baseline report](CONTROLLED_BASELINE_RESULTS_2026-12-02.md)
and selected portable JSON/SVG/PNG record all 30 corrected 120s trials:
4,489/4,489 complete natural-EOS responses, no completed-request deadline misses,
and full coarse-device telemetry coverage. Useful APM at offered 12/48/96/192/384
is AR 11/44/88/176/175.17 and diffusion 10/40/38.83/39.65/44.37 (three-trial means).
Skipped offers remain losses; this periodic no-queue grid does not estimate
maximum hardware capacity. Frozen03 source ac5e980 is an explicitly verified
continuation of the original pre-test service. Repeated 192 held-out outputs
match exactly; they are not new independent samples. The original quality result
remains AR 91/96, diffusion 76/96; both fail 95%. A previously frozen six-example
calibration at 1024 context scored 17/18 and 16/18 and was rejected before any
successor held-out access. No primary model/prompt/budget was retuned.

v4 survival foreground and visual/load qualification passed at actual 1920x1080,
219 actors/seven pawns, original Landscape_Map/GameMode and 100/150/200% scales.
These are scene/coarse-load checks, not FPS or unrestricted contention results.
Input review found firing/jumping could still change the scene during focus
clicks. Source f08fbb3 disables controller/pawn input processing and makes the
scene/plan gates require its actual metadata field; matching model controls now
check all request settings. Exact-hash patches remove contradictory gamepad
axis mappings. The first v5 build failed before compilation under the sandbox
profile; its logs remain. A normal-profile retry successfully built/cooked/
packaged v5. Four backed-up foliage assets were explicitly resaved with
IgnoreChangelist and a four-of-four check; runtime NavCollision resolution still
requires inspection. Fresh same-package minimized/foreground/scene gates are
required before capture. No renderer-controlled diffusion admission exists.

### Controlled baseline: 2 December active implementation

Original held-out evaluation `controlled-heldout-01` completed all192 naturally
terminated, fully formed replies: AR91/96 accepted (94.79%), diffusion76/96
(79.17%). **Both fail the frozen>=95% target**; no model, prompt, canvas or target
retuning follows. These are negative-quality service results, not a qualified
equal-quality baseline.

The first matrix retained six drained cells before a planned stop for per-rate
order repair: global balancing had left48APM native-first in all rounds. Saving
STOP status hit a Windows file-sharing error; stderr/process failure and the
original status snapshot remain. Matrix-01 is excluded from the final complete
matrix. The planner now alternates order within every rate; atomic JSON retries
transient sharing errors and exposes permanent failures. Actual Windows handle
tests pass. The reporting CSV-name mismatch was also fixed before restart.49
Python tests cover order, metadata failure/recovery and actual client/report
layout. A continuation freeze proves unchanged pre-test service/settings and
requires exact repeats of original IDs/content/scores before restarting. Repeats
are not additional independent quality samples.

Direct-worker Nsight diagnostic `native-graph-profile-02` observes1,130 inference
kernel records and103CUDA graph launch calls over three35-step requests. Actual
replay is established in this separate profiled run. Profile-01 traced Python
startup only and is explicitly excluded for inference claims. Profiled times
never enter performance results.

The repeated original and controlled-language canvas screens retain every tested
configuration. On the common three-example controlled-language track, 35/35 and
64/64 both accept 16/18 calibration cases per round; 35/35 takes about 1.111 s,
64/64 about 2.197 s. 32/32 accepts 14/18, 40/40 14/18, 48/48 15/18 and 35/24
15/18. The 40/48 configurations each have a natural-termination failure. This
selects **35 positions / 35 steps**, without asserting the held-out quality target.
Raw evidence: `controlled-three-shot-canvas-01`, clean `0729f05` at launch.

The original zero-example controlled prompt exposed AR decision errors: newly
matched Q4 accepts 9/18, the old imatrix artifact 12/18, and original BF16 with
partial GPU placement 13/18. These are calibration diagnostics, not matched timing
comparisons. Three shared worked examples, chosen from calibration only, improve
AR to 18/18 while diffusion gives 16/18 at 35/35. The common three-example track
is additional to the preserved original v2 and zero-example v3 tracks. Both models
receive the same examples and policy; there is no constrained decoding. Six full
examples exceed the common 512-token context and were excluded before inference.
All 96 held-out states remain unqueried at this checkpoint; >=95% accepted is the
predeclared target, and a failure must remain a failure.

`controlled-ar-qualification-02` passes all 18 exact HF/native template/BOS checks,
repeated raw output IDs and `cache_n=0`. Both attention settings accept 18/18;
Flash Attention on is selected (about 211 ms versus 234 ms in this calibration).
`native-attention-calibration-01` observes enabled/disabled attention in startup
logs: on accepts 15/18, off 16/18, with little latency difference; retain off.

The first two selective-output graph modifications were **rejected**: pruning
projection rows changed outputs, and post-projection GGML row selection caused
invalid indices. The accepted adaptation leaves the full upstream graph and CUDA
kernels unchanged and copies only requested contiguous logits ranges to their
original host offsets. CPU and CUDA copy probes are bit-exact against full
readback. `encoder-output-validation-03`, clean `5d94c39`, matches every stock
35/35 calibration canvas ID for full/canvas/masked modes, including actual-logit
sampler, rendered/raw and synchronized controls. Masked mode gives about 942 ms
versus 1,028 ms full readback on that shorter prompt; this is diagnostic, not the
final paired performance result. Stock DLLs were restored after an early build
output-path error; new builds are isolated and all historical hash-bound gates
remain historical. Failed directories and the restoration record are preserved.

Publisher/native CPU F32 probes match 24/24 choices, max probability difference
2.57e-6 and max logit difference 2.48e-5. Original AR tensors and BF16 conversion
are exact before stock uncalibrated Q4_K_M, now matching diffusion's quantization
procedure. AR has **8,030,261,248 learned parameters**; its old GGUF element count
included 64 derived constants. These controls do not make dense AR and sparse
diffusion architecturally equivalent or establish reduced-precision parity.

`controlled_baseline.py` now freezes artifact/source/environment/workload hashes
and a balanced 12-case performance subset BEFORE held-out access. It evaluates
all 96 held-out states once, then supports 12/48/96/192/384 offered APM, fixed
5,000-ms deadline, 120-second cells, 30-second preconditioning and three adjacent
AB/BA-counterbalanced repetitions. Offered case traces are paired and independent
of completion; incorrect replies and overload remain in denominators. Quality
evaluation success and meeting the quality target are separate fields.

New survival foreground/scene tools and `controlled_game.py` prepare matched
model-only, repeated render-only and unrestricted contention captures with the
same frozen inference settings and traces. Windows foreground assistance and ETW
elevation remain required for actual game runs. Renderer-controlled diffusion
admission and smaller chunks remain separate work; no new scheduling claim is
made. See `CONTROLLED_BASELINE_RUNBOOK.md`; finish fresh selected-workload gates,
freeze, held-out evaluation and sustained runs before publishing a comparison.

### Read-only AR/diffusion baseline fairness audit

The actual GGUF files and retained native migration runs were audited at
`13b24e1`; no new inference or setting changes. AR metadata declares imatrix
calibration (224 entries/125 chunks), while diffusion used ordinary stock Q4_K_M.
Effective weight density is close, 4.8944/4.9088 bits per parameter, but quantization
procedures and AR original snapshot/calibration provenance are not matched.
AR has 8,030,261,248 learned dense parameters (the audited GGUF also holds 64
derived constants) versus diffusion's 7,356,880,896 total, with
different widths, layer counts, vocabularies and sparse active compute.

Equal `n_predict=64` is not equal work: AR stops after 30–39 reported predictions;
diffusion always runs 64 full forwards, even for an 18-token visible answer.
Pinned encoder code requests all 250 x 157,184 float32 logits each pass: calculated
149.90 MiB/pass, 9.37 GiB/request, not a measured PCIe counter. Sampling takes
about 0.321 s separately. These are optimization opportunities, not demonstrated
new gains. Input embeddings also use stock CPU placement despite full layer
offload; actual CUDA replay is not proved by GGML graph-reuse counters.

[The audit](AR_DLLM_BASELINE_FAIRNESS_AUDIT_2026-12-01.md) compares model/runtime/
workload/measurement aspects and orders corrective controls. Further findings:
AR context 2048 versus 512, implicit attention/threads/batch defaults, AR raw output
IDs not requested, AR template date preamble, six reused calibration tasks, and
fresh native AR/diffusion APM comparison still absent. The client ties deadline
to arrival period, and overload can skip different case subsets. The game capture
launcher does not inherit the migration pilot's balanced model ordering.
Meaningful complete-system APM requires common task/quality/SLA/load/resource
controls, not disabling AR KV reuse or forcing identical trained architecture.
Portable metadata evidence is saved alongside the audit; raw source remains local.

### Native llama.cpp migration: validated sampler, 16.32x standalone speedup

The selected production baseline is now stock llama.cpp/GGML CUDA, pinned to
`0a1ef309cdbb9f2024f58a38fb4c42352c5db569`, with Q4_K_M GGUF, 64 canvas positions,
64 steps, Flash Attention off, CUDA graphs enabled and eight confidence-reduction
threads. Both native diffusion and AR binaries come from the isolated optimized
build. All 3,219 original tensors exactly matched the 195 unquantized GGUF tensors
before stock quantization; the template and eleven native/HF tokenizations match.
The small C++ HTTP/sampler layer preserves explicit full-vocabulary greedy
confidence and canvas semantics; model execution uses unmodified upstream code.

At clean `629da3e`, `native-q4-validation-03` passed retained-actual-CUDA-logit
sampler checks, repeated output IDs, synchronized pause/resume/frozen progress,
stop/recovery and invalid-request rejection. Initial CPU/CUDA probability parity
protocol v1 failed, including BF16 diagnostics; its root cause remains unresolved.
Protocol v2 explicitly followed those failures and validates actual GPU-logit
sampling rather than asserting cross-backend probability equivalence. The selected
run agrees on 24/24 probe top-1 IDs but has maximum probability difference 0.1454.

`matched-native-migration-01` completed three rotated rounds, six calibration cases
per system per round, one warmup per block, separate residency and whole-device
200-ms telemetry: PyTorch diffusion **32.929 s**, native diffusion **2.018 s**,
native AR **0.275 s** mean application latency. Native migration is **16.32x faster**,
**93.87% less latency**; native diffusion remains **7.33x slower than AR**. All 54
timed replies ended naturally and were structurally complete; correct actions were
12/18, 12/18 and 15/18. Each case reproduced identical text across rounds.
These are six reused calibration tasks, not 18 independent tasks or held-out quality.
NF4/BF16 versus Q4_K_M is a system comparison, not precision-preserving equivalence.

`native-paced-integration-01` independently completed 6/6 at 12 APM for 30 seconds,
without skips/deadline misses; 4/6 policy-correct, or 8 correct replies/minute. This
is a short pipeline check, not maximum throughput. Q8/automatic-attention candidates
and reduced-step outputs remain retained. The nominally successful 32-step parser
result was rejected after manual review found garbled wording. Policy/explanation
errors persist even at the selected 64 steps. Native capture is the launcher default;
explicit PyTorch remains supported. Native gates also bind runtime DLL hashes and
numeric/graph environment and confirm full CUDA layer placement before capture.

See [the full results and ordered continuation](LLAMA_CPP_DIFFUSION_RESULTS_2026-12-01.md),
[implementation/reproduction](LLAMA_CPP_DIFFUSION_MIGRATION.md) and selected JSON/SVG.
All experiment processes exited. Positive survival foreground/scene qualification,
new game contention, bounded native chunks and renderer admission remain pending.
Final checks: 32 diffusion Python, two trace and 24 JavaScript tests, PowerShell
parsing, publication and whitespace checks passed. The actual capture prerequisite
block passed read-only native EXE/model/source/DLL/environment binding and 17/17
layer-log checks; this does not establish ETW or game integration.

### Corrected survival package passes minimized-start rejection

`focus-native-negative-02` successfully replayed the new v4 package at clean
`cea5c3a`. Camera creation occurred after the requested five-second warmup while
the owned window remained minimized. The gate waited, exited with code zero
at its focus timeout and never created a measurement. Executable SHA-256 is
`12EB8E77844CE2BAEF5F047A1FB09DB6F4564AA3F54BD5EEE78DF3E682951CDA`.
The original v3 crash remains preserved; the selected negative-path JSON includes
both outcomes and provenance. Positive foreground, injected focus loss, visual/
viewport and render-load checks still require foreground assistance. All owned
model/build/native-test processes finished. No new larger-game frame result is
claimed. See the current handoff for exact local helpers and resume order.

### Successful complete-response baseline; native survival crash caught

At clean source `9465df4`, `full-response-cuda-64-03` passed three publisher
comparisons, all manual control checks and three warmed profile samples.
`complete-response-paced-v2-02` then completed both sequential six-minute,
six-case baselines at 1 APM: every reply naturally ended, was structurally complete
and met its deadline, with no skips. Mean application latencies were 32.717 s
diffusion and 0.440 s AR. Correct actions remained 4/6 and 5/6 respectively;
policy-correct on-time APM was 0.667/0.833. All text, failures and raw ledgers are
preserved. Selected JSONs and a detailed ordered continuation are linked in
[`COMPLETE_RESPONSE_AND_SURVIVAL_RESULTS_2026-12-01.md`](COMPLETE_RESPONSE_AND_SURVIVAL_RESULTS_2026-12-01.md).

The isolated `focus-native-negative-01` exposed an actual camera-assignment crash
in the v3 survival controller before measurement. Native map/GameMode did load;
no validated larger-scene window or performance result follows from that fact.
The crash dump/logs/archive remain intact. Source now resets per-world camera
state, marks it transient, defers view-target assignment until player-camera
readiness, preserves actual FOV and rejects loss of camera/player ownership.
Rebuilt v4 must pass the replay and foreground checks before capture. Runtime
also reported four missing foliage navigation collision records; AI/navigation
qualification remains open. The replacement local Administrator helper fails
closed until the new native/scene checks pass; the old helper is retired.

Final portable source checks passed 24 JavaScript, 29 diffusion Python and two
trace tests. The generalized results CLI also successfully exported the actual
64-step batch and rendered an inspected plot with correct canvas/axis settings.
These checks do not substitute for the new native package replay.

### Follow-up correctness fixes before the paced baseline

The 64-position/64-step gate in `full-response-cuda-64-02` passed all three full
publisher-canvas comparisons, pause/resume equality/frozen-progress, stop/recovery
and three profile samples at clean source. The subsequent owned HTTP server
failed startup: its CLI validation still assumed a 16-position default, rejecting
64 steps before loading the model. That failed paced directory is preserved.
The server now accepts an explicit `--tokens` default, validates it before model
loading, publishes it in health, and uses it for requests omitting `n_predict`.
The capture launcher passes the selected canvas. A regression exercises real
HTTP defaults at 64/64 and rejection of an explicit 16-position/64-step request
using a stub; this is portable protocol evidence only. Server source changed,
so the next CUDA gate must bind the corrected source before another paced run.

The survival frozen-clock guard is hash checked during preparation and required
by packaging; rebuild v3 follows the completed model checks. Daytime suppresses
new night-only zombie spawns, so this preset is a landscape/rendering workload.
The final paper still needs separately validated AI/gameplay activity if claimed.
Portable checks passed: 24 JavaScript, 27 diffusion Python, two trace tests,
PowerShell parsing, publication and whitespace checks.

### Complete-response calibration and packaged survival scene

The survival sample now builds/cooks successfully, including the world capture
subsystem, while preserving its native GameMode. The latest local package is
`packaged-survival-20261201-v2`, executable SHA-256
`598AA8DCDBF28235374BC3AE09ADB470F5D9FDC936E2D37982EDA737562C64AE`.
No game/runtime frame or load result is inferred from packaging. The user has
been asked for foreground assistance for four isolated game-only checks; model
checks and game characterization must run sequentially.

`full-response-cuda-01` passed three publisher-canvas comparisons and manual
pause/stop/recovery checks at 64 positions/16 steps, followed by three profile
samples. The original v1 3-APM response pilot failed quality qualification despite
successful HTTP collection. Native chat/rendered completion/CPU AR diagnostics
retained the same low-health policy error. V2 prompts clarify health units and
ordered conditions; an unpaced screen at clean `c3bf1ed` tested all six cases
for AR and diffusion at 32/64 steps. Every 64-step reply ended naturally and reads
as finished, but diffusion still chose two incorrect actions and AR one.

Whitespace/casing and requested word count had been conflated with completion.
Evaluator 3.0 (`eb370df`) separates structural completion, requested word style and
policy correctness. **It was revised after inspecting calibration outputs.**
The [selected evidence](results/response_calibration_2026-12-01.json) retains all
18 texts, original scores and explicit derived rescoring: 6/6 complete per group,
5/6 AR policy-correct and 4/6 diffusion for both budgets. This is calibration,
not held-out quality. A structural pass does not certify grammar/explanation
truth; 32-step garbling and 64-step false comparisons remain visible.

The next candidate is 64 positions/64 steps at 1 APM, with a 60-second deadline
against roughly 33-second screened diffusion generation. The new full CUDA gate
and a fresh six-case paced baseline must finish before any new contention claim.
`full-response-cuda-64-01` failed before comparison because the normal Windows
profile lacked per-process Git trust; its logs are preserved. Retry 02 supplies
process-local trust, with no global configuration change.

### Larger-game and complete-response implementation

The user prioritized a more demanding UE game and fully formed responses over
the earlier low-token APM pilot. Downloaded the author's UE 4.27 survival sample
at `3532ed5dd0720d8c9f0f7751b0f5cd4d81e4ecd6` into ignored storage, preserved the
upstream checkout, and prepared a separate offline working project. The initial
build compiles the new game target/engine dependencies and cooks its Landscape
assets. A content-free world capture subsystem preserves its gameplay GameMode
and records controlled camera/input, actual viewport/render settings and QPC/focus
evidence. No downloaded content is published.

Implemented six frozen policy-calibration cases, native AR chat-template
rendering, EOS/format/policy checks, invalid-response ledgers and valid on-time
APM. The capture runner checks the complete standalone response baseline before
opening a game capture. Candidate defaults are 64 positions, 16 steps, 3 APM;
these require new CUDA/response verification. This source checkpoint establishes
implementation and portable checks, not a measured larger-game or complete-output
result. See `docs/COMPLETE_RESPONSE_AND_SURVIVAL_WORKLOAD.md` for scope/readiness.

### Resumed implementation: controlled pilot and focus-gate correction

At clean source `cde3795`, `backend-comparison-01` completed 24 counterbalanced
same-residency requests, with identical output IDs across variants/repetitions.
The eager/candidate means were 2,378.23/1,900.20 ms (4 steps),
5,021.77/4,246.99 ms (8), and 10,842.37/8,705.46 ms (16). All samples are retained;
large variation and a reversed 16-step pair prevent a stable-speedup claim.
The separately instrumented `eager-profile-02` and `routing-profile-01` both
preserved outputs. Stream synchronizations fell from 1,027 to 35 and
cudaLaunchKernel calls from 15,386 to 10,234 for one pass. Selected portable JSON
and standalone SVG/PNG plots are `docs/results/backend_comparison_2026-12-01.*`.

The first native negative test (`focus-package-validation-01`) exposed a real
schema-2 bug: a minimized game could still be returned as the foreground process
by UE4's process-only check. The gate incorrectly published a measurement. This
failed run and its original binary remain preserved. The correction explicitly
checks Win32 window visibility, minimization and foreground ownership, and bumps
the measurement schema to 3. Strict clients reject both legacy and schema-2
packages. A new versioned package and five native execution checks follow this
source checkpoint; their outcomes will be appended. No frame eligibility is
claimed from a successful build alone.

External measurement, baseline analysis and capture auditing now record/compare
the backend variant. The capture batch accepts an explicit variant and refuses
a dirty or differently selected validation batch. Publisher-eager remains the
default; semantic quality and renderer-controlled diffusion admission remain open.

#### Completed visibility and external integration validation

The schema-3 package built successfully with executable SHA-256
`67044EC7EBC4D9CFF82AE5D7FCB0D15708ADF4D41C377A0BE0FD1429703D5963`.
Canonical and synchronized game-mode source hashes matched. Three live native
checks passed in `focus-package-validation-04`: positive foreground measurement,
injected minimization/focus-loss observation, and minimized-start timeout with no
measurement. The actual positive and negative observation logs were correctly
classified by the fixed-window auditor. Strict-client rejection of real retained
schema-2 and legacy records completed two additional protocol checks, recorded
in `focus-validation-bundle-01`. These are three live cases and two protocol
replays, not five newly launched successful native cases.

Failures remain explicit: run 02's negative harness assertion was too strict;
run 03's foreground activation was blocked by Windows; run 04's later compatibility
stage encountered a transient file-sharing conflict. User foreground assistance
enabled the positive native checks. The HTTP client now retries transient sharing
conflicts within its existing timeout, and a regression check passes. These
failures do not erase run 01's real minimized-window admission defect.

At clean source `b915af6`, `external-v3-smoke-01` completed real diffusion-candidate
and AR model-only/concurrent checks, sequentially. Both offered/completed three
requests without skips or deadline misses. Effective warmups matched at one per
condition; all compared settings matched. The diffusion interval included
0.628389 seconds of drain. Both focus audits passed, and game QPC coverage included
the full inference/drain intervals. Both used SkipPresentMon and remain ineligible
for FPS/frame comparison. Raw AR health/config model fields are null; the next
batch now hashes GGUF bytes in its owned server-launch record before timing.

Portable evidence and scientific plots are linked from
`docs/DLLM_BACKEND_AND_CAPTURE_RESULTS_2026-12-01.md`. The private convenience
helper now selects the tested schema-3 package and matching clean validation,
checks the game hash/native evidence, and refuses overlapping work. Both backend
preflights passed. Fresh Administrator ETW captures remain pending. Source checks
pass (23 JavaScript, 17 diffusion Python, two trace tests, PowerShell parsing and
publication/whitespace checks). All owned experiment processes were shut down.
Next: eligible frame captures, then measured expert/group checkpoint boundaries
and the renderer admission bridge; quality qualification remains mandatory.

#### First eligible user-run ETW batch

`frames-20261201-202734`, at clean source `e05cc40`, completed successfully and
passed **all four** matched-control eligibility checks, including the rendering
control. Every 30-second concurrent repeat completed all 10 offered arrivals at
20 APM, with zero skips/deadline misses. Diffusion publisher-eager means were
2,165.69/2,183.31 ms; AR means were 244.43/240.74 ms. Presentation rates remained
near 60 FPS, with p99 intervals 17.3666–17.4857 ms versus 17.4772 ms render-only.
These short capped/light-scene observations establish no scheduling advantage.

The exact AR server reports build 11731, commit `42b70032b`, distinct from the
integrated/checkpointed AR backend at `0a1ef309`. Its executable and GGUF hashes
were bound before timing; metadata/version inspection afterward identified Meta
Llama 3.1 8B Instruct. AR output truncates before selecting an action at 16 tokens;
diffusion retains the malformed Iodge output. Prompt counts differ (36 raw AR,
63 chat-formatted diffusion); quality/template/budget controls remain mandatory.
No useful quality-qualified throughput is established by the successful requests.

The user's first helper launch was blocked by PowerShell policy before execution.
A new `powershell.exe -NoProfile -ExecutionPolicy Bypass -File ...` process ran
the helper without global configuration changes. All owned capture processes
finished. Selected portable data and the reproducible exporter are
`docs/results/game_capture_validated_2026-12-01.json` and
`dllm/summarize_game_capture.py`; raw data and intermediate export drafts remain
ignored. The current results report and `docs/DLLM_BOUNDED_CHUNKS_PLAN.md` describe
the next work. Preserve a clean checkout and the full audit/failure history.

## 1 December 2026: capture audit and backend work

The user-run `frames-20261201-072030` batch completed ETW capture and all offered
requests. The fixed-window audit excludes diffusion repeat 1 for background
execution, diffusion repeat 2 for its lead-in, and AR repeat 2 for its lead-in.
Only AR repeat 1 has eligible descriptive frames. No matched comparison is
eligible: concurrent warmup metadata differs from model-only metadata, and the
old render-only record has no UTC anchor to establish foreground eligibility.
All original directories and metadata remain unchanged. The derived audit is
`eligibility-audit-v2.json` in that raw batch directory.

Implemented a native foreground gate, schema-2 render UTC/QPC records and tick
observed focus losses, strict client package checks, warmup-response evidence,
and automatic fixed-window batch audits. UE4's float-only FParse overload exposed
a compile error in double setting parsing; corrected through float locals.
The new package builds; positive/negative execution checks follow this commit.

`backend-profile-01` in `runs/dllm-20261201` captured one eager pass with 1,027
stream synchronizations and 15,386 cudaLaunchKernel calls. Profiler overhead makes
its 739.5 ms request unsuitable as an uninstrumented latency measurement.
An optional `cpu-route-plan-v1` backend replaces per-expert dynamic GPU nonzero
with one CPU routing transfer and packed index upload per block. It preserves
ascending expert accumulation and does not change weights or sampling. The
publisher backend remains the default. Exact GPU comparisons and a same-residency
counterbalanced pilot must pass before describing the candidate's performance.
`compare_backends.py` retains every request, and the validation batch accepts an
explicit backend variant. Portable tests cover ordering, restoration, gate
rejection, warmup evidence and fixed-window focus rules. GPU validation is pending
at this source checkpoint. No renderer-controlled diffusion admission exists.

### Graceful session stop and final validation

The user requested stopping and resuming tomorrow. The clean-source `0d8509e`
`routing-validation-01` batch then completed successfully: nine exact publisher
canvas comparisons, pause/resume, frozen progress, stop while paused, recovery,
and nine standalone timing samples. The candidate's means were 1,641.62 / 3,299.88 /
6,666.01 ms at 4 / 8 / 16 steps. Same-residency counterbalanced comparison and a
candidate profiler trace were deliberately left unrun; do not turn these means
and the older November means into a controlled speedup claim.

The queued private followup was stopped while waiting before launching children;
its `stopped-at-user-request` status is distinct from a validation failure. Final
process inspection found no remaining experiment/build processes. Source checks
passed (23 JavaScript, 16 diffusion Python, two trace tests, publication/whitespace
audits and PowerShell parsing). Detailed context, exclusions, binary hash, precise
pending checks and resume commands are saved in `docs/HANDOFF_2026-12-01.md`.
Selected portable validation and frame-audit JSON are in `docs/results/`.
The new package execution checks remain pending; the private Administrator helper
still selects the November package and must be updated after those checks.

## 23 November 2026

Work begins on `implementation/dllm-correctness`, based on `f22419b` after the
diffusion merge. The original outer workspace is preserved. The maintained
publication checkout is the source of new implementation changes.

Imported the previously local Windows diagnostics as a coherent source change:
guarded borrowed-fence ownership migration with teardown draining, render-state
generation notifications, admission diagnostics, bounded capture selection,
foreground logging, minimal DXGI capture, and trace/profile analyzers. The
corresponding 20 JavaScript tests and two Python trace tests pass here. These
tests do not rebuild an old editor or prove that any packaged binary matches
the imported source. Reuse of binaries requires hash/source provenance.

The initial Python environment is an isolated workspace Python 3.12.10 runtime.
The system Python alias is unusable. Python/runtime downloads and package caches
remain in ignored local storage. CUDA dependencies and model revisions will be
recorded from actual execution, not inferred from requested CLI settings.

Primary correctness work: a revision-pinned LLaDA-MoE adapter, checked mask ID,
publisher-compatible deterministic transfer schedule, honest output/timing
fields, responsive independent controls, and reproducible individual samples.
Unrestricted HTTP serving does not yet constitute game-controlled scheduling.

### Completed correctness and infrastructure work

- Downloaded the model at `783d3467f108d28ac0a78d3e41af16ab05cabd8d` and
  matched all three weight-shard SHA256 digests to upstream LFS metadata.
- CUDA 12.8 / PyTorch 2.7.1+cu128 / bitsandbytes 0.48.2 NF4 kernel execution
  passed on the RTX 5070 Ti. The resolved Python environment is locked in
  `dllm/requirements-windows-cu128.lock.txt`.
- Built `local/packaged-lego-dllm-20261123` from the staged corrected engine
  modules and synchronized project. No legacy completion-fence hook was pending
  migration. The source engine remains the reviewed UE 4.27.2 revision.
- A new native AR check passed exact output IDs and acknowledged mid-decode
  holds. Raw evidence is `runs/dllm-20261123/ar-native-correctness` in the outer
  workspace. Its timings are correctness instrumentation, not paper baselines.
- Added an explicit pinned diffusion adapter, actual output-count/timing fields,
  fail-fast schedule/options validation, restored layer skipping on exceptions,
  responsive health/manual controls, and an offered-arrival ledger using QPC.
- Added a shared-window external contention runner, with owned-process cleanup,
  full drain coverage checks, frame recropping and separate frame/focus validity.
  Windows ETW capture requires an Administrator terminal and remains to be run.
- Eleven diffusion tests (including CPU numerical and live stub HTTP tests),
  21 JavaScript tests, and two Python trace tests pass. Stub/numerical fixtures
  are test evidence, not target-model performance.

### Issues encountered and corrected

The sandbox Windows profile cannot load Unreal AutomationTool; the package was
built under the normal user profile. This required process-local Git trust
exceptions for existing workspace checkouts, not global Git configuration.

Ordinary HTTP weight transfer stalled. The Xet retry completed; partial files
and failed run directories were retained. `HF_HUB_DISABLE_XET=0` enabled the retry.
The first validation batch also exposed a PowerShell logging hazard: redirecting
native stderr through a pipeline with Stop error preference can terminate on a
traceback/warning before preserving it. The new Python batch captures child logs
directly and refuses later stages after a failed task.

Fresh-process CUDA allocator-stat reset failed before lazy CUDA initialization.
The loader now initializes the context explicitly. An initial assertion also
confused adjacent tokenizer entries: `[gMASK]` is 156894; the publisher's actual
diffusion token is `<|mask|>` at 156895, exposed by `mask_token_id`. The corrected
assertion checks that exact ID/name/property before loading weights. These failures
are in `cuda-correctness`, `cuda-correctness-02`, and `batch-03` under the run root.

`batch-04` then passed publisher-equivalent full canvas IDs on three prompts at
8 output positions / 4 steps, frozen progress at an acknowledged hold, identical
resumed output, stop while paused, and recovery. Its nine-sample, dirty-tree
16-position sweep completed, but it is preliminary characterization, not a final
paper comparison. Per-request times were roughly 2 / 4 / 8 seconds at 4 / 8 / 16
steps; the four-step fighter output contained `Iodge`, so speed cannot be treated
as demonstrated game-action quality. Actual loaded allocation was about 4.72 GiB.

That sweep exposed about 10 GiB of allocator reservation retained from loading,
despite only about 4.72 GiB of live weights. The loader now releases unused load
cache before measurement and records both reservation states and load peak.
Checkpoint completeness and actual quantized-module coverage are also recorded.
The next clean-source batch must revalidate all three step budgets at 16 output
positions and repeat timings after this memory change.

The clean `6c63167` batch (`clean-batch-05`) passed all nine publisher comparisons
at 16 output positions and the full pause/stop/recovery checks. Its nine warmed
timing samples averaged 2.010 / 4.022 / 8.135 seconds at 4 / 8 / 16 steps. Output
canvas IDs matched across repetitions, but the four-step malformed output remained.
Calling `empty_cache` alone did **not** reduce the roughly 10.14 GiB reservation.

A bounded allocator diagnostic with `max_split_size_mb:128` reduced post-load
reservation to about 4.75 GiB and post-generation reservation to about 4.80 GiB,
with the same 16-position / four-step canvas IDs as the clean reference. Live
allocation was unchanged. The helper now selects this setting unless an explicit
allocator configuration is already supplied; the runtime records the actual
setting and whether cache release reduced reservation. A second full clean batch
must validate this configuration before using it for frame experiments.

The first real external orchestration smoke also completed: two requests in a
six-second arrival window at 20 APM, no skips or completed-request deadline misses,
complete game coverage of the QPC inference interval, and clean shutdown. It used
`-SkipPresentMon`, and foreground samples were not valid for comparison. It proves
integration only; it supplies no FPS or quality-qualified throughput claim.

### Next work and interpretation

The Python eager MoE path is currently far above the 300 ms / 200 APM target.
Its roughly 500 ms whole denoising steps cannot fit ordinary 60 FPS rendering
gaps. This is a measured implementation limit, not proof that diffusion as an
architecture is slower. Profile and improve backend/chunk overhead before
promising a useful headroom scheduler. Manual pause tests establish cooperative
correctness only; no renderer-to-diffusion admission bridge exists yet.

Continue with a clean-source CUDA batch, aligned unrestricted game captures at
a feasible demand level, per-model matched AR controls, and quality evaluation.
Do not use the historical MPS figures or original 20-second Windows results as
matched comparison baselines. See `docs/EXPERIMENT_PROTOCOL.md` for paper criteria.

### Final evidence from this implementation session

`clean-batch-06`, at clean source `7a35ac2`, passed all nine publisher canvas
comparisons at 16 positions / 4, 8, and 16 steps, plus the pause/stop/recovery
checks. The nine warmed requests averaged **2,006.99 / 4,011.78 / 8,034.89 ms**.
The new allocator configuration retained about **4.80 GiB** during generation
instead of about **10.14 GiB**, with the same output canvases. This is a sequential
pilot, not a statistical latency claim. Both reference and adapter run on the
same NF4 model; BF16 quality equivalence is not established.

The selected public results are in `docs/results/dllm_cuda_validation_2026-11-23.json`
with standalone SVG/PNG plots. Recreate these from the retained raw batches using
`dllm/summarize_profile.py`; it refuses failed/dirty/incomplete pilot records.
The detailed interpretation is `docs/DLLM_IMPLEMENTATION_RESULTS_2026-11-23.md`.
Raw runs remain in the outer workspace's `runs/dllm-20261123`; source/binary/model
provenance, failure logs, and both allocator baselines are retained there.

The remaining assistance is Windows ETW elevation and foreground control during
captures. `tools/Run-LegoDllmCaptureBatch.ps1` is the maintained paired capture
entrypoint. The original workspace has a convenience wrapper at
`local/run-dllm-admin-capture.ps1`. It checks the completed `clean-batch-06`, starts
owned AR/diffusion servers sequentially, records controls and two short game
repeats per model, and marks the batch preliminary. Its ETW path is not yet
validated in this execution profile. If a trial fails, retain its logs and fix the
cause before collecting another directory; do not relabel a failed/background
capture as successful performance data.

No renderer-controlled diffusion admission exists yet. The next engineering task
is profiling and bounded chunk execution followed by the native control bridge;
500 ms whole steps cannot provide useful fine-grained headroom scheduling.

### Game contention pilot: focus-sampling correction

The first ordinary pilot retained a valid 90-second game-only control, then
stopped because the operator was away and the Qwen window never reached the
foreground gate. A fresh operator-ready retry completed all 24 Qwen requests
and the game reported no focus losses. Its unchanged fixed-window audit still
correctly rejected the capture: nominal one-second sampling accumulated enough
probe overhead to leave just one observation inside the two-second pre-arrival
lead-in (the preceding observation was approximately 9 ms outside it).
Both failed directories remain preserved under the private dense-game run root.

The runner now samples at approximately 2 Hz, providing margin for the same
minimum two-observation rule. No eligibility criterion, native focus gate,
model setting, measurement origin or response evidence was changed. New plans
must bind the updated capture-tool hash; the rejected retry is not promoted to
an eligible comparison. Ordinary replicated contention and combined model/game
GPU profiling are still outstanding; no renderer admission policy was added.

### 3 December: graph-aware profiling integrity and portable capture tools

The ordinary dense-pair game batch retained two complete matched rounds and one
additional Dream cell before rejecting the third render-only window for an
observed foreground loss. The final AR cell was never started. Primary selection
for the continuation repeats the entire interrupted third round; it will not mix
old and new partial-round cells. A separate independent audit passes 521 saved
responses in the two complete rounds, their QPC arithmetic, cold AR cache,
quality counts, offered ledgers and presentation timing consistency. Full matrix
completion and combined model/graphics profiling still need Administrator UAC.

The follow-up also found CUPTI original-graph/node-ID errors in replay-enabled
node traces, including the earlier Dream execution study's graphs-on profile.
Host-only tracing, software tracing and a verified workspace-only older profiler
did not resolve them. Qualification probes instead pass graph-level tracing of
optimized replay and node-level tracing with replay disabled. Eight fresh traces
in symmetric condition order pass exact IDs, actual full offload, repeatable GPU
counts and an independent error-diagnostic gate. Generic partial-event warnings
at profiler stop remain documented, with complete measured scopes and idle tails;
this does not certify zero event loss. Replayed graphs and directly launched
985-kernel forwards must both count toward Dream's 32 forwards per action.

Portable profiling, integrity audit, summarization and plotting entrypoints now
live under dllm/. The runner records graph tracing options and defaults detailed
capture to graph:host-only. The graphics analyzer accepts actual-PID graph events
and bounded QPC subsets, and rejects profiler error diagnostics. Tests cover
actual PID isolation, window containment/frequency, error preservation, and
Windows cleanup that retains the owned process object and leaves another process
running. Primary weights, binaries, five protected native source files, settings
and numerical behavior are unchanged. These are measurement tools, not a new
renderer admission policy. The result report will separately identify the
completed ordinary evidence, diagnostic ablations and outstanding measurements.
