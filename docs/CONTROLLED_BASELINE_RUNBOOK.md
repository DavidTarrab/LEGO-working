# Controlled baseline reproduction and interpretation

Use the maintained checkout and shared ignored storage. Set `LEGO_STORAGE_ROOT`
before dot-sourcing `tools/Enter-LegoDllmEnvironment.ps1`. Use process-only
execution-policy bypass when Windows blocks scripts; no persistent policy change
is needed. All output directories must be new. A failed directory is evidence.

The primary task is an explicitly labeled controlled-language fighter service:
choose retreat when health <=25, else attack when distance <=3, else dodge.
Return an action and the exact complete factual sentence for its true branch,
then natural EOS. Both systems get the same three worked calibration examples,
policy and state; neither uses constrained decoding. This tests structured
decision/explanation service, not general prose quality or gameplay optimality.

The original open-ended v2 and zero-example v3 workloads/results are preserved.
The new fixtures end in `_v4_three_shot.json` but retain the controlled-language
acceptance contract. Their 18 calibration and 96 held-out inputs share no policy-
relevant health/distance pair. The examples come only from calibration. Do not
choose configurations by inspecting held-out responses. The target is >=95%
accepted on 96 states, a point-estimate gate; report its Wilson interval too.

## Required sequence

Current measured outcomes and explicit failed quality gates are in
[the results report](CONTROLLED_BASELINE_RESULTS_2026-12-02.md). Do not retune the
inspected held-out suite or rerun the completed matrix merely for documentation
or game-control changes. Use a verified continuation freeze when appropriate.

1. Verify original weight/conversion provenance with `prepare_ar_gguf.py` and
   `quantize_llada_gguf.py`. Both primary artifacts use stock Q4_K_M without an
   importance matrix. Preserve exact source/weight hashes and the explicitly
   declared AR public-mirror tokenizer-template variant. Never requantize Q4 as
   a substitute for original weights.
2. Screen position/step candidates using `sweep_native_canvas.py --workload ...
   --logits-mode masked`; keep both shuffled rounds. The predeclared selection
   maximizes the minimum accepted fraction across rounds, then minimizes mean
   application latency. The observed common-prompt choice is 35/35. Reduced
   steps, longer canvases and failed natural termination remain visible.
3. Use `calibrate_ar.py --workload-file ...` for explicit attention on/off,
   exact native/HF template/BOS IDs, retained output IDs, repeated output and
   zero cross-request prompt-cache use. Select accuracy first, latency second.
   `calibrate_native_attention.py` checks both native attention settings with
   the same workload; the observed native choice is off, AR on. Do not disable
   causal within-request AR KV caching.
4. Run `validate_encoder_outputs.py --tokens 35 --steps 35 --workload-file ...`
   against the preserved stock binary and the isolated adapted build. Every
   stock canvas ID, real-logit sampler, rendered/raw path and pause/stop recovery
   must pass. Run `validate_native.py` with the same budget/workload, `--logits-mode
   masked` and `--encoder-validation` pointing at this successful directory.
   Its v2 gate verifies actual-CUDA-logit sampling and controls; CPU/CUDA
   probability parity is not established. Separate CPU F32 reference agreement
   supports conversion/model equations on the retained probes.
5. Optionally run `profile_native_graphs.py --nsys ...` separately. It retains
   actual CUDA API counts and profiled responses. Compile flags and GGML graph
   topology reuse do not establish CUDA graph replay. Profiled timings never
   enter the standalone latency comparison. Retain any profiler permission or
   compatibility failure without relabeling it as successful tracing.
6. Commit all inference/capture/report code. Run `controlled_baseline.py freeze`
   with explicit binary/model paths, the selected native/AR calibration and
   validation directories, cache, sampler, calibration and held-out fixture
   paths, and `--tokens 35 --steps 35`. The freeze rejects mismatched artifacts,
   DLLs, environment, capacity and selection evidence. It records source, driver,
   both GGUF/EXE hashes and a balanced four-per-action performance subset chosen
   BEFORE any held-out outputs. Keep `frozen.json` immutable.
7. Run `controlled_baseline.py qualify --frozen-dir ... --output-dir NEW`.
   Inspect all 96 replies per system. Execution success and quality-target
   success are separate. If either fails >=95%, preserve the negative result;
   do not tune on this test set, lower the target or claim matched quality.
8. Run `controlled_baseline.py matrix --frozen-dir ... --qualification ...
   --output-dir NEW`. It retains 30 measured cells: five offered rates
   (12,48,96,192,384 APM), three repetitions, two systems. Adjacent AR/diffusion
   pairs alternate first system within every offered rate; rate order is seeded per repetition. Each pair receives
   the same arrival-independent case trace. There is one outstanding request,
   no queue, cold cross-request cache and a fixed 5,000-ms application deadline.
   Each cell has one retained warmup, 30 s of preconditioning, a second retained
   warmup, then 120 s of measurement and complete drain. Whole-device 200-ms NVML
   is cropped to the actual measurement interval. Allow roughly 80 minutes.
9. Do not overlap builds, conversion, profiling, models or games with timings.
   Do not edit source during a matrix. Durable `status.json`, per-cell logs and
   raw ledgers allow coarse progress checks. A `STOP` marker in the matrix root
   stops before the next cell after the current cell drains. A stopped/failed
   matrix remains incomplete; use a new directory for a fresh full matrix.
   Windows status replacement retries transient sharing errors for at most25
   attempts; permanent errors remain failures. Monitors should read status files
   briefly with read/write/delete sharing and parse after disposing the stream.
10. Export with `summarize_controlled_baseline.py`. It checks clean source and
    all-offered accounting, exports portable selected evidence, per-run latency
    distributions, sample standard deviations, quality uncertainty and device
    telemetry, and writes standalone SVG/PNG figures. Show the observed range
    of three run means; do not treat repeated deterministic cases as independent
    quality samples or average trial percentiles into a pooled tail estimate.

An orchestration repair after quality evaluation cannot become test-set tuning.
`freeze --prior-frozen-dir ORIGINAL` proves unchanged selected service parameters,
models/binaries/DLLs, workloads/subset, core inference sources and the request/
selection functions before making a continuation freeze. `qualify
--reference-qualification ORIGINAL` requires exact repeated output IDs, content
and scores for every original case. Report the repeats as the same96 states,
not an enlarged independent quality sample. Keep original and interrupted runs.

Useful throughput is **correct AND complete AND on-time replies / full elapsed
window including drain**, expressed per minute. Also report complete on-time APM,
all completed APM, all-offered success fraction, skipped arrivals, deadline
misses, every quality failure and case coverage. A busy server drops arrivals;
this can produce staircase throughput. Reciprocal mean latency is not achieved
capacity. If the quality target fails, these remain labeled diagnostic service
results and cannot support an equal-quality performance claim.

## Additional game dimension

Keep the heavier survival package, source/license provenance and package hashes
outside published Git. The maintained qualification entrypoints are
`qualify_survival_foreground.py` (requires successful same-package minimized-start
negative evidence) and `qualify_survival_scene.py` (positive gate, visible client
image, actual map/GameMode/population/viewport and 100/150/200% load checks).
The latter is coarse device characterization, not an FPS measurement. Inspect
the retained game-client screenshot before making scene-complexity claims.

After qualification, `controlled_game.py prepare` freezes the game package,
PresentMon, load and paired plan against completed held-out inference evidence.
It refuses a failed quality target unless `--quality-failure-diagnostic` explicitly
labels the plan. `controlled_game.py run` needs an Administrator terminal for ETW
and a user who can keep each game window foreground. This is a Windows platform
constraint; do not manufacture focus eligibility or trim failed fixed windows.

The prepared game plan uses 120-s cells, three repetitions and 12/48/96 APM by
default. Each adjacent AR/diffusion pair has a fresh game-only control; every
model-plus-game cell has a fresh model-only control with the same one-warmup
protocol, deadline and offered trace. Keep scene/camera/seed/resolution/cap/scale
fixed. Technical frame eligibility requires the reported PID/swap-chain stream
to cover both fixed boundaries, complete inference drain and both independent
focus samples and native focus-loss records. Wrong/incomplete replies and overload
affect useful APM, not the technical eligibility of frame capture.

`Audit-LegoControlledGame.mjs` handles the new layout; the legacy batch audit
continues to describe the legacy launcher. The old private admin convenience
helper selects historical 64-position/DLL-bound gates and must not be reused for
this baseline. Windows script-policy errors can be handled by invoking the new
prepared helper through `powershell.exe -NoProfile -ExecutionPolicy Bypass -File`.

Before building a newly prepared survival sample, run
`tools/Repair-LegoSurvivalNavigation.ps1 -OutputDirectory NEW_PRIVATE_DIRECTORY`
under the normal Windows profile. It runs a hidden NullRHI Python commandlet,
backs up all four reviewed foliage assets before mutation, retains their
geometry settings, and enables their existing navigation objects in client
cooks. `Build-LegoSurvival.ps1` requires the successful repair record, exact four
asset hashes and current repair-script hash. Resaving alone does not fix the
client-stripping flags; an attempted editor-default preload was ineffective and
was reverted. Do not disable navigation globally to suppress the errors. Runtime
logs and fresh same-package foreground/scene checks must confirm the repair.
Keep all modified licensed assets, backups and raw commandlet logs private.

Unrestricted contention is distinct from manual pausing and admission controlled
by rendering. Native diffusion currently pauses at synchronized denoising-step
boundaries, not arbitrary CUDA-kernel boundaries. Smaller validated chunks,
renderer-to-worker admission, per-policy checkpointed unrestricted controls and
scheduling-overhead measurements remain necessary before a scheduling paper.
