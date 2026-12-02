# AR/diffusion configuration and baseline fairness audit

Date: 1 December 2026. This is a read-only audit of source, GGUF metadata and
retained measurements at implementation checkpoint `13b24e1`. No new model/game
benchmark was run and no inference settings were changed during this audit.

The current systems are sufficiently aligned for a **named complete-system
comparison on this exact calibration workload**. They are not yet a suitably
controlled, quality-qualified APM baseline for the paper. A shared llama.cpp build
and Q4_K_M label do not establish equivalent models, quantization procedures,
generation budgets, optimization maturity or response quality. The observed
2.018 s versus 0.275 s latency remains descriptive evidence for those exact
configurations; it does not isolate the effect of diffusion versus AR.

The strongest newly identified controls are mismatched quantization calibration,
fixed diffusion canvas/steps versus AR's maximum output length, avoidable full
encoder-logit readback, implicit AR runtime defaults, and load-dependent deadlines.

## 1. Models and weight representation

Values below were read from the actual GGUF artifacts, not inferred from model
names. Full portable selected metadata is in
[the audit evidence](results/ar_dllm_configuration_audit_2026-12-01.json).

| Aspect | AR | Diffusion | Consequence / baseline treatment |
| --- | --- | --- | --- |
| Checkpoint | Meta Llama 3.1 8B Instruct | inclusionAI LLaDA-MoE-7B-A1B-Instruct | Different training, instruction tuning and capability; a system comparison. |
| Learned parameter count | 8,030,261,248 | 7,356,880,896 | Similar total storage scale; not equal compute. The original AR GGUF element total also included 64 derived RoPE constants. |
| Dense versus sparse | Dense | 64 experts, top eight selected; publisher reports about 1.4B active parameters/token | Cannot remove this difference with a launch flag. Consider additional models for broader claims. |
| Transformer blocks | 32 | 16 | Equal layer counts would change the trained models; preserve full depth. |
| Hidden width | 4,096 | 2,048 | Different matrix shapes and arithmetic. |
| Attention heads / KV heads | 32 / eight, GQA | 16 / 16 | Different attention cost and memory behavior. |
| FFN dimensions | Dense 14,336 | Per-expert 1,024, eight active experts | Sparsity/routing efficiency is hardware/backend dependent. |
| Attention | Causal | Full noncausal | Retain each model's correct attention semantics. |
| Vocabulary | 128,256 | 157,184 | Output projection and confidence reduction cost differ. |
| Trained context metadata | 131,072 | 8,192 | Different model capabilities; test common task context lengths. |
| RoPE base | 500,000 | 50,000 | Preserve training-compatible settings; do not force equal values. |
| Weight format | Q4_K_M, quantization version 2 | Q4_K_M, quantization version 2 | Same family, not necessarily the same conversion procedure or error. |
| Actual tensor payload bits/parameter | 4.8944 | 4.9088 | Very similar compression density; includes mixed Q4_K/Q6_K/F32 tensors. |
| Tensor payload bytes | 4,912,898,304 | 4,514,168,832 | AR weights are about 8.83% larger; real residency/headroom differs. |
| File bytes including metadata | 4,920,739,232 | 4,520,660,800 | Do not confuse file size with resident VRAM. |
| Embedding / output projection type | Q4_K / Q6_K | Q4_K / Q6_K | Major tensor roles use the same quantization types. |
| Importance-matrix calibration | Metadata declares an imatrix, 224 entries and 125 chunks | Stock quantizer command contains no imatrix; none declared | **Unmatched quantization procedure**, potentially favoring AR fidelity. The effect is not measured. |
| Conversion provenance | GGUF metadata and byte hash; original HF revision, converter/quantizer revision and calibration contents not established here | Original HF revision and shard hashes, exact BF16 conversion check, pinned quantizer and output hash | Rebuild/recover AR provenance before a tightly controlled baseline. |

An importance matrix uses activation statistics to guide quantization; upstream
[quantizer documentation](https://github.com/ggml-org/llama.cpp/blob/0a1ef309cdbb9f2024f58a38fb4c42352c5db569/tools/quantize/README.md)
describes it as a way to reduce quantization-related accuracy loss. Metadata is
evidence of the AR artifact's declared procedure, not independent verification of
the missing calibration corpus or proof that it caused the observed quality gap.
The diffusion parameter-activation description comes from the
[pinned model card](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct/blob/783d3467f108d28ac0a78d3e41af16ab05cabd8d/README.md).

For a controlled precision baseline, convert verified high-precision originals and
quantize **both with the same pinned quantizer and declared policy**. The simplest
first control is ordinary Q4_K_M without imatrix for either, followed by an
importance-calibrated sensitivity experiment if the diffusion calibration path
is verified to handle noncausal MoE correctly. Another valid primary policy is
calibration for both, using the same disjoint representative calibration texts and
per-model activation statistics. Do not reuse one model's imatrix for the other,
re-quantize the existing AR Q4 file, or calibrate on the held-out test set.
Higher-precision standalone references can diagnose quality loss, but do not
assume they will fit beside the game or automatically fix model errors.

## 2. Execution, memory and sampling

| Aspect | AR baseline | Diffusion baseline | Consequence / action |
| --- | --- | --- | --- |
| Backend build | Stock llama-server | Small native HTTP/sampler layer, stock model execution | Shared GGML library; wrappers and algorithms still differ. |
| llama.cpp source | `0a1ef309cdbb9f2024f58a38fb4c42352c5db569` | Same | Matched. |
| Compiler / build / CUDA target | MSVC 19.29, Release, CUDA 12.8, SM120 | Same isolated build | Matched; preserve build hashes. |
| Hardware | RTX 5070 Ti 16 GB, driver 610.88 | Same, separate residency | Matched device; never overlap the two models unless studying that explicitly. |
| Model-layer placement | `-ngl 99` requests full offload; detailed placement not retained by the current AR launcher | 17/17 layers confirmed in log | Require equivalent actual placement validation on AR, not just health success. |
| Input embedding placement | Pinned stock loader defaults input layer to CPU | Same default; native log reports 172.69 MiB CPU-mapped input weights | Full repeating/output-layer offload is not the same as all tensors/computation on GPU. Profile before changing placement for either. |
| Runtime context | 2,048 | 512 total positions | Equalize supported task capacity, e.g. 512 for these prompts; record allocated buffers. |
| Logical / physical batch | Defaults 2,048 / 512, context-capped as applicable | 512 / 512 explicitly | One request is not the same as batch dimension one. All current prompts fit one prefill/encoder batch. Pin explicitly. |
| CPU inference threads | Auto selected; log confirms eight, batch defaults inherit | Eight explicitly; eight OpenMP confidence threads | Pin both generation/batch counts; capture affinity, polling and priority. |
| Flash Attention | Automatic, actual effective setting not retained in the audit records | Explicitly off; confirmed disabled | Record actual behavior. Keep best validated settings as primary; run off/off diagnostic for attribution. |
| CUDA graphs | Compiled/enabled | Compiled/enabled | Actual compatible graph capture/replay not separately established for both. Do not infer CUDA replay from GGML `graphs reused` counters. |
| Matmul/activation precision | Stock quantized CUDA kernel selection | Stock quantized CUDA MoE/encoder selection | Q4 describes weights, not equal activation/arithmetic precision. Record effective kernels/precision in separate diagnostics. |
| Within-request KV cache | Normal causal cache, default F16 K/V | No cache; changing masked tokens changes bidirectional states | Keep correct efficient AR caching. Disabling it would artificially handicap AR. |
| Across-request prompt reuse | `cache_prompt=false`; all six first-round `cache_n=0` | Disabled, no retained prompt state | Matched cold-request policy; separately test repeated-context reuse if it is a target use case. |
| Temperature / seed | Zero / one | Zero / one, deterministic argmax | Same greedy intent; seed is not the cause of a speed gap. |
| Top-k / top-p / min-p | Defaults 40 / 0.95 / 0.05 remain in chain | None; full-vocabulary confidence | These retain AR's best token at temperature zero; no demonstrated stochastic advantage. Set inert defaults explicitly for clarity/overhead. |
| Penalties / grammar / speculative decode | Repeat 1, frequency/presence zero, no grammar, no speculation, no LoRA | No penalties, grammar, speculation or LoRA; no layer skipping | Already broadly aligned. Grammar-only assistance for one system would need a separately labeled comparison. |
| Sampling location | CPU sampler, `backend_sampling=false` | CPU float64 full-vocabulary confidence and position selection | Different sampling work is intrinsic to this algorithm, but its implementation can be optimized. |
| Logit output | Next-token output rows for generation | All 250 sequence rows at each encoder pass | Significant avoidable diffusion implementation cost; see below. |
| Startup / application warmup | Stock empty initialization warmup plus one retained full response | One retained full response | Excluded from measured latency; use an explicitly defined warm/stable protocol for both. |
| Instrumentation / response | Stock timings and generation metadata; no output token IDs requested | Per-step host times, full canvas and visible IDs, controls | Small wrapper/serialization costs differ; measure and standardize useful metadata. |
| Runtime provenance | EXE/model hash, launch argv | EXE/model/DLL/build/source/environment hashes and placement checks | Add equivalent DLL/environment/effective-setting capture and validation to AR. |

The native path calls encoder mode with 186 prompt positions plus 64 output
positions. Pinned `llama_context::encode` forces all output rows and requests
`n_tokens * n_vocab * sizeof(float)` bytes of logit readback. For this case:

`250 * 157184 * 4 = 157184000 bytes`, about **149.90 MiB per pass**, or
**9.37 GiB logical logit readback per 64-step request**. This is calculated from
the source/data shape, not measured PCIe traffic. Only masked output positions
need full-vocabulary confidence; prompt logits and already committed output logits
are not needed for that decision. The stock graph still projects all positions.

Native instrumentation averages 1.681 s for synchronized forward/readback work and
0.321 s for sampling/reduction; the latter is about 15.9% of the 2.018 s application
latency. Those are host intervals, not pure kernel timings. Moving correct
confidence reduction to GPU and restricting final projection/readback to required
positions are plausible improvements. They need explicit encoder/model-graph/API
work and validation; there is no demonstrated flag-only fix or measured speedup
from those proposed changes. Keep full attention hidden states where required.

The numerical caveat is material: native CPU/CUDA first-pass top-1 probe agreement
is 24/24, but confidence differs by up to 0.1454. Sampling from actual CUDA logits
is independently verified; HF/native or cross-device full numerical equivalence
is not. Isolate precision, routing and attention differences using matched
high-precision one-pass/layer references before attributing task errors to the
model or declaring a backend optimization quality-neutral. Preserve failed v1
validation and the disclosed post-failure v2 protocol revision.

## 3. Workload, completion and measurement

| Aspect | AR | Diffusion | Implication |
| --- | --- | --- | --- |
| User instructions/state | Same six frozen v2 fighter cases | Same | Matched task inputs; tiny, previously inspected calibration set. |
| System instruction | Helpful assistant, plus model-template cutoff/date preamble | Same helpful-assistant instruction in native template | Preserve model-native role formatting; freeze optional date/template variables and retain exact rendered inputs. |
| Prompt tokens in actual runs | 188 per case | 186 per case | Only a small count difference here; tokens from different vocabularies are not equal work. |
| Request `n_predict=64` | Maximum generated tokens; stops on EOS | Fixed 64-position canvas | **Equal integer, unequal generation budget.** |
| Iteration budget | Decode until EOS, observed 30–39 predicted tokens | Always 64 forwards, one committed position per step | Current diffusion configuration does not exploit multi-position commitments per pass. |
| Actual reported output counts by case | 39, 30, 37, 31, 34, 36; mean 34.5 | 62, 18, 19, 18, 18, 62 visible tokens; mean 32.83 | Diffusion is not simply emitting more visible tokens on average. Counters also treat special/stop tokens differently. |
| EOS handling | Ends generation when EOS is selected | Displays prefix before EOS, but finishes all scheduled canvas work | Investigate safe prefix-resolved early completion, not naive first-EOS termination. |
| Output requirement | ACTION plus 3–40-word reason | Same stated requirement | Existing scorer allows terse/false reasons and does not prove exactly one grammatical sentence. |
| Structural completion | 18/18 | 18/18 | Natural EOS and parseable form; not semantic success. |
| Correct action | 15/18 | 12/18 | Raw completion APM ignores a material capability difference. |
| Quality generalization | Six repeated calibration cases | Same, also used to select attention/step settings | Not 18 independent tasks and not held-out quality. Configuration selection and test evaluation must be separated. |
| Fresh latency experiment | 18 unpaced responses, three rotated rounds | Same | Valid observed system latencies, no achieved APM from reciprocal latency. |
| Fresh paced comparison | No matching new AR 12-APM run | Six requests/30 s at 12 APM | Native pipeline works; a matched native AR/diffusion APM experiment is still missing. |
| Request concurrency | One outstanding | One outstanding | Matched online interactive policy. Throughput batching is a separate experiment. |
| Arrival/deadline logic | Shared client, deadline is `60000 / offered_apm` | Same | Per-cell fairness, but changing APM also changes the SLA. Separate deadline from offered load. |
| Skips and drain | Shared client records busy skips and finishes in-flight response | Same | Good accounting; measure all offered tasks and full drain. |
| Overload acceptance in capture launcher | Rejects baseline skips/deadline misses before game tests | Same | Appropriate low-load preflight, but cannot run a saturation matrix unchanged. Expected overload must be a recorded outcome rather than a protocol failure. |
| Case sequence under overload | Case indexed by offered arrival | Same | Different service times can skip different case subsets; use common balanced/randomized traces and stratify results. |
| Timing boundary | AR chat formatting done before timing; tokenization inside server | Formatting/tokenization inside request | Small asymmetry. Define common end-to-end boundary or separately record preparation time. |
| Raw output IDs | Not returned: `return_tokens` default false, recorded arrays empty | Canvas and visible IDs retained | Enable AR raw IDs before backend/reference/determinism studies; token counts are not IDs. |
| Thermal/sample protocol | Short blocks; eight NVML samples per round | About 60 samples per round | Current pilot is too short for dependable power/thermal/tail claims. |
| Capture batch architecture order | Always after all diffusion repetitions | Always first | Migration pilot rotated order, but game capture launcher does not. Counterbalance future paired batches. |
| Game / scheduler evidence | No game in this migration pilot | No game in this migration pilot | Do not infer game APM or scheduler benefit from standalone latency. |

The essential completion-budget issue is **unused work**, not just visible length.
For a low-health case diffusion displays 18 tokens yet still performs 64 complete
250-position forwards. At 64 positions/64 steps it commits one position each pass.
That is a conservative validated configuration, not a demonstration of diffusion's
best attainable latency at acceptable quality. The rejected 32-step configuration
also shows why simply reducing steps and trusting a parser is inadequate.

Use a calibration-only canvas/step/quality sweep and freeze a policy before testing.
Common response information and acceptance criteria matter more than forcing equal
token counts, which can favor one tokenizer or create padding/truncation artifacts.
An action-only workload and an action-plus-explanation workload should be separate
tracks if both are relevant; richer short/long dialogue workloads are needed for a
broader LLM paper. A deterministic threshold policy alone is not representative
of general language-model reasoning or useful NPC behavior.

## 4. Recommended baseline contract and execution order

1. **Freeze task success and split calibration from held-out evaluation.** Include
   boundary/nonboundary states and a declared explanation-information rubric;
   mechanically check policy facts where possible and review grammar/meaning when
   automation cannot. Every offered request is in the denominator. Choose a common
   acceptance target before tuning; if a model cannot meet it, report that rather
   than degrading the stronger model until accuracies happen to match.
2. **Repair weight provenance/quantization comparability.** Recover a verified AR
   high-precision snapshot, convert/quantize both with the same pinned tools and
   declared imatrix policy. Retain the current artifacts as historical system
   references. Audit actual tensor types, output/embedding precision and fidelity;
   do not assume equal Q4 labels guarantee equal quantization quality.
3. **Resolve native numerical qualification separately.** Compare matched
   high-precision HF/native one-pass and layer/routing outputs on the same device,
   then quantify quantization effects. Sampling correctness alone is insufficient
   to explain the current confidence discrepancy. Do this before promoting a
   quality-changing numerical optimization.
4. **Pin and record symmetric runtime limits.** Same GPU, explicit eight generation
   and batch threads, one sequence/request, appropriate common context capacity
   (512 suffices for current prompts plus canvas), declared cache/precision flags,
   actual offload/attention/graph behavior and startup DLL/environment provenance.
   Keep AR's correct within-request KV cache. Keep cross-request reuse off for the
   cold-request primary baseline, with a separate repeated-context experiment.
5. **Use equally serious validated optimization.** Primary baseline: best validated
   configuration for each system at the same service/quality target. Secondary
   attribution control: e.g. Flash Attention off for both. Do not handicap AR just
   because diffusion currently fails quality with automatic attention. Profile and
   address diffusion's unnecessary output projection/readback and CPU confidence
   path; retain a stock reference for overhead comparisons. Verify actual CUDA
   replay rather than just its build option or GGML graph reuse.
6. **Select diffusion canvas/steps on calibration data only.** Sweep adequate canvas
   sizes and denoising steps, reject unfinished or garbled responses, and freeze
   the deployment policy before held-out timing. Any safe EOS-prefix early exit
   must require all visible positions before EOS to be resolved and must match
   full-run visible outputs; an EOS predicted while earlier masks remain is not
   enough. Preserve a fixed full-canvas reference for validation.
7. **Standardize request/timing metadata.** Retain both rendered prompts and raw
   output IDs; pin inactive AR sampling controls rather than relying on defaults.
   Give both the same end-to-end timing boundary, and separately report preparation,
   service and validation time. Distinguish model work from IPC/serialization.
8. **Decouple SLA deadline and offered APM.** Use a common explicit application
   deadline chosen before measurement; sweep the same offered-load grid and common
   arrival/case traces for both models. Also run single-outstanding back-to-back
   service characterization if useful. Do not call `60 / mean_latency_seconds`
   measured capacity. At an easy offered load both can complete the same APM even
   though their latency/headroom differs greatly. The current capture launcher
   rejects skips/deadline misses before starting game tests; a saturation runner
   must distinguish expected overload from invalid capture/protocol failures.
   Preserve a common queue/drop policy, report per-case skipped arrivals and
   declare whether each rate uses the offered window or elapsed time through
   drain. Retain both window and drain durations; short runs magnify this effect.
9. **Measure sustained paired trials with balanced order.** Run AR and diffusion
   only, with retained matching warmup/stability criteria, repeated baselines,
   sufficient duration/samples, balanced AB/BA orders and recorded clocks/power/
   temperature. Avoid the legacy PyTorch block's long heating effect in the final
   two-system baseline. Use per-case coverage and trial-level variation; acquire
   enough independent trials for the intended statistical/tail claims.
10. **Qualify the game and scheduler as additional controlled dimensions.** Complete
    survival visibility/viewport/load gates; then run game-only, each model-only,
    and each unrestricted model-plus-game condition with identical scene, camera,
    resolution, cap, warmup, deadlines and full aligned drain coverage. Each
    scheduled backend needs its own checkpointed unrestricted control and stock
    optimized reference. The current diffusion step boundary averaged 31.46 ms
    (26.65–44.56 ms observed in round one): that is a cooperative control granularity,
    not a measured single nonpreemptible GPU kernel. Smaller validated chunks and
    renderer admission are still required; the historical AR integrated observer
    and stock external AR server are different execution modes.

For the primary service comparison report **correct, complete, on-time actions per
minute**, all-offered success fraction, latency, skips/errors and per-case quality.
For the paper's scheduling question add frame-time distributions, long-frame
fractions, quality-qualified APM versus rendering impact, residency/headroom and
within-system scheduled-versus-unrestricted changes. These allow meaningful
complete-system conclusions despite different model architectures. A claim that
the diffusion architecture itself is superior requires additional matched-model/
training/capability controls beyond these two checkpoints.

## Evidence locations

Maintained sources: `dllm/benchmark_native_migration.py`, `dllm/measure_http.py`,
`dllm/response_contract.py`, `dllm/quantize_llada_gguf.py`, `dllm/native_backend.py`,
`tools/native-diffusion/LegoDiffusionWorker.cpp` and
`tools/Run-LegoDllmCaptureBatch.ps1`. Pinned upstream sources:

- [`llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/0a1ef309cdbb9f2024f58a38fb4c42352c5db569/src/llama-context.cpp):
  encoder all-row output/readback, context/cache defaults and GGML graph reuse.
- [`llada-moe.cpp`](https://github.com/ggml-org/llama.cpp/blob/0a1ef309cdbb9f2024f58a38fb4c42352c5db569/src/models/llada-moe.cpp):
  no-cache noncausal attention and full-position output projection.
- [`common.h`](https://github.com/ggml-org/llama.cpp/blob/0a1ef309cdbb9f2024f58a38fb4c42352c5db569/common/common.h),
  [`sampling.cpp`](https://github.com/ggml-org/llama.cpp/blob/0a1ef309cdbb9f2024f58a38fb4c42352c5db569/common/sampling.cpp),
  and server README: sampling/cache/batch/warmup defaults and `return_tokens`.
- [`llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/0a1ef309cdbb9f2024f58a38fb4c42352c5db569/src/llama-model.cpp):
  input-layer CPU placement; full repeating-layer offload does not mean zero CPU work.
- `ggml/src/ggml-cuda/ggml-cuda.cu`: actual CUDA capture/replay compatibility is
  distinct from the `n_reused` GGML graph-topology counter.

Raw local audit script/data: `local/audit-ar-dllm-config-20261201.py/.json`.
Original experiments remain `matched-native-migration-01`,
`native-paced-integration-01`, `native-q4-validation-03` and quality-screen/failed
diagnostic directories. See [the migration results](LLAMA_CPP_DIFFUSION_RESULTS_2026-12-01.md)
for preserved performance evidence. The audit proposes baseline changes; none of
those proposals should be relabeled as already implemented or validated.
