# Primary dense pair: Dream 7B and Qwen2.5-7B

**4 December update:** the original migration settings/results below describe
the 64-position/32-pass CPU sampler. The primary service now uses **32 static
positions and compact GPU predictions**, with 32 passes as a reference default
and qualified 4/8/16/32 schedules selectable before requests. Read
[the new results and current contract](DREAM_STATIC_CANVAS_RESULTS_2026-12-04.md).
Original binaries, qualification and settings remain archived; new captures
must freeze the updated configuration. The separate 95% quality target is unmet.

The user selected a dense primary pair to focus the project on single-GPU game
and diffusion scheduling without expert routing as an additional variable.
The historical Llama 3.1/LLaDA-MoE results and failures remain historical evidence;
their frozen configurations and game plans do not qualify this new pair.

The maintained settings are [primary_pair.json](../dllm/configs/primary_pair.json).
Only a successful new migration qualification may activate the private runtime
manifest at shared storage `models/primary-pair.json`.

## Completed migration

Qualification at clean source `d290359` completed successfully and the new pair
is activated. Both have exactly **7,615,616,512 learned parameters**,339 tensors,
and exact original-to-BF16 tensor/template verification before stock Q4_K_M.
The [portable migration evidence](results/dream-qwen-migration-2026-12-02.json)
contains hashes, raw selected calibration texts/IDs, controls and memory samples.

| Observed migration check | Qwen AR | Dream diffusion |
| --- | ---: | ---: |
| Fully formed, naturally ended calibration replies | 18/18 | 18/18 |
| Correct action and explanation | 15/18 | 16/18 |
| Exact HF/native tokenized calibration prompts | 18/18 | 18/18 |
| Actual CUDA model-layer offload | 29/29 | 29/29 |
| Actual Flash Attention | Enabled | Enabled |
| Diagnostic mean application latency | 214.4ms | 2,406.2ms |
| Maximum sampled whole-device memory | 5,554.18MiB | 5,720.24MiB |

All18 rendered input-ID sequences are also identical across the two systems.
AR measured/warmup/repeat responses all report cache_n=0. All18 Dream full versus
masked-readback canvases match; the first-pass independent actual-logit reference
checks64 preceding rows, token choices, confidence and transfer counts. Repeated
IDs match. Pause acknowledged after two synchronized steps; progress stays frozen
during the hold; resume, stop while held and recovery all pass. Unqualified Dream
budgets are rejected. The actual primary manifest/serve code was also exercised
for both members, selecting the correct new GGUF and cleaning up owned processes.

These are calibration/correctness diagnostics, **not achieved APM, a latency
speedup against the old models, equal-quality evidence or a blind test**. NVML
sample maxima include the display/background device load and model startup;
they do not prove exact peak allocation or game/model co-location. No games were
launched in this migration and no scheduling implementation was added.

Qwen Q4 SHA256:
`6945cbccb48b74cc3d1023a144db4cf150d80173754ac9f5c3a805ec67f1a026`.
Dream Q4 SHA256:
`d11c987286501fe8eb302440d532aa97ecb14f9c6dee2727f480127c78e70871`.
Their files are4,683,074,080 and4,683,073,632 bytes respectively. Original BF16
snapshots remain private; temporary derived BF16 GGUFs were released only after
successful exact verification, quantization and hash recording.

The initial per-AR shared-input status was emitted before the Dream stage checked
the pair. Final activation derives shared-input agreement from both retained
tokenizer-check files, and future qualification updates both flags after that
check. Original qualification/initial activation records are preserved; this
metadata correction changes no model, request, output or timing.

| Property | AR | Diffusion |
| --- | --- | --- |
| Model | Qwen/Qwen2.5-7B-Instruct | Dream-org/Dream-v0-Instruct-7B |
| Immutable revision | a09a35458c702b33eeacc393d103063234e8bc28 | 05334cb9faaf763692dcf9d8737c642be2b2a6ae |
| Architecture | Dense Qwen2 | Dense Dream, same main tensor dimensions |
| Layers / width | 28 / 3,584 | 28 / 3,584 |
| Attention / KV heads | 28 / 4 | 28 / 4 |
| FFN width / vocabulary | 18,944 / 152,064 | 18,944 / 152,064 |
| Weight preparation | Verified original BF16 -> stock Q4_K_M, no imatrix | Same procedure and pinned converter/quantizer |
| Context / batch / microbatch | 512 / 512 / 512 | Same |
| Threads / concurrent requests | 8 / 1 | Same |
| Attention | Causal; within-request F16 KV cache | Noncausal full-sequence encode; no reused K/V |
| Cross-request prompt cache | Disabled, cache_n=0 checked | No retained prompt state |
| Generation | Greedy EOS, maximum64 tokens | Greedy maskgit_plus,64 positions/32 steps starting budget |
| Flash Attention | On | On, subject to new qualification |
| CUDA graphs | Enabled | Enabled |

Architecture sources: [Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/config.json),
[Dream configuration](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B/blob/05334cb9faaf763692dcf9d8737c642be2b2a6ae/config.json),
and [Dream paper](https://arxiv.org/abs/2508.15487). Dream uses the Qwen2.5-7B
backbone, with additional diffusion training; weights, instruction tuning,
attention semantics and output quality are not identical. Matching architecture
does not establish equal capability or isolate every training difference.

## Correct Dream generation

Dream's publisher generation code shifts logits by one position: canvas token i
uses the preceding sequence row. This differs from the historical LLaDA sampler.
The native worker checks its `dream` architecture, mask151666, EOS151643 and
one-row shift before serving. The selected host-copy optimization requests the
preceding rows, including the last prompt row, while preserving full transformer
and output-projection execution. Full and masked copies must produce identical
canvases on every calibration case in migration qualification.

The chosen deterministic algorithm is the publisher-supported `maskgit_plus`,
temperature0, no top-k/top-p filtering, eps0.001. Its float32 timestep schedule is
computed explicitly with CPU torch.linspace and retained in the server config.
Zero-transfer steps still execute, and the final step commits the remaining
positions. This is not LLaDA's quotient/remainder schedule. Confidence reduction
uses the existing native CPU float64 full-vocabulary softmax, with ascending
position as the exact-tie rule. These arithmetic/tie choices are explicit;
publisher CUDA floating-point execution is not asserted bit-identical.

Dream requests must match the server's qualified position/step budget. Changing
that budget requires a newly prepared server/configuration.64/32 is a migration
starting point, not a proven optimum; the historical35/35 result does not transfer.
EOS is model-specific: Dream151643 and Qwen151645. Do not truncate text to invent
natural termination or silently use the other model's EOS.

Reference: [pinned Dream generation code](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B/blob/05334cb9faaf763692dcf9d8737c642be2b2a6ae/generation_utils.py).

## Reproduction and gates

1. Set `LEGO_STORAGE_ROOT` to the shared ignored storage directory before
   dot-sourcing the environment helper. Use process-only PowerShell policy bypass.
2. Download both immutable original snapshots. Record model revision, LFS SHA256
   and Git-blob hashes for small files. Require every indexed shard and verify
   every downloaded source file, including tokenizer and reference code.
3. Build a fresh isolated binary directory with `Build-LegoDiffusion.ps1
   -SelectiveEncoder -BinaryDirectory NEW`. Reusing compilation objects is
   permitted; historical EXEs/DLLs must not be overwritten. Run the native sampler
   tests, including Dream's first-position preceding-row check.
4. For each model run `dllm/prepare_dense_pair.py --profile dream|qwen
   --source-root ROOT --upstream PINNED_SOURCE --quantizer QUANTIZER
   --output-dir NEW [--release-bf16]`. Each verified source manifest is named
   `dream-verified.json` or `qwen-verified.json`, with snapshots under those names.
   It checks every original tensor against the BF16 GGUF, the exact native chat
   template, then applies the same stock Q4_K_M quantizer without imatrix. Unlike
   Llama conversion these pinned Dream/Qwen paths use direct Q/K tensor layouts.
   An intermediate BF16 may be released only after successful verification,
   quantization and hash recording. Original weights and metadata remain.
5. Commit source, then run `dllm/qualify_dense_pair.py --binary-dir BIN
   --models-root MODELS --sources-root SOURCES --gpu-sampler NVML_SAMPLER
   --output-dir NEW`. It checks all18 calibration native/HF templates/token IDs,
   identical input IDs across systems, complete outputs, AR cold-cache counts,
   repeats, actual CUDA layer placement, all18 full/masked Dream canvases,
   first-pass raw-logit sampling/shift/schedule, acknowledged mid-generation
   pause, frozen progress, identical resume, cancellation/recovery and invalid
   budgets. Coarse device telemetry includes model startup and generation.
6. Activate with `dllm/primary_pair.py activate --qualification QUAL
   --binary-dir BIN --models-root MODELS --sources-root SOURCES`. Activation
   requires all calibration responses complete and passing migration controls,
   then binds EXE/DLL/model hashes. It records calibration scores separately and
   **does not claim a fresh blind quality target passed**.
7. Serve either member using `tools/Run-LegoPrimaryModel.ps1 -Architecture
   ar|diffusion -OutputDirectory NEW`. This reads only the activated primary
   manifest and rejects changed binaries/models/settings. Explicit environment
   overrides remain explicit. The default AR model path now selects Qwen rather
   than the historical `model.gguf`.

Private preparation/data roots for this migration are
`local/models/dream-qwen-sources-20261202-01`,
`local/models/dream-qwen-gguf-20261202-01`,
`local/build/dream-qwen-20261202-01/bin`, and `runs/dream-qwen-20261202` relative
to the outer shared workspace. The private migration chain writes durable phase
status and child stdout/stderr; it stops on failure rather than activating a
partially qualified pair. Never overwrite its failed directories.

## Limits and next work

The original18 states remain calibration. The96 previously inspected held-out
states must not become a new blind test through a model rename. A new prospective
quality protocol/test is needed before paper-level equal-quality comparisons.
Migration timings are descriptive instrumentation, not a sustained offered-load
comparison, and separately measured game/model memory does not prove co-location.

The corrected survival package and scene/input/visibility qualification remain
available. The old MoE elevated pilot is superseded; its convenience UAC launcher
has been disabled to prevent a late readiness reply from launching the wrong
pair. This migration launches no game capture and implements no renderer
admission. Next scheduling work should measure chunk/IPC/checkpoint overhead,
validate output-equivalent bounded chunks, and connect actual renderer admission
with matched optimized and checkpointed-unrestricted controls for this new pair.
