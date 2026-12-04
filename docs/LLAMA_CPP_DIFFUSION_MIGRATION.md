# Native llama.cpp diffusion migration

The migration uses pristine llama.cpp `0a1ef309cdbb9f2024f58a38fb4c42352c5db569`,
the same revision as the integrated AR engine. An isolated Release/CUDA SM120
build enables stock CUDA graphs and builds both the AR server and diffusion
worker. The existing integrated build, dependencies, raw runs and checkpoints
remain preserved. No custom CUDA kernels or model-graph fork are introduced.

## Model and sampler

`convert_llada_gguf.py` verifies all three original checkpoint-shard hashes before
calling the pinned upstream converter. `verify_gguf_conversion.py` then compared
all 3,219 HF tensors with the 195 merged GGUF tensors: every unquantized value,
expert ordering and the stored chat template matched exactly. The stock quantizer
produces Q4_K_M (the AR quantization family) and Q8_0 candidates from this BF16
conversion. Neither is the preserved bitsandbytes NF4 representation.

The upstream diffusion example has a zero-temperature sampling/default-filter
pitfall and counts total sequence length in its block arithmetic. Our small
request/sampler layer therefore states the publisher single-block greedy rule
explicitly: fixed canvas, argmax over full vocabulary, confidence from full-vocab
softmax, and the quotient/remainder transfer schedule. Exact confidence ties
choose the earlier canvas position. The underlying attention/MoE/linear execution
is the stock GGML/CUDA implementation. Encoder mode performs full noncausal
sequence forwards; no autoregressive KV-cache reuse is asserted. All encoder
positions are requested as outputs, matching upstream encoder requirements.

An independent OpenMP CPU confidence reduction reads synchronized native CUDA
logits. The production path does not write probe files. HTTP health/control
remain available during generation; one owner submits model work. Pause is
acknowledged only at synchronized whole-step boundaries. Renderer-controlled
admission and finer bounded chunks remain separate work.

## Validation protocol and numerical limitation

Protocol v1 required absolute CPU/CUDA winning-probability differences below
0.02. It failed despite 24/24 matching first-pass token choices for Q4_K_M and
23/24 for Q8_0. Separate unquantized BF16 diagnostics also showed probability
differences (up to about 0.058). Attention/cuBLAS/TF32 diagnostic variants did not
establish that assumed parity. All failed directories are preserved. The root
cause of those cross-backend probability differences has not been isolated; do
not claim CPU/CUDA or cross-precision probability equivalence.

Protocol v2 keeps the CPU/CUDA comparisons as explicit diagnostics and checks
the sampler directly against retained **actual CUDA logits**. Independent PyTorch
float64 softmax/argmax and position selection must match native probabilities
within 1e-8 and exactly reproduce the first-step canvas. It additionally requires
the predeclared 90-percent CPU/CUDA top-1 probe agreement, exact native/HF template
and token IDs (including Unicode), repeated native output IDs, pause/resume
equality, frozen progress, cancellation/recovery and rejection of invalid requests.
This protocol revision follows the v1 diagnostic failures; it must not be described
as a preregistered numerical-equivalence result. Response quality is another gate.

## Reproduction and provenance

Set the workspace storage root and enter the maintained DLLM environment first.
Build with `tools/Build-LegoDiffusion.ps1`, then run the conversion, exact-value
verification and quantization tools with fresh output directories. Model assets,
build outputs, raw logits and machine paths stay ignored. Server preparation
hashes GGUF bytes, executable, DLLs, build-source inputs and selected runtime
environment settings before timing, and confirms complete CUDA layer placement.

`dllm/native_backend.py --binary BINARY --model GGUF --output-dir NEW_DIR`
launches an owned server; Ctrl+C cleans up its child. `--prepare-only` writes the
native configuration for a process-owning orchestrator. The existing HTTP client
and external game runner use the same prompts, scheduled-arrival timing, completion
rubric and offered-arrival ledgers for this backend.

Native quality/latency characterization is now recorded in
[the migration results](LLAMA_CPP_DIFFUSION_RESULTS_2026-12-01.md): the selected
64/64 configuration reduced mean application latency from 32.929 s to 2.018 s
(16.32x) across three rotated six-case rounds. Report this fixed-budget migration separately
from tuning the number of denoising steps, and disclose precision and quality
differences. A native implementation does not itself establish game admission.

The six-case calibration selected Q4_K_M, Flash Attention **off**, 64 positions
and 64 steps for repeated comparison. Automatic Flash Attention reduced policy
accuracy to 2/6 versus 4/6 with it disabled. At 32 steps the structural parser
accepted all six replies, but manual inspection found malformed wording, so that
faster candidate is not promoted. The capture launcher defaults to llama.cpp;
`-DiffusionEngine pytorch` explicitly preserves the historical path. Native
captures require an explicit GGUF and matching clean native validation and use
the AR server from the same isolated build directory. Scene/foreground gates
remain pending independently of this backend migration.

Native capture gates bind the validated runtime DLL set/hashes and numeric/graph
environment in addition to the model, executable and native source inputs. The
launcher confirms complete CUDA model-layer placement before starting requests.
The selected 30-second paced integration check completed all six cases at 12 APM
without skips/deadline misses; action correctness remained 4/6. These are calibration
and standalone results, not maximum capacity or game performance.
