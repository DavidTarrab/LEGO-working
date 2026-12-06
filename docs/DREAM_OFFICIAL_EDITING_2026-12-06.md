# Official Dream GPU editing investigation

The original Dream GPU implementation also produces weak edits on this workload.
There is no demonstrated single native-backend bug explaining all the bad text.
Random ordering, copying under conservative settings, and weight quantization
each deserve attention. We have a usable official GPU reference now; this study
does not select a new serving default or establish semantic accuracy.

## What ran

Used the unchanged publisher model and `diffusion_generate` from Dream-v0-Instruct-7B
revision `05334cb9faaf763692dcf9d8737c642be2b2a6ae`. All339 original tensors were
loaded entirely on the RTX5070Ti in BF16, with SDPA and no CPU offload. Original
shard hashes match the pinned download manifest. Resident PyTorch allocation after
loading is14.23 GiB. Runtime is torch2.7.1+cu128, transformers4.53.2, driver610.88;
this is not the older torch/transformers environment recommended by the README.

Compared the exact prompts, positions and seed11 from the preceding ten-entry
sweep at24 scheduled passes, under two publisher recipes:

- `origin`, temperature0.6, top_p0.95 from the
  [token-control example](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/demo_token_control.py).
- `entropy`, temperature0.2, top_p0.95, alg_temp0 from the
  [README](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/README.md).
  The README warns that random origin ordering can degrade some tasks.

Three paths: official BF16/original weights, official GPU generator with our
Q4_K_M GGUF weights dequantized and rounded to BF16, and the existing native Q4
editor. The GGUF bridge uses the pinned GGUF library and the original tensor-name
mapping; verified Dream conversion uses direct Q/K layout. BF16 versus this
dequantized path changes weight representation while retaining the same official
generator, arithmetic dtype and Torch seed. Native additionally changes RNG,
kernels and sampling arithmetic, so its outputs are not expected to match exactly.

## Observations

| Path,24 passes | Origin empty / unchanged | Entropy empty / unchanged |
|---|---:|---:|
| Official original BF16 |0 /0|0 /5|
| Official dequantized Q4 |0 /1|0 /8|
| Native Q4 |0 /0|1 /6|

Each cell describes ten requests. Nonempty and changed do not mean grammatical,
angry, accurate or useful. These are one-seed development observations, not quality
scores or a randomized comparison. Origin samples, in particular, remain uneven.

The official original and dequantized models both produce this same malformed
output on the friendship example:

> Saria, Link, Link, and Link, Link, Link.

Thus that failure is not specific to native C++ or Q4. Quantization nevertheless
changes other paired results substantially. For the calling-Link example,
original weights produce a grammatical rebuke; the Q4 bridge instead produces:

> You think I can't supposed to know you hear me, Link?

This demonstrates an additional grammatical failure after changing the weight
representation in that paired run. It does not establish a general quantization
effect size or prove exact native numerical parity. Replacing origin with entropy
is not a sufficient fix either: inspected wording is often more conservative,
but five or eight originals are copied by the official variants.

Eight additional original-BF16 requests test96 passes on four selected weak
examples:0709,0780,0851,0225, both recipes. All are nonempty. Both friendship
outputs copy the source; entropy also copies the longer separation passage.
Three of four entropy outputs are identical to their24-pass versions. Higher
pass count is not a reliable remedy for tone editing here. This is a small
follow-up, not a new sweep or held-out evaluation.

## Useful pieces reused

`dllm/investigate_dream_editing.py` is a focused runner using the publisher's
actual generator. It supports original weights, the Q4 bridge, selected cases,
pass budgets and a fixed source suffix. It writes requests, outputs, IDs and
basic configuration directly, without a new test framework.

The publisher token-control hook is adapted directly: install fixed source
tokens initially and after every update. An item-name/suffix experiment keeps
source token positions7..10 fixed in case0882, under both recipes and both
official/native paths. All four preserve visible fixed text and return the
unchanged source. The hook works, but this test supplies no evidence that it
improves tone. The native editor already supports the equivalent editable mask.

The official standard sampler only fills currently masked positions. It does
not automatically revise filled text. The documented hooks permit a future
custom revision policy, which is still separate work. No new EOT constraint,
revision policy, deadline finalization or renderer admission was added here.

## Windows loading fix and limits

Direct `from_pretrained` crashes inside the Windows memory-mapped tensor loader,
before inference. A small streaming loader reads one original tensor at a time
and transfers it to GPU, retaining real rotary buffers and verifying the loaded
name set. The model forward and generation source remain unchanged. This loader
is also sufficient to run the full BF16 model on this machine at these lengths.

Preserved smoke attempts:01 fails on an unset cache path;02 exits abruptly during
loading;03 captures an access violation in PyTorch storage slicing;04 streams
successfully and completes one additional short edit. These are distinct from
model generation failures. No dependency downgrade or global environment change
was needed. The reference's large GPU residency is recorded; its timings are not
an optimized native performance baseline.

Private root: `runs/dream-official-editing-20261206`. Six comparison directories
contain72 responses (60 main, eight high-pass, four fixed-suffix), with the extra
successful smoke stored separately. `comparison.md` contains every original and
output; `findings-01.json` records metadata. Public
[evidence](results/dream-official-editing-2026-12-06/findings.json) contains hashes
and classifications only. The ten native24-pass origin canvases reproduce the
preceding sweep exactly. Python compilation, focused actual-GPU runs, weight/name
checks and publication/diff checks are the validation for this prototype change.
No broad new harness was introduced. Primary manifest, models, native executable,
DLLs and serving defaults are unchanged.

The practical next question is whether a small revision policy improves grammar
at an acceptable cost. This investigation provides the GPU reference needed to
test that question without attributing every failure to our native backend.
