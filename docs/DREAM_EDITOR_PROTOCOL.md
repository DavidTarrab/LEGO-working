# Bucketed native Dream editor: first example protocol

This is the frozen v1 greedy/fixed-EOS protocol. The later
[publisher setup review and GPU results](DREAM_EDITOR_RESULTS_2026-12-06.md)
supersede those dialogue defaults with masked-tail origin sampling, while
preserving this original qualification and every unsuccessful example.

Implement a separate editor executable without changing the active32-position
primary service, original native references, compact sampler, DLLs or weights.
The first goal is one actual Saria angry edit and a correct reusable editing path.
No accuracy benchmark, deadline algorithm or performance improvement is selected.

## Request contract

An opt-in `edit` object supplies original ordinary token IDs and a boolean mask
of positions allowed to change. Fixed positions remain unchanged. The native
worker independently selects the smallest16/32/64/96 bucket that accommodates
the original plus max(8,ceil(original_tokens/4)) growth positions and one terminal
EOS. Python makes the same calculation. An explicit inconsistent canvas is an
error. Buckets select execution shapes, not simultaneous batching or queueing.

Only editable original positions and growth positions are masked. The terminal
EOS is fixed. A source with no editable positions is an identity operation with
zero model calls. Complete publisher float32 transfer schedules are computed over
the actual masked-position count, not total bucket length. Enabled pass counts
are4/8/16/24/32, selected before the request. Unused steps retain logical checkpoints
while omitting model calls. The same loaded model serves every bucket.

Reject control tokens in source text, malformed masks, unsupported passes,
overflow and mismatched explicit buckets. Verify fixed IDs and zero unresolved
masks after execution. A generated EOS that hides protected source text is a
failed edit, not a complete response. These structural checks do not score tone,
readability or factual quality.

## Frozen qualification before the demonstration

1. CPU protocol fixtures cover rounding/reserve, initialization, sparse editable
   positions, fixed suffixes, zero-edit behavior, invalid requests and protected
   text hidden by EOS. Retain existing numerical guard and real CUDA unit checks.
2. Invented repeated forest-gate lines exercise all four buckets at16 and24
   passes, preserving all original positions except the last. Add an identity
   request and one preselected Saria request: `oot-saria-0882-angry`,16 passes,
   protected source-token ranges[0,1) and[6,11). Tokenize from the private final
   dialogue dataset. Do not change this selection after seeing the output.
3. Run CPU confidence reference, CUDA confidence with every actual forward
   verified, then normal CUDA confidence. All complete canvases, visible IDs and
   content must match across modes on the same CUDA model/quantization. Record
   actual runtime placement, driver, revision, binary/DLL/model hashes and source.
4. On the production server, verify native/HF example prompt tokenization, reject
   invalid masks/control-token inputs/buckets/passes, pause after a real completed
   forward, hold, resume identically, stop while paused with409 and recover.
5. Save and show the final preselected ordinary CUDA result after controls.
   Preserve all failures and unsuccessful outputs. No rewritten demonstration,
   best-of sampling, latency speedup or fresh accuracy claim.

This first editor does not implement deadline-triggered finalization or renderer
admission. The existing stop action aborts. Original text and intermediate canvas
metadata are available for later complete-candidate/fallback work, which needs its
own execution and completion protocol. Per-request canvas size stays fixed.
