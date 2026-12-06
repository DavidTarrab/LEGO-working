# Ten-entry dialogue pass sweep

Predeclared development sweep requested by the user:10 Saria originals and70
angry rewrites at4/8/16/24/32/64/96 scheduled passes. No retries, output selection,
prompt retuning, model-confidence CPU reference or semantic scoring. All outputs,
including empty, unchanged and awkward text, must remain in the result.

`dllm/sweep_dream_dialogue.py` freezes ten short/medium entries before inference:
0709,0725,0779,0780,0815,0851,0879,0882,0225,1900. They cover greetings, leaving,
safety, friendship/separation, music and instructions. This is a selected
development subset, not a random sample or a held-out quality benchmark.

Use current isolated editor build03 and the existing origin/control qualification.
The official user-only chat template, origin sampler, temperature0.6, top_p0.95,
seed11, prompt text, editable mask and bucket remain fixed within each entry.
Only scheduled passes vary. A different pass count changes the stochastic update
trajectory; outputs are separate full runs, not intermediate views of one run.
The entry's source length plus growth determines its fixed bucket. Actual model
calls can be fewer than scheduled passes because zero-transfer steps are skipped.

One persistent GPU model serves all70 requests, entry-major with ascending pass
count. This order is for qualitative inspection, not balanced timing measurement.
The script validates every canvas, work ledger, GPU sampling call count, prompt
length and decoded output IDs, and preserves raw data before checking. Empty
outputs are failed edits even when their canvases contain no masks. Unexpected
protocol errors stop the batch with durable status. Existing directories are
never overwritten. A separate `--audit-only` invocation rereads the full matrix.

Shared private root: `runs/dream-dialogue-sweep-20261206/study-01`. Full originals,
requests, outputs, IDs and the80-cell comparison stay private. Publish only
metadata/hashes. Document completion, failures and a saved audit after execution.
This sweep adds no game scheduling, deadline-finalization or quality claim.
