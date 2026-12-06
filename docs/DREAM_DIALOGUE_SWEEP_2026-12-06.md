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

## Completed result

Study01 completes all70 requested GPU responses at frozen clean source
`93ba2e2`. There are67 nonempty responses, three empty outputs and two exact
copies of the source. All70 canvases and actual-work ledgers pass structural
checks, including the excluded empty outputs; absence of masks is insufficient
for usable dialogue. The second saved audit reproduces the first byte for byte,
and the physical frozen Python source bytes match. Every visible output is
independently decoded from its recorded output IDs using the pinned tokenizer.

| Scheduled passes | Calls at16 positions | Calls at32 positions | Calls at64 positions | Empty /10 | Unchanged /10 |
|---:|---:|---:|---:|---:|---:|
|4|4|4|4|0|2|
|8|7|8|8|1|0|
|16|11|14|15|1|0|
|24|11|17|21|0|0|
|32|10|22|28|0|0|
|64|15|24|36|0|0|
|96|14|27|45|1|0|

Those actual-call counts follow this seed and fully editable bucket; they are not
universal averages or latency guarantees. Three sources use16 positions, six use32,
and one uses64. Source token lengths are6..41. The empty cells are0780/8,
0851/16 and0225/96. Copies are0725/4 and0879/4. Higher pass counts do not
consistently improve inspected text. Examples include altered relationships,
dropped instructions/facts, truncation and grammatical errors. These observations
do not constitute a scored accuracy result. The corrected sampler fixes the
earlier single-example setup failure but is not robust across these ten cases.

Full80-cell private display: `study-01/comparison.md`; raw `responses.json`
includes every request, response, canvas, ID and check. `audit.json` and
`saved-audit-02.json` verify the matrix, decode, sampler settings, zero full-logit
D2H, prompt counts, actual forwards, model/runtime hashes, placement and cleanup.
Public [metadata evidence](results/dream-dialogue-sweep-2026-12-06/sweep-evidence.json)
retains output/source hashes and all70 classifications without the game dialogue.
The active primary manifest/model/native runtime remains unchanged. No retries,
quality-based selection, new CPU model reference or game batch ran.

Portable checks pass:102 Python tests,29 JavaScript tests, two trace tests,
25 PowerShell parses, byte compilation, publication scan and diff check.
Selected evidence hashes are verified against staged Git blobs before commit.
