# Handoff: Saria editing dataset prepared; scheduling direction changed

Read [the workload/provenance notes](SARIA_DIALOGUE_WORKLOAD_2026-12-06.md).
The user now prefers occasional deadline-sensitive NPC dialogue edits, with Dream
compared against itself. APM/AR comparison is secondary. They explicitly deferred
semantic accuracy benchmarking while focusing on performance. Preserve previous
datasets/results as historical regression evidence.

## Completed

- Downloaded the original-N64-attributed English USA fan text-dump mirror. The
  original host is suspended; exact ROM revision and mirror lineage remain
  unverified. Full snapshot contains2,159 message cells, not a speaker-tagged script.
- Curated25 Saria entries, two target tones each:50 angry/sad rewrite requests.
  Choices are fixed metadata; speaker attribution is manual/actor-code-assisted.
  Non-exhaustive subset; two known source-spacing defects are explicitly flagged.
- Final private dataset: `local/datasets/oot-saria-20261206-04`, with
  `source.html`, `script.txt`, `script-messages.json`, `saria-dialogues.json`,
  `editing-workload.json`, `tokenizer-inputs.json`, `summary.json`, `manifest.json`
  and successful `status.json`. Earlier01/02/03 records remain preserved.
- `dllm/prepare_saria_dialogue.py` reproduces the private dataset from saved HTML
  or the documented HTTPS source. `dllm/configs/saria_dialogue_selection.json`
  publishes only offsets, hashes and annotations; no game dialogue. Five tests
  use invented text. Metadata-only public evidence is under
  `docs/results/saria-dialogue-2026-12-06`.
- Input sizing:25 unique source dialogues6–62 tokens, mean18.12, SD11.91;
  50 chat-formatted prompts124–182 tokens, mean137.84. Two originals exceed32
  tokens. No output canvas was selected. Do not truncate to the old32 positions.
- Private audit: `runs/saria-dialogue-20261206/preparation-audit-01.json` passes
  all output hashes, exact prompt reconstruction, cardinalities, choice handling
  and tokenizer bytes against the existing primary Dream source. No inference ran.

## Next, within the user's direction

1. Implement native constrained editing: existing text canvas plus editable mask,
   preserving fixed text and choices. Current backend produces a blank response.
2. Choose/qualify an appropriate static editing canvas; pass count stays variable.
   Old32-position limits and old fighter quality target do not define this workload.
3. Add two compute controls: predict a complete pass budget before admission, and
   trigger finalization with a measured margin before the dialogue deadline.
   Current abort is not a usable edited response. Retain the latest complete
   candidate or original text as a separately identified fallback.
4. Characterize this editor, then compare unrestricted and scheduled Dream with
   aligned game frames. Measure latency/deadline success and active editing-burst
   frame impact. Never report fallback/unfinished text as a successful fresh edit.
5. Semantic accuracy can remain deferred now; do not claim correctness of tone,
   preservation or readability from structural checks alone. Preserve enough
   inputs/outputs to evaluate later. Fresh final-paper evaluation remains future.

The active model service remains the compute baseline in
[the preceding handoff](HANDOFF_2026-12-05_COMPUTE.md):32 positions,32 scheduled
default passes,31 actual forwards, qualified4/8/16/32 schedules. No native source,
weights, DLLs or active manifest changed during dataset preparation. Old raw
audits may still require the archived441 source override. No game/UAC batch is
running; new captures need fresh operator readiness/elevation as before.

Checks pass:96 Python tests,29 JavaScript tests, two trace tests,24 PowerShell
parses, publication scan and diff check. Dataset preparation ran on CPU only.
