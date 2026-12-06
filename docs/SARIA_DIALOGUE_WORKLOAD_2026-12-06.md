# Saria dialogue editing: initial performance workload

The current research direction is deadline-sensitive NPC dialogue editing with
Dream sharing one GPU with game rendering. Compare Dream's scheduling policies
against its own unrestricted execution. AR is optional. APM and the fighter
decision dataset remain historical/regression evidence. Semantic accuracy is
deferred while we build the editing and deadline-performance paths.

## Download and provenance

The downloaded [U.S. English text-dump mirror](https://giocatorinintendo.wordpress.com/text-dump/oot-eng-usa/)
labels its source Ocarina of Time, NTSC English. It contains 2,159 message cells,
including dialogue, item descriptions and UI text. The full HTML snapshot and
parsed script are stored privately. This is a fan transcription attributed to
the original Nintendo64 edition, not independently verified ROM bytes or a
specific cartridge revision. It is not a modern remake/3DS script selection.

The original Zelda Legends dump host currently returns an account-suspended
page. The [davogones N64 text dump reference](https://gamefaqs.gamespot.com/n64/197771-the-legend-of-zelda-ocarina-of-time/faqs/20240)
is retained, but the mirror's exact lineage is not independently established.
Do not label the mirror Nintendo-authored data distribution or claim exact
ROM-version provenance. No ROM was downloaded.

Saria's [actor source](https://github.com/zeldaret/oot/blob/1bef952ff61a6dd1945c7887c1babd94efe95f72/src/overlays/actors/ovl_En_Sa/z_en_sa.c)
helps identify scene contexts. The actor blob is pinned at
`a9bf9dec76e29b8c673361dc3361548f56ef6c7e`. Speaker attribution remains manual:
the subset is not generated from a complete game control-flow/message-ID map.
Source-cell indices are snapshot offsets and must not be called ROM message IDs.

Only metadata, selection offsets/hashes, preparation code and tests are published.
The full script, Saria text, prompts and tokenizer IDs stay in ignored `local/`.
The [metadata index](results/saria-dialogue-2026-12-06/file-index.json) binds
the [source manifest](results/saria-dialogue-2026-12-06/source-manifest.json),
[input summary](results/saria-dialogue-2026-12-06/summary.json) and
[preparation audit](results/saria-dialogue-2026-12-06/preparation-audit.json).

## Initial cases and measured input sizes

The curated initial subset has **25 Saria dialogue entries and 50 edit requests**,
one angry and one sad request per entry. It covers forest greetings/farewells,
Mido-related advice, reunion, the Forest Sage scene, the meadow/song lesson,
song contact and the Forest Barrier. It is not exhaustive; unreviewed mask
reactions and most song-contact hints are excluded. Two mirror entries have
known missing-space defects, explicitly flagged with their original text retained.

Player-state changes are synthetic experimental conditions, not canonical game
events. Each prompt asks for changed emotional delivery while retaining the
message's information and instructions, with approximately the original length.
The song-lesson choice prompt retains its choice labels separately as fixed UI
metadata. A future editor must not modify those labels as ordinary dialogue.

The new `npc-dialogue-edit-performance-v1` contract has no expected answer or
semantic evaluator, no deadline assignment and no offered arrival rate. All cases
are development/performance inputs; there is no held-out split. Tone variants
share a source dialogue and are not independent quality examples. Any future
quality split must group related source dialogues rather than randomly split
these variants.

Tokenization uses the existing pinned Dream tokenizer revision
`05334cb9faaf763692dcf9d8737c642be2b2a6ae`, with the current system/user chat
template and generation marker. No model inference runs during preparation.

| Input | Count | Minimum | Mean | Sample SD | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original dialogue words | 25 | 3 | 13.28 | 9.83 | 47 |
| Original dialogue tokens | 25 | 6 | 18.12 | 11.91 | 62 |
| Formatted rewrite prompt tokens | 50 | 124 | 137.84 | 11.99 | 182 |

Two source dialogues exceed the active32-position canvas, affecting four tone
requests. These are original input lengths, not measured edited-output lengths.
Do not truncate them or force the old32-position baseline onto the new workload.
Select and qualify a new static editing canvas when implementing the editor;
pass count remains a scheduler input. Active model settings are unchanged here.

## Reproduction and integrity checks

Set `LEGO_STORAGE_ROOT` to the shared `local/` before dot-sourcing the maintained
`tools/Enter-LegoDllmEnvironment.ps1`. Run from the maintained checkout:

```powershell
& $env:LEGO_PYTHON dllm/prepare_saria_dialogue.py `
  --source-html PATH_TO_SAVED_HTML `
  --tokenizer-dir PATH_TO_PINNED_DREAM_TOKENIZER `
  --output-dir NEW_PRIVATE_DIRECTORY
```

Omitting `--source-html` downloads the documented mirror over HTTPS. Every run
requires a new output directory and writes failure status on exceptions. The
selection binds the normalized text hash of each selected source cell; changed
content/order or choice labels must fail and require explicit source review.
Normalization is Unicode NFKC plus whitespace collapse. Raw source text is also
retained; transcription wording is not silently corrected. The full source HTML,
all output files, selection, builder and tokenizer files have recorded hashes.

Private records:

- `local/datasets/oot-saria-20261206-01`: sandbox-network download failure, retained.
- `local/datasets/oot-saria-20261206-02/source`: successful493,013-byte HTML snapshot
  and actor reference. Retrieval via elevated network access, without game/model execution.
- `local/datasets/oot-saria-20261206-03`: first successful preparation; source token
  statistics counted both tone variants. Retained and superseded for summary purposes.
- **`local/datasets/oot-saria-20261206-04`**: final dataset, unique-dialogue token
  statistics, full script,25 dialogues,50 requests, tokenizer IDs and manifest.
- `runs/saria-dialogue-20261206/preparation-audit-01.json`: successful file-hash,
  reconstruction, cardinality, choice separation and active-tokenizer-byte checks.

Five synthetic unit tests cover article isolation, message boundaries/entities,
fixed choices, changed-source rejection, duplicate selection and corrupt pages.
No copyrighted game dialogue is embedded in the tests or public selection file.

## Next implementation milestone

The initial preparation-only status below is historical. The later
[GPU editor results](DREAM_EDITOR_RESULTS_2026-12-06.md) implement this path and
correct the sampling recipe. Follow the [editor handoff](HANDOFF_2026-12-06_EDITOR.md)
for the current state; usable deadline finalization is still future work.

Build a native editing path that accepts an existing text canvas and an explicit
editable-position mask. The current worker initializes a blank masked response;
these rewrite prompts do not establish native constrained editing. Keep fixed
text/choices intact, schedule transfers over editable positions, and qualify
output alignment and complete-canvas accounting before timing.

Then add predictive pass allocation and deadline-triggered finalization, retaining
a complete candidate or clearly identified original-text fallback. Current stop
aborts the request and may leave masks. A forced completion, normal completion
and unchanged fallback must be separate outcomes. Readability/tone are not
established by the absence of mask tokens.

For the performance phase measure event-to-available-edit latency, deadline success,
actual forwards, finalization overhead and rendering impact during editing bursts.
Keep unfinished/late/error/fallback events in the ledger. Semantic evaluation
comes later; no current dialogue accuracy, latency, scheduler or final-paper result
is claimed by this dataset preparation.
