# Dream editing setup review and GPU implementation, 6 December

The first editor was structurally correct but poorly configured for longer
rewrites. It could return an empty answer or copy the original. Reviewing Dream's
publisher sources identified three practical differences: an imposed final EOS,
greedy decoding, and a confidence-ranked transfer policy. The publisher's
infilling example instead leaves unfilled positions masked and uses stochastic
`origin` transfers, temperature0.6 and top_p0.95. A clearer instruction and the
official instruction chat template also helped in our development examples.

The corrected opt-in GPU editor produces changed, nonempty text in all six
predeclared origin requests on one longer passage, including one exact repeat.
This is a successful setup diagnostic, not a general editing accuracy result.
Grammar and factual preservation still vary. Native editing, standalone model
execution and manual pausing now work; deadline finalization and game-controlled
admission remain future work.

## Publisher evidence and scope

Reviewed publisher repository revision
`31f94a60d187e3fd481fee3bbc2c732eb94a879c`:

- [Official infilling/token-control example](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/demo_token_control.py)
  uses origin, temperature0.6 and top_p0.95, with256 positions and256 steps.
  Its hook installs fixed ending text before inference and after each update.
  File blob SHA: `8fe279e126ff8ceeb01c54ec4ca12ccdaf66daea`.
- [Official README](https://github.com/DreamLM/Dream/blob/31f94a60d187e3fd481fee3bbc2c732eb94a879c/README.md)
  demonstrates entropy, temperature0.2 and top_p0.95 for ordinary generation,
  recommends more randomness for diversity, and documents token/logit hooks.
  This is a different recipe from its infilling example; there is no universal
  single temperature established by those examples. README blob SHA:
  `79e73abc246d5f167e2334fb971d0e09cfb3749a`.
- [Author explanation of empty responses](https://github.com/DreamLM/Dream/issues/5#issuecomment-2782998812)
  identifies all-EOS predictions at low randomness and suggests increasing
  temperature. Our ablation shows that doing this alone is insufficient here.
- The pinned model's `generation_utils.py` initially pads with mask IDs, without
  imposing a last EOS. Its origin rule independently transfers masked positions
  with probability1-s/t, with every remaining position transferred on the last
  step. Source SHA256:
  `7f8ad01484898946b3c9c9d5ebc85e5ac726061d0fa7b4a522c4b8110c13a921`.

Our native GPU implementation follows these padding/transfer/sampling semantics,
using the existing quantized model. It uses a counter RNG rather than Torch's
generator and FP64 probability arithmetic rather than the publisher's float32
path. It does **not** establish publisher output-ID or unquantized model parity.
Neither a forced final EOS nor greedy decoding was a model requirement. Fixed
source tokens initialized once remain fixed in this monotone masked-only sampler;
the absence of repeated clamping was not an identified bug. Existing token IDs,
logit shift and bidirectional encoder attention were checked before changing them.

## Implemented request and GPU path

`dllm/dream_editor_backend.py` exposes `make_dialogue_edit_request`: a user-only
message rendered through the pinned tokenizer's official chat template, origin,
temperature0.6, top_p0.95, seed11. The24-pass default is a development reference,
not an optimized pass count. Callers can choose supported pass budgets independently
of positions. The lower-level `make_edit_request` deliberately retains greedy
defaults for archived numerical tests; use the dialogue helper for new examples.
The instruction prompt must include the original passage, because an entirely
editable response canvas initially contains no visible source tokens.

The native opt-in edit object supplies ordinary original token IDs and a boolean
editable mask. Fixed positions are installed from the source; editable positions
and unused growth positions start masked. All-editable requests are whole-line
rewrites conditioned on the source in the prompt. They do not establish an
advantage from sparse infilling. Fixed token ranges can preserve exact text but
also restrict insertions and rephrasing at those absolute positions.

The smallest16/32/64/96 bucket accommodates original length plus
max(8,ceil(length/4)) growth and one additional position. The corrected profile
masks the entire unused tail, including the last position; that extra position
is capacity, not a forced EOS. Positions stay fixed within the request. These
are execution shapes, not implemented batching or request queues. The same
persistent model serves all buckets. The62-token complex source uses96 positions.
An identity mask returns the source with zero model calls and EOS-padded tail.

`tools/native-dream-editing` builds an isolated `lego-dream-editor` via
`tools/Build-DreamEditor.ps1`. Existing compact/original native code, primary
DLLs, weights and the active primary manifest remain unchanged. GPU sampling
uses NVIDIA CUB segmented radix sort and FP64 nucleus probabilities, with optional
entropy confidence. Only selected IDs and compact scores return to the host;
saved stochastic rows report zero full-logit D2H bytes. This avoids the old
model-confidence CPU reference during routine development. Independent small
scalar synthetic tests still check the CUDA probability/CDF computation.

Origin transfer decisions use a seeded counter stream separate from token sampling.
The publisher float32 timestep ratios are prepared before serving. A logical step
with no transfers executes no model call, while retaining cooperative checkpoints.
Record both scheduled passes and actual forwards. Pause/resume cannot consume
extra random numbers and is checked for exact seeded output equivalence.

## All development outcomes retained

Private raw root: `runs/dream-editing-20261206` in the shared workspace.
Full game script, prompts, canvases and longer generated passages remain private.
Public [evidence](results/dream-editor-2026-12-06/setup-audit.json) includes hashes,
configuration metadata, structural classifications and diagnostic generation times.

| Attempt | Outcome |
|---|---|
| qualification-01 | Four buckets at16/24, identity and preselected short line; all three confidence modes match. Short line unchanged. |
| demo-02 | Fixing only the item-name tokens still copies the short source. |
| demo-04 | Full rewrite changes text but drops the item reference. |
| demo-05 | Changed greeting is neutral. |
| demo-06 | Short greeting becomes “You're late, Link!”; user accepted it. |
| demo-08 | Longer full rewrite returns empty visible text despite zero masks; excluded as usable. |
| demo-09 | Protected longer source returns unchanged. |
| setup-ablation-01 | Eleven planned rows; five empty. Others include source copying, repetition, gibberish and more plausible changes. |
| origin-recipe-01 | Six planned requests all changed and nonempty; same-seed repeat exact. Grammar/facts still vary. |
| origin-controls-01 | Four buckets, pause/hold/resume, stop409 and recovery pass on GPU. |
| demo-11 | Fresh high-level default returns a longer angry passage; GPU only. |

Setup ablation preserved the old greedy empty result exactly on the new worker.
Removing forced EOS with greedy decoding produced a copy rather than an angry
rewrite. Raising temperature alone still yielded empty text in some conditions.
The clearer official-template prompt produced nonempty entropy outputs for all
three tried seeds at24 passes, but96 entropy passes produced an empty answer.
Thus more passes and higher temperature are not independent guarantees of quality.
These were sequential development experiments, not a factorial causal study.

Launcher/build attempt01 used an unsupported PowerShell5 `-Environment` option;
demo03 had a Python syntax error; demo07 hit the clean-source guard; demo10
correctly rejected the new worker against an old qualification. None produced
model evidence. Their directories/logs are retained. An audit-development attempt
initially expected a manifest field in server metadata that exists only in study
configs; corrected before the successful saved audit, with no model rerun.

## Longer example and diagnostic timings

The complex source concerns Link arriving at a private forest meeting place,
its future significance to both characters, and playing an instrument to speak
to forest spirits. The corrected default example opens:

> Ugh, finally here you are, Link! You're late!

It retains the named location and instrument/spirit instruction, but its wording
still needs editing in places. This observation is not a scored tone/fact check.
One higher-pass origin example is more coherent on inspection; it is not a chosen
quality setting. All candidates, including unfavorable ones, remain in the ledger.

| Origin request | Scheduled / actual forwards | Generation wall time, ms |
|---|---:|---:|
| Legacy prompt, seed11 | 24 /22 | 1289.589 |
| Clear official-template prompt, seed11 | 24 /22 | 930.553 |
| Same prompt, seed22 | 24 /22 | 914.568 |
| Same prompt, seed33 | 24 /24 | 999.817 |
| Same prompt, seed11,96 passes | 96 /61 | 2548.836 |
| Repeat seed11,24 passes | 24 /22 | 917.861 |
| Fresh default demo11, different instruction | 24 /22 | 1301.987 |

These are individual development measurements, including first requests and
different prompt lengths. They are not warmed, balanced speedup measurements,
pure GPU time, event-to-response latency, request percentiles, or game results.
The fresh default's actual count is independently replayed in the saved audit.
Bucket shapes and input lengths must be frozen for a later timing study.

## Validation and reproducibility

Dream v0 Instruct7B revision
`05334cb9faaf763692dcf9d8737c642be2b2a6ae`, Q4_K_M without imatrix,
weight SHA256 `d11c987286501fe8eb302440d532aa97ecb14f9c6dee2727f480127c78e70871`,
7,615,616,512 parameters,29/29 CUDA layers, FA enabled, graphs enabled,
context/batch512 and8 threads. Device RTX5070Ti, driver610.88. Pinned upstream
headers `0a1ef309cdbb9f2024f58a38fb4c42352c5db569`.

Current editor build03 worker SHA256
`98badd0a783ea449ecc423188908c973b7f438cf8238b1fa684fead1be557408`.
The metadata-only build evidence records all source/executable/DLL/unit hashes.
Build02/source1b65e77 is the initial entropy ablation, while build03/source4c9f051
adds origin and the corrected nucleus threshold-equality behavior. Do not merge
those numerical results under an unspecified worker version.

Native checks pass:16 editing protocol fixtures;1,005 selection-guard fixtures;
13 independent-budget fixtures; six work-policy fixtures;12 actual CUDA rows,
16 invalid-input checks;76 CUDA sampling fixtures with independent scalar
CDF/entropy reference (maximum reported error1.11022e-16). This validates the
tested sampler arithmetic, not full stochastic model equivalence to Torch.

The saved v1 audit checks43 structural response rows, including42 paired
CPU-confidence/CUDA rows, and excludes the empty long example. The new saved
setup audit checks25 responses:11 ablation, six origin, seven bucket/control
responses and one fresh default. Five empty ablation outputs remain explicitly
excluded as usable. Both audits rehash runtime/model bytes, frozen clean source,
build provenance and saved response ledgers. New stochastic development ran no
CPU model-confidence reference. Portable checks:102 Python,29 JavaScript, two
trace tests,25 PowerShell parses, byte compilation and publication/diff checks.

`dllm/audit_dream_editor_setup.py` rechecks the saved setup/origin/control data
without launching a model. Historical source is recovered by measured Git SHA,
so future source changes do not require falsifying archived manifests.
See [handoff](HANDOFF_2026-12-06_EDITOR.md) for exact private paths and commands.

## Next work for scheduling

1. Freeze this editing recipe and a small varied performance workload, including
   different lengths and both tones. Preserve all outputs for later semantic
   evaluation; use a distinct evaluation split before paper quality claims.
2. Characterize warmed request/forward/sampling times by bucket and pass budget,
   and verify whether origin's predictable seeded transfer ledger improves cost
   estimation. RNG decisions alone do not predict data-dependent execution time.
3. Implement a usable finalization response. Current stop aborts with409; an
   intermediate canvas may contain masks and is not a readable fallback.
   Distinguish normal edit, forced completion, original-text fallback and failure.
4. Add predictive budget selection and measured finalization margins. Preserve
   fixed text, cancellation safety, seeded controls and explicit actual-call counts.
5. Measure unrestricted editor/game contention, then actual renderer admission
   with common frame/response windows. Only then compare scheduling policies.

The original active32-position fighter service is still a historical regression
baseline. Its APM/quality results do not validate this dialogue recipe or a new
game scheduler. No new frame, deadline-success or scheduling improvement is claimed.
