# Controlled AR/diffusion baseline implementation

The completed outcomes are in the
[2 December results report](CONTROLLED_BASELINE_RESULTS_2026-12-02.md).
Thirty standalone trials finished with 4,489 complete replies; both systems
failed the frozen 95% held-out target. Read the current handoff before using
historical commands below. Game-controlled diffusion admission remains pending.

The user authorized finding the diffusion canvas sweet spot first, then completing
the seven baseline areas discussed in the fairness audit. This document tracks
the work without conflating engineering execution, quality qualification and game
admission. Preserve all original runs and artifacts.

## Ordered work and gates

1. Screen unchanged v2 calibration prompts with canvases 35, 40, 48 and 64, first
   full position-count steps, plus declared reduced-step controls. Two shuffled
   rounds, one retained warmup per configuration per round. Retain every response,
   natural EOS, policy correctness and requested style; manually review explanation
   truth/grammar. A parser pass is insufficient. No candidate is automatically
   promoted. Freeze the final selection policy before held-out access.
2. Freeze a common service definition, quality rubric and disjoint held-out cases.
   Every offered request remains in the denominator; no test-set retuning.
3. Match verified high-precision weight provenance and quantization procedures.
   No imatrix for either primary Q4_K_M artifact unless both calibration paths are
   verified. Never requantize the existing AR Q4 as a substitute for originals.
4. Diagnose native numerical differences using same-device high-precision HF and
   native one-pass/layer references, retaining failures and predeclared criteria.
5. Pin symmetric runtime capacity, thread counts, effective attention/cache flags,
   DLL/environment provenance and placement. Retain AR within-request KV caching;
   cross-request prompt reuse is disabled for the cold-request primary baseline.
6. Optimize diffusion only with numerical/control/output validation against the
   preserved stock reference. Investigate unnecessary full-position logit work and
   CPU confidence cost; do not claim an unmeasured improvement.
7. Implement a paired offered-load sweep with a fixed deadline independent of APM,
   identical arrival/case traces, balanced orders, raw output IDs and complete drain
   accounting. Expected overload is an outcome, not an invalid measurement.
8. Complete game visibility/scene/load qualification and then aligned game-only,
   model-only and unrestricted contention controls. Scheduler instrumentation and
   renderer admission need additional within-system controls and validation.

The native v2 gate currently verifies actual-CUDA-logit sampling and controls, not
CPU/CUDA probability equivalence. The original six cases are calibration, not
held-out evaluation. Raw directories remain local and selected portable results
must state these limits. All changes and actual outcomes will be linked here and
in the implementation log/handoff.

## Initial canvas result and frozen quality track

`controlled-canvas-screen-01` completed at clean `0548fc3`, unchanged v2 prompts,
eight configurations and two shuffled repetitions. All replies terminated and
parsed. The 40/40 setting is the fastest with five of six correct actions
(about 1.20 s); 48/48 has the same five correct actions with more complete factual
explanations (about 1.46 s). All configurations fail the health-26 boundary state.
35/35 and 35/24 reach four correct actions; 64/64 also reaches four. This is a
calibration frontier, not a quality-qualified deployment selection.

To make response acceptance objectively checkable, an **additional**, separately
labeled controlled-language v3 track freezes three complete factual rationale
sentences. Both models receive the same policy, all three allowed sentences and
one input state; neither uses constrained decoding or receives the correct branch
as input. Scoring requires the chosen action and sentence to match the true branch,
plus EOS and exact two-line format. It measures structured decision/explanation
service, not unrestricted prose quality. The original v2 benchmark/results remain.

`create_controlled_workloads.py` freezes 18 calibration and 96 held-out states
(32 per action). The splits share no health/distance pair, even when enemy health
differs. State generation seed is 91399. Selection uses calibration responses only;
held-out responses cannot be inspected until a configuration is frozen. The
predeclared quality target is >=95% accepted replies on held-out evaluation; if
unmet, report failure and the actual quality/APM rather than relabeling a parser
pass or silently changing the target. No further tuning on those held-out outputs.

The measurement client now supports an explicit fixed application deadline;
omitting it preserves the historical arrival-period behavior. The controlled
comparison will use 5,000 ms for both systems, independently of offered APM.
AR requests explicitly disable inert filters/penalties and request raw token IDs.
AR retains its causal within-request cache and disables cross-request reuse.

## 2 December progress

The controlled v3 calibration completed two rounds at `97d3e24`: 35/35, 48/48
and 64/64 each accepted 17/18 replies per round; 35/35 is fastest at about 1.046 s.
The 35/24 candidate accepted 15/18 and failed natural termination for one case.
The provisional budget is 35/35, with the final engine configuration still to be
validated before any held-out responses are accessed. The remaining 35/35 error
is health 26/distance 3.01 (attack instead of dodge). Calibration timings are
engineering observations, not the final sustained paired baseline.

Publisher CPU float32 layer streaming completed, and its manual sequence was
checked against a tiny full publisher forward. Native F32 CPU reference then
matched all 24 choices, maximum winning-probability discrepancy 2.57e-6 and
maximum logit difference 2.48e-5. This supports the model equations/conversion on
those probes. Native BF16 and publisher BF16 arithmetic still need their scoped
comparison; exact cross-precision equality is not asserted. Full-residency HF
CUDA BF16 exited during shard loading without a Python exception; its failed
directory remains. The layer-streamed CUDA BF16 diagnostic succeeded with peak
allocated CUDA memory about 850 MB and is not a throughput benchmark. The
reproducible temporary F32 GGUF was released after its successful gate, with hash
and disposition recorded; originals, raw logits and failures remain intact.

All four downloaded AR weight shards and the original config/vocabulary/index
match official Meta hashes. A pinned public mirror tokenizer configuration is an
explicit variant because the official tokenizer configuration requires access.
The new BF16 AR GGUF passed exact checks for all 291 source tensors after the
declared Q/K layout permutation, plus an independent HF check of 64 derived RoPE
factors. The learned parameter count is 8,030,261,248; earlier GGUF-element totals
also counted those 64 constants. Uncalibrated stock Q4_K_M SHA-256:
`5d6d45573a5605c13a7dfdf5b60eb08ae738546aac2af26d5c98cdb4a6bcb656`.
The initial converter failure (missing SentencePiece) remains preserved; version
0.2.1 was installed in the portable environment and pinned before the successful retry.

An **experimental opt-in** encoder adaptation now generates source copies for
final-output row selection. It retains full noncausal transformer states and uses
stock GGML row selection/projection; no custom CUDA kernels. Default/full mode
preserves normal encoder semantics. The pristine upstream checkout is untouched.
Build output is isolated from stock executable/DLL files, and verified stock source
inputs were archived alongside that original build. This adaptation is not yet
compiled, validated, selected or credited with any performance improvement.

## Selected common-prompt configuration and executable baseline

The additional three-example track uses the same calibration demonstrations for
both systems, with no constrained decoding. `controlled-three-shot-canvas-01`
repeats six candidates: 35/35 and64/64 accept16/18 per round, all complete,
about1.111s and2.197s. 32/32 and40/40 accept14,48/48 and35/24 accept15;40/48
also each have one termination failure. Select35/35. Alternative boundary/mixed
example sets did not improve the lesser of the two systems' accepted counts and
remain excluded. The held-out target stays>=95%; no held-out responses were used
in these decisions.

`controlled-ar-qualification-02` selects Flash Attention on,18/18, with exact
HF/native template/BOS IDs, deterministic output IDs and cold cache confirmed.
`native-attention-calibration-02` selects off:16/18 versus15/18 on. The isolated
build's selected-copy optimization is now validated against every stock canvas ID
on the common prompt in `encoder-output-validation-04`, including sampler,
rendered/raw and controls. Masked readback diagnostics average1.102s versus1.264s
full readback; preserve these as diagnostic timings. Fresh35/35 native v2 gate
`controlled-native-qualification-02` passes. Rejected projection/row-selection
variants and stock DLL restoration evidence remain retained.

The F32 probe result supports conversion/model equations. Same-weight BF16 CUDA
publisher/native predictions agree21/24, maximum winning-probability difference
.12766, so reduced-precision backend parity is still unproved. Publisher F32 CPU
versus its own BF16 CUDA also differs (22/24,.17116); this observation does not
establish a root cause or waive the discrepancy. Do not call v2 publisher parity.

The maintained freeze/quality/matrix/report and game qualification/capture tools
are described in `CONTROLLED_BASELINE_RUNBOOK.md`. They are implemented; actual
held-out, sustained matrix, positive game/scene and ETW results must be recorded
separately as they complete. The user is available to help later with foreground;
request fresh readiness immediately before launching games. Renderer admission
remains unimplemented.
