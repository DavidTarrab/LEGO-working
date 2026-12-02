# Controlled AR/diffusion baseline implementation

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
