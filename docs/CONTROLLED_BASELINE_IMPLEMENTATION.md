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
