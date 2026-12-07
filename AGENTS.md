# Working on LEGO experiments

This checkout is the maintained `DavidTarrab/LEGO-working` project. In the original
workspace it lives at `local/github-publication/LEGO`; the outer checkout has a
different Git history and pre-existing work. Do not reset or overwrite that work.

Read `docs/DLLM_PROJECT_STATUS_2026-11-23.md` and `docs/IMPLEMENTATION_LOG.md`
before continuing diffusion work. Keep the end goal a reproducible paper comparing
game rendering and timely useful inference. The current workload is deadline-based
NPC dialogue editing; AR is secondary and semantic evaluation is deferred during
the initial performance work, as directed by the user.
The latest session checkpoint and exact resume order are in
`docs/HANDOFF_2026-12-06_SCHEDULER.md`; read it before scheduler implementation
or launching new experiments. It distinguishes earlier inner-forward diagnostic
pauses from the current editor's whole-forward game admission.
Routine editor development should use the GPU-only publisher-style dialogue
helper. The user explicitly prefers avoiding expensive CPU model-confidence
references; use those only when a numerical change requires them. Small independent
scalar correctness fixtures remain useful. Empty or unchanged edits do not
establish tone/readability, and stop is not implemented deadline finalization.
The user's latest prototype instruction favors focused implementation and
relevant runtime checks. Avoid adding broad test harnesses or unrelated checks
to each experiment. The official GPU reference and current findings are in
`docs/DREAM_OFFICIAL_EDITING_2026-12-06.md`.

Correctness precedes timing. Never call a stub, synthetic model, MPS measurement,
or historical capture a new CUDA/game result. Separate unrestricted co-location,
manual cooperative pausing, and admission controlled by the game scheduler.
Preserve failed and excluded runs with reasons; do not select only favorable runs.

Keep weights, dependencies, raw captures, and machine paths in ignored `local/`
and `runs/`. Publish only selected portable evidence with revision/configuration
provenance. Do not overwrite experiment directories. Do not change global Python
or Git configuration to make a local experiment work.

Checks: `node --test tools/*.test.mjs`,
`python -m unittest discover -s dllm -p "test_*.py"`,
`python -m unittest discover -s tools -p test_gpu_trace.py`,
`node tools/Check-Publish.mjs`, and `git diff --check`.
GPU tests must record actual model revision, placement, precision, driver, and
output IDs; portable checks cannot establish GPU equivalence or memory fit.

For long batches write durable progress/status files and logs, wait for completion
at useful boundaries, and avoid rapid polling. Keep the user informed when a
material result or blocker changes the next action.
