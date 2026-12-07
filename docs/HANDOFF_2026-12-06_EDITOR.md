# Resume checkpoint: corrected GPU Dream dialogue editor

Superseded checkpoint: actual naive game integration now works. Read
[the current game handoff](HANDOFF_2026-12-06_GAME.md) before new experiments.
The disconnected-game statements below describe the earlier state.

Latest scheduling investigation: read
[game headroom prediction review](LEGO_GAME_GPU_PREDICTION_2026-12-06.md).
Original LEGO forecasts aggregate post-frame headroom for adaptive layer skipping;
the maintained AR admission path does not consume that forecast. Its reactive
state/cost gate and the unconnected Dream editor are separate. No scheduler
implementation or experiments were added during this review.

Latest investigation: [official GPU comparison](DREAM_OFFICIAL_EDITING_2026-12-06.md)
is complete. Full original BF16 runs entirely on GPU using the streaming loader
in `dllm/investigate_dream_editing.py`; direct safetensors mmap loading crashes
on Windows. Original shards still exist and their hashes match the pinned
manifest, contrary to the earlier assumption that they had been removed.
Official BF16 also has weak edits; entropy0.2 often copies originals. Loading
our dequantized Q4 weights into the official BF16 model demonstrates additional
wording failures in some paired examples. Native is not the sole cause.
Six runs under `runs/dream-official-editing-20261206` hold72 responses and a
private full comparison. High-pass and fixed-suffix follow-ups are included;
all four fixed-suffix outputs are unchanged. All ten native origin24 canvases
reproduce the old sweep. Default profile/runtime is unchanged; no revision or
EOT constraint was added. All model processes have closed. Use focused prototype
checks, as the user now explicitly requests, rather than adding broad harnesses.

Latest follow-up: the user's requested ten-entry pass sweep is complete. Read
[sweep results](DREAM_DIALOGUE_SWEEP_2026-12-06.md):70 responses, three empty,
two unchanged, varied grammar/factual drift. More passes are not consistently
better. Raw root `runs/dream-dialogue-sweep-20261206/study-01` contains the full
80-cell comparison and two identical audits. Do not infer robustness from the
earlier favorable single-passage origin study. The same unmodified GPU editor,
seed11 and16/32/64 buckets served this subset. No quality retuning was performed.

Read [editor results and publisher review](DREAM_EDITOR_RESULTS_2026-12-06.md),
[experiment protocol](EXPERIMENT_PROTOCOL.md) and the implementation log first.
Maintained checkout is `local/github-publication/LEGO`, branch
`implementation/dllm-correctness`, remote `DavidTarrab/LEGO-working`. Preserve
the outer checkout and all raw failures. User prefers GPU-only routine model
development; avoid expensive model-confidence CPU references unless a numerical
change needs them. Small scalar correctness fixtures are still appropriate.

## Achieved and limits

- Separate native editor accepts source IDs/editable mask and16/32/64/96 buckets.
  Growth reserve is max(8,ceil(original/4)) plus one capacity position. Identity
  performs no forwards. Fixed source tokens and EOS visibility are checked.
- Corrected high-level helper uses official user-only chat template,
  origin stochastic transfers, temperature0.6, top_p0.95, seed11 and24 passes
  as a reference setting. Pass count remains a knob, not an optimization target.
  Masked tail includes the last position. Low-level helper stays greedy for old
  tests. Read recipe differences before reusing an old launcher.
- CUB GPU nucleus/entropy sampler; no full-logit D2H on stochastic rows.
  Independent scalar synthetic checks pass. Counter RNG/FP64 arithmetic is not
  Torch output-ID parity. Q4_K_M model/precision remain unchanged.
- Six predeclared origin requests on one longer passage all change the text and
  are nonempty, including exact seeded repeat. Fresh default demo11 also works.
  Tone/readability/facts still vary; no accuracy score or final-paper evaluation.
- Four GPU bucket checks and seeded pause/hold/resume, stop409/recovery pass.
  Stop still aborts; it does not finalize a readable answer. No deadline policy,
  queue/batching, forced-completion path or game-controlled admission exists.
- Active primary service is untouched:32 positions,32 scheduled/31 actual
  greedy forwards and its existing qualified pass budgets. Editor is opt-in.
  Primary manifest SHA256:
  `5a31ea0dadcc3bb5446c276298d616d928272092b0627fa987d8be6d85bc8764`.

## Shared private paths

Resolve these from workspace root; never publish their full machine paths:

- Dataset: `local/datasets/oot-saria-20261206-04` (25 entries,50 angry/sad cases).
- Models/active manifest: `local/models/primary-pair.json`.
- Current editor: `local/build/dream-editing-20261206-03/bin/lego-dream-editor.exe`,
  worker SHA256 `98badd0a783ea449ecc423188908c973b7f438cf8238b1fa684fead1be557408`.
- Build03 native source revision `4c9f051` (full SHA in public setup audit).
  Build02 `1b65e77` is the earlier sampling ablation; build01 `fbe4cce` is
  the frozen legacy greedy editor. Historical build verification needs the
  matching full source SHA, not current changed bytes.
- Primary link build: `local/build/llama-diffusion-selective-readback-20261202-01`;
  original bin: `local/build/dream-qwen-20261202-01/bin`. Keep both intact.
- Raw root: `runs/dream-editing-20261206`.
  `qualification-01` has30 legacy numerical/structural rows;
  `demo-02/04/05/06` have paired legacy examples;
  `demo-08` is excluded empty; `demo-09` is GPU-only unchanged.
  `setup-ablation-01` has11 frozen rows/five empty;
  `origin-recipe-01` has six rows including a repeat;
  `origin-controls-01` has GPU bucket/control checks;
  `demo-11` is the fresh corrected-default GPU smoke.
  Preserve failed demo03/07/10 and build launcher01. Do not reuse directories.
- Saved audits: `independent-audit-03.json` checks43 legacy rows plus excludes
  empty08; `setup-audit-01.json` checks25 setup/origin/control/default responses.
  Public metadata copies under `docs/results/dream-editor-2026-12-06` omit text.
- Private last working launcher: `local/run-dream-editor-default-smoke-20261206.ps1`.
  It targets an existing output directory: use a fresh name before rerunning.
  All owned model processes close after checks; no unattended game batch is active.

## Reproduce without model reruns

Use an execution-policy bypass for this PowerShell process if required; do not
change the global policy. Set storage root before dot-sourcing environment helpers.
From the maintained checkout, with workspace root in `$workspace`:

```powershell
$env:LEGO_STORAGE_ROOT=Join-Path $workspace 'local'
. ./tools/Enter-LegoDllmEnvironment.ps1
$env:GIT_CONFIG_COUNT='1'
$env:GIT_CONFIG_KEY_0='safe.directory'
$env:GIT_CONFIG_VALUE_0=(Get-Location).Path.Replace('\','/')
& $env:LEGO_PYTHON dllm/audit_dream_editor_setup.py `
  --source-root . --run-root (Join-Path $workspace 'runs/dream-editing-20261206') `
  --manifest (Join-Path $env:LEGO_STORAGE_ROOT 'models/primary-pair.json') `
  --build-root (Join-Path $env:LEGO_STORAGE_ROOT 'build') `
  --output (Join-Path $workspace 'runs/dream-editing-20261206/setup-audit-NEXT.json')
```

For a new GPU example, use `dllm/demo_dream_editor.py --help` with current
build03, dataset, legacy `--qualification` for historical preservation, and
`--origin-qualification` pointing to origin-controls01. Specify `--protection none`
for a whole rewrite; the old item-name default is specific to case0882. Use
`--case-id oot-saria-0876-angry --steps 24 --gpu-only` for the longer example.
Use a new `--output-dir`, commit source before launch, and preserve every output.
The embedded Python `_pth` pins this maintained checkout; new standalone scripts
must bind their own import root before importing project modules.

Native rebuilds require a fresh directory, storage environment, idle GPU/build
processes and the pinned upstream. `tools/Build-DreamEditor.ps1` copies the
unchanged original DLLs and tests generated code. Do not modify the old compact
builder/worker to make the editor primary without a separate activation gate.

## Next actions

1. Freeze the corrected editing recipe; select varied performance cases from the
   private dataset, with original spacing defects and manual attribution retained.
   Preserve source/output/seed/configuration hashes. Broader semantic evaluation
   remains deferred; do not call nonempty or changed text accurate.
2. Characterize warmed latency and actual-forward costs by bucket/pass budget.
   Origin has seeded random transfers; scheduled steps can be empty. Compare
   identical inputs/seeds/configurations and log both logical and actual work.
3. Implement and independently validate usable finalization with a measured
   budget. Existing intermediate masked canvases cannot simply be decoded as a
   fallback. Keep original fallback separate from newly edited output.
4. Design predictive pass allocation and deadline-triggered completion with the
   user, then measure game-only/unrestricted/scheduled execution. Operator
   readiness/UAC and foreground qualification remain necessary for game capture.
5. For the paper, evaluate factual retention, readability and tone on fresh held-out
   cases/seeds, then report joint deadline/frame/quality tradeoffs. No APM target
   or old fighter rubric silently transfers to this new task.

Portable checks pass:102 Python,29 JavaScript, two trace tests,25 PowerShell
parses, compileall, publication scan and diff check. Native build03 checks include
76 CUDA sampling,16 protocol,1,005 selection guard,13 budget,six work-policy,
12 actual-CUDA-row fixtures and16 invalid inputs. Selected metadata hashes must
match staged Git blobs before publication.
