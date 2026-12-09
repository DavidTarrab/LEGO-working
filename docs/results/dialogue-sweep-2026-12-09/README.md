# Single-GPU dialogue scheduling sweep

**December 8–9, 2026.** Dream and LLaDA-MoE edited prepared NPC dialogue while the
Unreal Engine Survival scene rendered on the same RTX 5070 Ti.

[Download the 11-figure PDF](dialogue-sweep-figures.pdf) · [Per-capture game results](game-summary.json)

## Results

At 100% render scale, adaptive scheduling reduced completed forwards by **44%**
at the same count of normal edits staged by the two-second target. Frame-time
p99 stayed close to the checkpointed unrestricted control. The median staging
latency of on-time normal edits fell from 668 to 401 ms for Dream and from
660 to 402 ms for LLaDA-MoE. Dream latency and frame p99 summarize the three
trial-level medians and p99s, respectively. LLaDA-MoE has one trial per condition.

| Model | Render scale | Policy | Burst frame p99 (ms) | Normal edits staged before 2 s |
| --- | ---: | --- | ---: | ---: |
| Dream | 100% | Checkpointed unrestricted | 17.52 | 51 / 54 |
| Dream | 100% | Adaptive admission | 17.45 | 51 / 54 |
| Dream | 200% | Unrestricted | 18.25 | 51 / 54 |
| Dream | 200% | Checkpointed unrestricted | 17.46 | 45 / 54 |
| Dream | 200% | Adaptive admission | 17.40 | 28 / 54 |
| LLaDA-MoE | 100% | Checkpointed unrestricted | 17.39 | 18 / 18 |
| LLaDA-MoE | 100% | Adaptive admission | 17.41 | 18 / 18 |
| LLaDA-MoE | 200% | Checkpointed unrestricted | 17.44 | 18 / 18 |
| LLaDA-MoE | 200% | Adaptive admission | 17.38 | 10 / 18 |

At 200% scale, adaptive admission had roughly 0.06 ms lower burst frame p99
than the checkpointed unrestricted control for either model, with fewer normal
edits staged by the target. Much of the heavier-scene frame-tail improvement
over unrestricted Dream execution also appeared in the checkpointed control.
These results support lower model work and faster staging at light load and
show a frame-time versus edit-delivery tradeoff at heavy load.

## Figures

- [Standalone latency and forwards](standalone-latency-and-forwards.svg) and
  [seeded output agreement and structural outcomes](standalone-output-parity-and-structure.svg).
- [Game frame tails](game-frame-p99.svg) and
  [deadline outcomes per trial](game-dialogue-deadline-outcomes.svg).
- [Tracked headroom forecasts](dream-headroom-forecast.svg),
  [Dream scheduler diagnostics](dream-scheduler-diagnostics.svg), and
  [adaptive pass allocation](adaptive-pass-allocation.svg).
- [Middle-block omission](layer-middle-block-timing.svg),
  [LLaDA-MoE mask search](llada-layer-mask-search.svg),
  [Dream early finalization](dream-early-finalize-depth.svg), and
  [LLaDA-MoE prompt-length diagnostic](llada-prompt-depth-diagnostic.svg).

## Methods and scope

- The game matrix contains 46 foreground-qualified captures. It includes 30
  primary Dream cells (five conditions × two render scales × three repetitions),
  eight Dream diagnostics, and eight exploratory LLaDA-MoE cells (four
  conditions × two scales × one repetition). A focus-loss result and a startup
  focus timeout were excluded and rerun. An earlier capture-tool argument error
  prevented a separate batch from starting the game.
- Each primary run used a 120-second window, a 60 FPS cap, a 1920 × 1080 viewport,
  20 seconds of scene warmup, and 100% or 200% render scale. Model cells offered
  18 events at matched offsets and used a fixed budget or adaptive cap of 24
  passes. Only adaptive admission enforced the two-second target during
  execution. Other policies were evaluated against the same target afterward.
  The frame graphs use actual game presentation intervals in predeclared
  two-second windows after offered events.
- Timing ends when the game thread stages dialogue for its UI. Dialogue quality
  was unscored. Completed forwards count model work.
- The standalone sweep comprises 2,000 replies across five pass budgets and
  50 tone requests. Ordinary and checkpointed execution matched in 250 of 250
  seed-matched Dream cases and 3 of 250 LLaDA-MoE cases. The checkpointed
  unrestricted condition is the same-backend control for scheduled LLaDA-MoE.
  The layer-skipping and prompt figures are single-dialogue diagnostics.
- The native editor used each model’s tokenizer and logit alignment with an
  origin transfer schedule and CUDA nucleus sampling. Both Q4_K_M models ran
  fully offloaded with Flash Attention. The measurements ran on Windows with
  NVIDIA driver 610.88. PresentMon 2.6.0 collected the qualified frame runs.
  Model identities and fingerprints follow.

| Artifact | Revision or SHA-256 |
| --- | --- |
| Experiment Git base | `40ddc89930bd6339b5ad39272e9bcbb07086dffa` with local scheduler changes at capture time |
| Dream-v0-Instruct-7B | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` |
| Dream Q4_K_M weights | `d11c987286501fe8eb302440d532aa97ecb14f9c6dee2727f480127c78e70871` |
| LLaDA-MoE-7B-A1B-Instruct | `783d3467f108d28ac0a78d3e41af16ab05cabd8d` |
| LLaDA-MoE Q4_K_M weights | `ddf819707d1554b115a45007df677428517fbf4ff9086e0739d2971f0273d026` |
| Main matrix editor worker | `55da18a88b97fcb27f53ef54784a0ef78ee4b82589955cb3a762339f63ba1d23` |
| Main matrix Survival executable | `134dbf08b3761be4db14f1cc8c3fe43c6d621acbba4e21cc6935ece032d28214` |
| PresentMon 2.6.0 executable | `b2a706bc6ad475749e3b7e3409263aa1e6906d45bdcf993f6dbc0f660188f1af` |
