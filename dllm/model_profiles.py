"""Immutable primary dense pair; historical MoE remains an explicit profile."""
PROFILES = {
    'dream': {'model_id': 'Dream-org/Dream-v0-Instruct-7B',
              'revision': '05334cb9faaf763692dcf9d8737c642be2b2a6ae',
              'architecture': 'dream', 'mask_id': 151666, 'eos_ids': [151643],
              'logit_shift': 1, 'sampler': 'dream-maskgit-plus-greedy-f32-schedule-f64-confidence-v1'},
    'llada-moe': {'model_id': 'inclusionAI/LLaDA-MoE-7B-A1B-Instruct',
                  'revision': '783d3467f108d28ac0a78d3e41af16ab05cabd8d',
                  'architecture': 'llada-moe', 'mask_id': 156895, 'eos_ids': [156892,156900],
                  'logit_shift': 0, 'sampler': 'llada-reference-low-confidence-single-block-greedy-native-v1'},
}
QWEN_ID = 'Qwen/Qwen2.5-7B-Instruct'
QWEN_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
PRIMARY_DIFFUSION_PROFILE = 'dream'
MAX_DREAM_POSITIONS=2048
MAX_DREAM_STEPS=2048


def validate_dream_budget(tokens,steps):
    if type(tokens) is not int or type(steps) is not int or not 1<=tokens<=MAX_DREAM_POSITIONS or not 1<=steps<=MAX_DREAM_STEPS:
        raise ValueError('Dream requires independent integer positions/passes in 1..2048')


def dream_transfer_schedule(tokens, steps):
    """Publisher maskgit_plus rule, eps=.001, explicit CPU float32 timesteps.

    Unlike the LLaDA quotient/remainder rule this may have zero-transfer steps.
    Preserve those forwards. Confidence ties use ascending position in native.
    """
    validate_dream_budget(tokens,steps)
    import torch
    time = torch.linspace(1, .001, steps + 1, dtype=torch.float32)
    remaining = tokens
    counts = []
    for i in range(steps):
        count = int(remaining * (1-time[i+1]/time[i])) if i < steps-1 else remaining
        counts.append(count)
        remaining -= count
    assert sum(counts) == tokens
    return counts
