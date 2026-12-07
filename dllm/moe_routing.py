"""Optional inference routing plan for the pinned LLaDA-MoE implementation.

Arithmetic and ascending expert accumulation follow InclusionAI's Apache-2.0
modeling_lladamoe.py at 783d3467f108d28ac0a78d3e41af16ab05cabd8d.
Only index discovery changes: one CPU transfer per block replaces one dynamic
GPU nonzero per expert. This is not expert pruning or a fused MoE kernel.
"""
import contextlib
import types

BACKENDS = ("publisher-eager", "cpu-route-plan-v1")


def build_route_plan(selection, num_experts):
    if not selection or type(num_experts) is not int or num_experts < 1:
        raise ValueError("Require a nonempty routing matrix and positive expert count")
    top_k = len(selection[0])
    if top_k < 1 or any(len(row) != top_k for row in selection):
        raise ValueError("Routing matrix must be rectangular")
    groups = [[] for _ in range(num_experts)]
    # Match torch.where(one_hot(selection).permute(2,1,0)[expert]):
    # row-major slot order first, token order second. Accumulation order matters.
    for slot in range(top_k):
        for token, row in enumerate(selection):
            expert = row[slot]
            if type(expert) is not int or not 0 <= expert < num_experts:
                raise ValueError("Expert index outside model range")
            groups[expert].append((token, slot))
    tokens, slots, offsets = [], [], [0]
    for group in groups:
        tokens.extend(token for token, _ in group)
        slots.extend(slot for _, slot in group)
        offsets.append(len(tokens))
    return tokens, slots, offsets


def planned_moe_forward(self, hidden_states):
    import torch
    import torch.nn.functional as F
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    router_logits = self.gate(hidden_states)
    weights = F.softmax(router_logits, dim=1, dtype=torch.float)
    if self.expert_bias is not None:
        weights += self.expert_bias
    weights, selected = torch.topk(weights, self.top_k, dim=-1)
    if self.norm_topk_prob:
        weights /= weights.sum(dim=-1, keepdim=True)
    weights = weights.to(hidden_states.dtype)
    token_ids, slot_ids, offsets = build_route_plan(selected.detach().cpu().tolist(), self.num_experts)
    packed = torch.tensor([token_ids, slot_ids], dtype=torch.long, device=hidden_states.device)
    output = torch.zeros((batch_size * sequence_length, hidden_dim),
                         dtype=hidden_states.dtype, device=hidden_states.device)
    for expert in range(self.num_experts):
        first, last = offsets[expert:expert+2]
        if first == last:
            continue
        top_x, idx = packed[0, first:last], packed[1, first:last]
        current = hidden_states[None, top_x].reshape(-1, hidden_dim)
        expert_output = self.experts[expert](current) * weights[top_x, idx, None]
        output.index_add_(0, top_x, expert_output.to(hidden_states.dtype))
    return output.reshape(batch_size, sequence_length, hidden_dim)


@contextlib.contextmanager
def moe_backend(model, variant):
    if variant not in BACKENDS:
        raise ValueError("Unsupported MoE backend variant")
    if variant == "publisher-eager":
        yield
        return
    originals = []
    try:
        for module in model.modules():
            if type(module).__name__ != "LLaDAMoESparseMoeBlock":
                continue
            if getattr(module, "_hf_hook", None) is not None:
                raise ValueError("Do not bypass an Accelerate hook on the MoE block")
            originals.append((module, "forward" in module.__dict__, module.forward))
            module.forward = types.MethodType(planned_moe_forward, module)
        if len(originals) != model.config.num_hidden_layers:
            raise ValueError("Pinned model must have one MoE block per active layer")
        yield
    finally:
        for module, had_override, forward in reversed(originals):
            if had_override:
                module.forward = forward
            else:
                del module.forward
