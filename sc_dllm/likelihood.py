"""Same-position likelihood for the first masked continuation token."""

from collections import defaultdict

import torch
from torch.nn import functional as F


from .model import resolve_eos_id, resolve_mask_id


@torch.no_grad()
def score_sc_dllm_first_token(model, requests, *, mask_id=None, eos_id=None, block_size=None, max_context=4096):
    """Score pairs of token-ID lists using native block padding and visible tails."""
    tokenizer_mask = resolve_mask_id(model=model, mask_id=mask_id)
    eos = resolve_eos_id(model=model, eos_id=eos_id)
    bd_size = int(block_size if block_size is not None else getattr(model.config, "bd_size", 32))
    device = model.device
    groups = defaultdict(list)
    for index, (prefix, target) in enumerate(requests):
        size = len(prefix) + len(target)
        if not prefix or not target or size > max_context:
            raise ValueError(f"Likelihood requires a prefix and target within {max_context} tokens")
        padded = size + bd_size - size % bd_size
        ids = list(prefix) + list(target) + [eos] + [tokenizer_mask] * (padded - size - 1)
        ids[len(prefix)] = tokenizer_mask
        groups[padded].append((index, len(prefix), target[0], ids))
    scores = [None] * len(requests)
    for group in groups.values():
        ids = torch.tensor([item[3] for item in group], device=device)
        positions = torch.tensor([item[1] for item in group], device=device)
        labels = torch.tensor([item[2] for item in group], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids, block_size=bd_size).logits[torch.arange(len(group), device=device), positions]
            losses = F.cross_entropy(logits.float(), labels, reduction="none")
        for item, loss in zip(group, losses.tolist()):
            scores[item[0]] = -loss
    return scores
