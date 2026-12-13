"""SC-dLLM whole-block sampling and the joint bridge clock."""

import time

import torch

from .corruption import _BRIDGE_SIGMA, bridge_transition, gamma_to_time
from .model import resolve_eos_id, resolve_mask_id
from .sampling_discrete import (_call_forward, _embedding_expectation, _make_generator,
                              _output_value, _sync, sample_sc_dllm_discrete)


def joint_clock(U, K=32, device='cpu', *, sigma=_BRIDGE_SIGMA, max_slots=32):
    """Return [K,U] fixed monotone clocks, including the exact mask source node."""
    if not 1 <= U <= max_slots or K != 32:
        raise ValueError(f'Expected 1 <= U <= {max_slots} and K=32, got U={U}, K={K}')
    rho = torch.ones(1, device=device) if U == 1 else torch.linspace(.8, 1.2, U, device=device)
    u = torch.arange(K, device=device, dtype=torch.float32)[:, None] / (K - 1)
    times = gamma_to_time(6.0 - 16.0 * u.pow(rho[None]), sigma=sigma).float()
    times[0] = 0.0
    return times


@torch.no_grad()
def sample_sc_dllm_block(model, prompt_ids, *, sampler="SC-dLLM-D", threshold=1.0,
           max_new_tokens=1024, seed=2718, mask_id=None, eos_id=None,
           block_size=None, max_context=2048, sigma=None, trace=False):
    """Prompt-only inference; discrete readout happens once per block on both new paths."""
    mask_id = resolve_mask_id(model=model, mask_id=mask_id)
    eos_id = resolve_eos_id(model=model, eos_id=eos_id)
    block_size = int(block_size if block_size is not None else getattr(model.config, "bd_size", 32))
    sigma = float(sigma if sigma is not None else getattr(model.config, "sigma", _BRIDGE_SIGMA))
    sampler = {"D0_policy_noshift": "SC-dLLM-D", "oneshot_b32": "SC-dLLM-BlockOneShot",
               "fullbb_joint_sde": "SC-dLLM-BlockSDE"}.get(sampler, sampler)
    if sampler == "SC-dLLM-D":
        return sample_sc_dllm_discrete(model, prompt_ids, threshold=threshold,
                                      max_new_tokens=max_new_tokens, seed=seed,
                                      mask_id=mask_id, eos_id=eos_id,
                                      block_size=block_size, max_context=max_context, sigma=sigma)
    if sampler not in ("SC-dLLM-BlockOneShot", "SC-dLLM-BlockSDE"):
        raise ValueError(f"Unknown SC-dLLM block sampler: {sampler}")
    if model.config.prediction_alignment != 'same_position':
        raise ValueError('SC-dLLM block sampling requires own-position predictions')
    weight = model.get_input_embeddings().weight
    device = weight.device
    prompt = prompt_ids.to(device)
    assert prompt.ndim == 2 and prompt.shape[0] == 1 and prompt.dtype == torch.long
    P = prompt.shape[1]
    assert 1 <= P <= max_context and max_new_tokens >= 0
    budget = min(max_new_tokens, max_context - P)
    target_end = P + budget
    K = 1 if sampler == "SC-dLLM-BlockOneShot" else 32
    generator = _make_generator(device, seed)
    model.eval()
    counts = dict(prefill=0, denoise=0, flush_boundary=0, total=0)
    generated, blocks, observations = [], [], []
    cache = None
    stop_reason = 'budget'
    _sync(device)
    started = time.perf_counter()
    block_start = P // block_size * block_size
    if budget and block_start:
        output = _call_forward(model, input_ids=prompt[:, :block_start],
                               update_past_key_values=True, block_size=block_size)
        cache = _output_value(output, 'past_key_values', 1)
        counts['prefill'] += 1
    while block_start < target_end and budget:
        tokens = torch.full((block_size,), mask_id, device=device, dtype=torch.long)
        known = max(0, P - block_start)
        if known:
            tokens[:known] = prompt[0, block_start:P]
        slots = torch.arange(known, min(block_size, target_end - block_start), device=device)
        U = len(slots)
        z = weight[tokens].float().clone()
        progress = torch.zeros(block_size, device=device, dtype=torch.float32)
        progress[:known] = 1.0
        clock = (joint_clock(U, device=device, sigma=sigma, max_slots=block_size)
                 if K == 32 else torch.zeros(1, U, device=device))
        report = dict(block_start=block_start, U=U, K=K, denoise=0, transitions=0,
                      updated_slots_per_transition=[], intermediate_commits=0,
                      final_discretizations=1, flush=0, commitment='final_only')
        for k in range(K):
            progress[slots] = clock[k]
            output = _call_forward(model, inputs_embeds=z[None], progress=progress[None],
                                   past_key_values=cache, update_past_key_values=False, block_size=block_size)
            logits = _output_value(output, 'logits', 0)[0, slots].float()
            with torch.autocast(device_type=device.type, enabled=False):
                q = logits.softmax(-1)
            if not bool(torch.isfinite(q).all()):
                raise FloatingPointError('Nonfinite SC-dLLM block posterior')
            counts['denoise'] += 1
            report['denoise'] += 1
            if trace and len(blocks) < 2:
                observed = logits.clone()
                observed[:, mask_id] = -torch.inf
                observations.append(dict(block_start=block_start, U=U, node=k,
                    t_min=float(clock[k].min()), t_max=float(clock[k].max()),
                    entropy=float(-(q * q.clamp_min(1e-30).log()).sum(-1).mean()),
                    state_rms=float(z[slots].square().mean().sqrt()),
                    argmax=observed.argmax(-1).tolist()))
            if k + 1 < K:
                xhat = _embedding_expectation(q, weight)
                noise = torch.randn((U, weight.shape[1]), device=device,
                                    dtype=torch.float32, generator=generator)
                z[slots] = bridge_transition(z[slots], xhat, clock[k], clock[k + 1], noise, sigma=sigma)
                report['transitions'] += 1
                report['updated_slots_per_transition'].append(U)
            else:
                # The only prediction-dependent write to token IDs or clean embeddings.
                logits[:, mask_id] = -torch.inf
                tokens[slots] = logits.argmax(-1)
        final_tokens = tokens[slots].tolist()
        terminal = final_tokens.index(eos_id) if eos_id in final_tokens else None
        emitted = final_tokens if terminal is None else final_tokens[:terminal + 1]
        generated.extend(emitted)
        report['generated_tokens'] = len(emitted)
        blocks.append(report)
        if terminal is not None:
            stop_reason = 'eos'
            break
        if block_start + block_size >= target_end:
            break
        output = _call_forward(model, input_ids=tokens[None], past_key_values=cache,
                               update_past_key_values=True, block_size=block_size)
        cache = _output_value(output, 'past_key_values', 1)
        counts['flush_boundary'] += 1
        report['flush'] = 1
        block_start += block_size
    _sync(device)
    elapsed = time.perf_counter() - started
    counts['total'] = counts['prefill'] + counts['denoise'] + counts['flush_boundary']
    return dict(sampler=sampler, generated_ids=generated, stop_reason=stop_reason,
                counts=counts, blocks=blocks, trace=observations,
                elapsed_seconds=elapsed, tokens_per_second=len(generated) / elapsed if elapsed else 0.0)
