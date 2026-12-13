"""Sequential SB8 Tau sampling with persistent KV for completed blocks."""

import time

import torch

from .corruption import _BRIDGE_SIGMA, bridge_transition, gamma_to_time
from .model import resolve_eos_id, resolve_mask_id
from .sampling_discrete import (_call_forward, _embedding_expectation, _make_generator,
                              _output_value, _sample_candidates, _sync)
from .sampling_block import joint_clock


MASK, EOS = 151665, 151645


def initial_block(weight, prompt, start, end, *, mask_id=MASK, eos_id=EOS,
                  block_size=32, subblock_size=8, sigma=_BRIDGE_SIGMA):
    known = max(0, prompt.shape[1] - start)
    tokens = torch.full((block_size,), mask_id, device=weight.device, dtype=torch.long)
    tokens[:known] = prompt[0, start:start + known]
    committed = torch.arange(block_size, device=weight.device) < known
    return dict(tokens=tokens, committed=committed, z=weight[tokens].float().clone(),
                progress=committed.float(), known=known, end=end, block_start=start,
                sub_start=0, node=0, eos_pos=None,
                mask_id=int(mask_id), eos_id=int(eos_id),
                block_size=int(block_size), subblock_size=int(subblock_size),
                sigma=float(sigma),
                clock=joint_clock(end - known, K=32, device=weight.device,
                                  sigma=sigma, max_slots=block_size))


def remaining_positions(s):
    left, right = max(s['known'], s['sub_start']), min(s['end'], s['sub_start'] + s['subblock_size'])
    if left >= right:
        return torch.empty(0, device=s['z'].device, dtype=torch.long)
    positions = torch.arange(left, right, device=s['z'].device)
    positions = positions[~s['committed'][positions]]
    if s['eos_pos'] is not None:
        positions = positions[positions < s['eos_pos']]
    return positions


def risk_select(q, candidates, remaining, m):
    p = q.gather(1, candidates[:, None]).squeeze(1)
    order = torch.argsort(p, descending=True, stable=True)  # remaining is in absolute order
    ranked = p[order]
    risks = (1 - ranked[:m]).cumsum(0)
    number_tensor = (risks <= .10).sum()
    packet = torch.stack([number_tensor.float(), ranked[1] if len(ranked) > 1 else ranked.new_zeros(()),
                          ranked[2] if len(ranked) > 2 else ranked.new_zeros(()),
                          risks[number_tensor.clamp(min=1) - 1]]).tolist()
    number = int(packet[0])
    selected = remaining[order[:max(number, 1)]]
    return selected, dict(candidate_count=len(remaining), rank2=packet[1] if len(ranked) > 1 else None,
                          rank3=packet[2] if len(ranked) > 2 else None,
                          risk_sum=packet[3], fallback=number == 0)


def posterior(model, s, cache, positions=None):
    output = _call_forward(model, inputs_embeds=s['z'][None], progress=s['progress'][None],
                           past_key_values=cache, update_past_key_values=False, block_size=s['block_size'])
    logits = _output_value(output, 'logits', 0)[0]
    positions = remaining_positions(s) if positions is None else positions
    q, candidates, _ = _sample_candidates(logits[positions], positions, threshold=1., mask_id=s['mask_id'])
    return q, candidates, positions


def commit_from_posterior(s, weight, q, candidates, positions, selected, generator,
                          keep_trace=True, update_bridge=True, switch_after=None):
    """Use this very same pre-commit q to advance unresolved peers by commit count."""
    mask_id = s['mask_id']
    eos_id = s['eos_id']
    block_size = s['block_size']
    sigma = s['sigma']
    selected = selected.sort().values
    chosen_rows = torch.searchsorted(positions, selected)
    chosen_tokens = candidates[chosen_rows]
    eos_positions = selected[chosen_tokens == eos_id]
    if len(eos_positions):
        proposed_eos = int(eos_positions[0])
        s['eos_pos'] = min(s['eos_pos'], proposed_eos) if s['eos_pos'] is not None else proposed_eos
    if s['eos_pos'] is not None:
        chosen_tokens = chosen_tokens[selected <= s['eos_pos']]
        selected = selected[selected <= s['eos_pos']]
    before = s['progress'][selected].tolist() if keep_trace else None
    s['tokens'][selected] = chosen_tokens
    s['committed'][selected] = True
    s['z'][selected] = weight[chosen_tokens].float()
    s['progress'][selected] = 1.
    if s['eos_pos'] is not None:
        tail = (torch.arange(block_size, device=weight.device) > s['eos_pos']) & ~s['committed']
        s['tokens'][tail] = mask_id
        s['z'][tail] = weight[mask_id].float()
        s['progress'][tail] = 0.
    unresolved = remaining_positions(s)
    old_node = s['node']
    s['node'] += len(selected)
    switched = bool(len(unresolved) and switch_after is not None and s['node'] >= switch_after
                    and not s.get('discrete_finish', False))
    if switched:
        # The fixed EarlySoft variant skips bridge/noise draws that would be discarded.
        s['tokens'][unresolved] = mask_id
        s['z'][unresolved] = weight[mask_id].float()
        s['progress'][unresolved] = 0.
        s['discrete_finish'] = True
    elif len(unresolved) and update_bridge:
        rows = torch.searchsorted(positions, unresolved)
        next_t = s['clock'][s['node'], unresolved - s['known']]
        xhat = _embedding_expectation(q[rows], weight)
        noise = torch.randn((len(unresolved), weight.shape[1]), device=weight.device,
                            dtype=torch.float32, generator=generator)
        s['z'][unresolved] = bridge_transition(s['z'][unresolved], xhat,
                                              s['progress'][unresolved], next_t, noise, sigma=sigma)
        s['progress'][unresolved] = next_t
    if not keep_trace:
        return dict(selected_count=len(selected), switched=switched)
    return dict(selected_count=len(selected), switched=switched,
                clock_before=old_node, cumulative_commit=s['node'], selected=selected.tolist(),
                selected_tokens=chosen_tokens.tolist(), progress_before=before,
                next_progress=s['progress'][unresolved].tolist(), remaining=unresolved.tolist(),
                eos_position=s['eos_pos'])


@torch.no_grad()
def finish_local_block(model, s, cache, generator, m=2,
                       keep_trace=False, release_threshold=None,
                       fast_path=False, early_finish=False, trace_predictions=False):
    """Complete the active physical block in sequential subblocks."""
    weight = model.get_input_embeddings().weight
    calls, history, order = 0, [], []
    aggregate = dict(commits=0, fallback=0, selections=0, risk_sum=0., rank2_sum=0., rank2_count=0,
                     rank3_sum=0., rank3_count=0, multi_commit_calls=0, commit_sizes=[],
                     early_switches=0, soft_calls=0, interior_calls=0, discrete_finish_calls=0)
    for sub_start in range(s['sub_start'], s['block_size'], s['subblock_size']):
        if sub_start != s['sub_start']:
            s['sub_start'], s['node'] = sub_start, 0
        s['discrete_finish'] = False
        switch_after = (len(remaining_positions(s)) + 1) // 2 if early_finish else None
        while len(remaining_positions(s)):
            is_discrete = s['discrete_finish']
            aggregate['soft_calls'] += not is_discrete
            aggregate['interior_calls'] += not is_discrete and s['node'] > 0
            aggregate['discrete_finish_calls'] += is_discrete
            q, candidates, remaining = posterior(model, s, cache)
            if trace_predictions:
                predictions = dict(positions=remaining.tolist(), token_ids=candidates.tolist(),
                                   times=s['progress'][remaining].tolist(),
                                   confidence=q.gather(1, candidates[:, None]).squeeze(1).tolist())
            if release_threshold is None:
                selected, diagnostic = risk_select(q, candidates, remaining, m)
            else:
                confidence = q.gather(1, candidates[:, None]).squeeze(1)
                eligible = (confidence > release_threshold if is_discrete
                            else confidence >= release_threshold)
                fallback = not bool(eligible.any())
                if fallback:
                    eligible[confidence.argmax()] = True
                selected = remaining[eligible]
                diagnostic = dict(candidate_count=len(remaining), rank2=None, rank3=None,
                                  risk_sum=(float((1 - confidence[eligible]).sum())
                                            if not fast_path or keep_trace else 0.),
                                  fallback=fallback, risk_budget_applied=False)
            step = commit_from_posterior(s, weight, q, candidates, remaining, selected, generator,
                         keep_trace=not fast_path or keep_trace, update_bridge=not is_discrete,
                         switch_after=switch_after)
            if not fast_path or keep_trace:
                step.update(diagnostic, subblock_start=sub_start)
            calls += 1
            if not fast_path or keep_trace:
                order.extend(step['selected'])
            aggregate['commits'] += step['selected_count']
            aggregate['commit_sizes'].append(step['selected_count'])
            aggregate['early_switches'] += step['switched']
            aggregate['fallback'] += diagnostic['fallback']
            aggregate['selections'] += 1
            aggregate['risk_sum'] += diagnostic['risk_sum']
            aggregate['multi_commit_calls'] += step['selected_count'] > 1
            for rank in ('rank2', 'rank3'):
                if diagnostic[rank] is not None:
                    aggregate[rank + '_sum'] += diagnostic[rank]
                    aggregate[rank + '_count'] += 1
            if keep_trace:
                if trace_predictions:
                    step['predictions'] = predictions
                history.append(step)
        if s['eos_pos'] is not None:
            break
    end = s['eos_pos'] + 1 if s['eos_pos'] is not None else s['end']
    visible = s['tokens'][s['known']:end].tolist()
    return dict(calls=calls, order=order, visible=visible, trace=history, diagnostics=aggregate)


@torch.no_grad()
def sample_sc_dllm_tau(model, prompt_ids, *, m=2, seed=2718, max_new_tokens=1024, trace=False,
                 max_blocks=None, release_threshold=None,
                 fast_path=False, early_finish=False, return_rng=False, trace_max_blocks=2,
                 trace_predictions=False, mask_id=None, eos_id=None,
                 block_size=None, subblock_size=None, max_context=2048, sigma=None):
    mask_id = resolve_mask_id(model=model, mask_id=mask_id)
    eos_id = resolve_eos_id(model=model, eos_id=eos_id)
    block_size = int(block_size if block_size is not None else getattr(model.config, "bd_size", 32))
    subblock_size = int(
        subblock_size if subblock_size is not None else getattr(model.config, "subblock_size", 8)
    )
    sigma = float(sigma if sigma is not None else getattr(model.config, "sigma", _BRIDGE_SIGMA))
    model.eval()
    weight = model.get_input_embeddings().weight
    prompt = prompt_ids.to(weight.device)
    P = prompt.shape[1]
    budget = min(max_new_tokens, max_context - P)
    target_end = P + budget
    start = P // block_size * block_size
    counts = dict(prefill=0, denoise=0, flush_boundary=0, total=0)
    generator = _make_generator(weight.device, seed)
    generated, blocks, cache = [], [], None
    stop_reason = 'budget'
    _sync(weight.device)
    begin = time.perf_counter()
    if budget and start:
        output = _call_forward(model, input_ids=prompt[:, :start], update_past_key_values=True,
                               block_size=block_size)
        cache = _output_value(output, 'past_key_values', 1)
        counts['prefill'] += 1
    while start < target_end and budget:
        s = initial_block(weight, prompt, start, min(block_size, target_end - start),
                          mask_id=mask_id, eos_id=eos_id,
                          block_size=block_size, subblock_size=subblock_size, sigma=sigma)
        keep_trace = trace and (trace_max_blocks is None or len(blocks) < trace_max_blocks)
        result = finish_local_block(model, s, cache, generator, m=m,
                                    keep_trace=keep_trace,
                                    release_threshold=release_threshold, fast_path=fast_path,
                                    early_finish=early_finish,
                                    trace_predictions=keep_trace and trace_predictions)
        counts['denoise'] += result['calls']
        generated.extend(result['visible'])
        blocks.append(dict(block_start=start, denoise=result['calls'], generated_tokens=len(result['visible']),
                           steps=result['trace'], diagnostics=result['diagnostics']))
        if keep_trace and trace_predictions:
            blocks[-1]['block_end'] = start + s['end']
        if s['eos_pos'] is not None:
            stop_reason = 'eos'
            break
        if start + block_size >= target_end or (max_blocks is not None and len(blocks) >= max_blocks):
            break
        output = _call_forward(model, input_ids=s['tokens'][None], past_key_values=cache,
                               update_past_key_values=True, block_size=block_size)
        cache = _output_value(output, 'past_key_values', 1)
        counts['flush_boundary'] += 1
        start += block_size
    _sync(weight.device)
    elapsed = time.perf_counter() - begin
    counts['total'] = sum(v for k, v in counts.items() if k != 'total')
    sampler = (f'SC-dLLM-RB{m}' if release_threshold is None
               else f'SC-dLLM-Tau{float(release_threshold)}')
    result = dict(sampler=sampler, generated_ids=generated, stop_reason=stop_reason, blocks=blocks,
                  counts=counts, elapsed_seconds=elapsed,
                  tokens_per_second=len(generated) / elapsed if elapsed else 0.0)
    if return_rng:
        result['final_rng'] = generator.get_state().cpu()
    return result
