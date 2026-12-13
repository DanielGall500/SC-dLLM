"""SC-dLLM discrete sampling with same-position predictions and prefix KV cache."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import torch

from . import corruption
from .model import resolve_eos_id, resolve_mask_id


_SIGMA = 0.2
_MAX_CONTEXT = 2048


def _sync(device: torch.device) -> None:
    """Synchronize CUDA before/after the measured part of sampling."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _output_value(output: Any, name: str, index: int) -> Any:
    """Read a field from ModelOutput-like objects and tuple-like outputs."""

    value = getattr(output, name, None)
    if value is not None:
        return value
    if isinstance(output, (tuple, list)):
        return output[index]
    raise AttributeError(f"model output has no {name!r} field")


def _call_forward(
    model: Any,
    *,
    input_ids: Optional[torch.LongTensor] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    progress: Optional[torch.Tensor] = None,
    past_key_values: Any = None,
    update_past_key_values: bool,
    block_size: int,
) -> Any:
    """Call the eval model with exactly one of ids and embeddings."""

    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("sampling forward requires exactly one of input_ids or inputs_embeds")

    kwargs: Dict[str, Any] = {
        "use_cache": True,
        "past_key_values": past_key_values,
        "update_past_key_values": update_past_key_values,
        "block_size": block_size,
    }
    if inputs_embeds is not None:
        kwargs["inputs_embeds"] = inputs_embeds
        # The bridge model consumes this on both D0 (endpoint values) and S1.
        kwargs["progress"] = progress
    else:
        kwargs["input_ids"] = input_ids
    return model(**kwargs)


def _argmax_without_mask(logits: torch.Tensor, mask_id: int) -> int:
    """Greedy-select a token while reserving the mask token for corruption."""

    scores = logits.float().clone()
    scores[..., mask_id] = -torch.inf
    return int(scores.argmax(dim=-1).item())


def _time_clock(k: int, U: int, *, device: torch.device) -> torch.Tensor:
    """Get the fixed per-position clock from the canonical corruption helper."""

    return corruption.time_clock(k, U, device=device).to(
        device=device, dtype=torch.float32
    )


def _bridge_transition(
    z: torch.Tensor,
    xhat: torch.Tensor,
    t: torch.Tensor,
    t_next: torch.Tensor,
    noise: torch.Tensor,
    sigma: float = _SIGMA,
) -> torch.Tensor:
    """Apply one independent Brownian-bridge transition through corruption."""

    return corruption.bridge_transition(
        z, xhat, t, t_next, noise, sigma=sigma
    )


def _sample_candidates(
    logits: torch.Tensor,
    positions: torch.Tensor,
    *,
    threshold: float,
    mask_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return q, selected token ids and the positions selected this round."""

    # q's denominator contains the full vocabulary, including MASK.  MASK is
    # suppressed only for argmax/commit eligibility, as required by D0/S1.
    with torch.autocast(device_type=logits.device.type, enabled=False):
        q = torch.softmax(logits.float(), dim=-1)
    if not bool(torch.isfinite(q).all()):
        raise FloatingPointError("non-finite sampling probabilities")
    selectable = q.clone()
    selectable[..., mask_id] = -torch.inf
    token_ids = selectable.argmax(dim=-1)
    chosen_p = q.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)

    commit = chosen_p > threshold
    fallback = int(chosen_p.argmax().item())
    commit[fallback] = True
    return q, token_ids, positions[commit]


def _embedding_expectation(q: torch.Tensor, embedding_weight: torch.Tensor) -> torch.Tensor:
    """Compute q @ E in fp32 with autocast disabled."""

    with torch.autocast(device_type=q.device.type, enabled=False):
        return q.float() @ embedding_weight.float()


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a private generator so bridge noise does not alter global RNG."""

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


@torch.no_grad()
def sample_sc_dllm_discrete(
    model: Any,
    prompt_ids: torch.LongTensor,
    *,
    sampler: str = "SC-dLLM-D",
    threshold: float = 0.9,
    max_new_tokens: int = 1024,
    seed: int = 2718,
    mask_id: Optional[int] = None,
    eos_id: Optional[int] = None,
    block_size: Optional[int] = None,
    subblock_size: Optional[int] = None,
    max_context: int = _MAX_CONTEXT,
    sigma: Optional[float] = None,
    continuous: bool = True,
    fast_path: bool = False,
    record_commit_stats: bool = False,
) -> Dict[str, Any]:
    """Generate with SC-dLLM discrete confidence promotion and clean prefix KV.

    Every unknown slot starts as MASK, including block slot zero. The output
    includes generated EOS.
    """

    mask_id = resolve_mask_id(model=model, mask_id=mask_id)
    eos_id = resolve_eos_id(model=model, eos_id=eos_id)
    block_size = int(block_size if block_size is not None else getattr(model.config, "bd_size", 32))
    subblock_size = int(
        subblock_size if subblock_size is not None else getattr(model.config, "subblock_size", 8)
    )
    sigma = float(sigma if sigma is not None else getattr(model.config, "sigma", _SIGMA))

    if sampler not in {"SC-dLLM-D", "D0", "D0_policy_noshift"}:
        raise ValueError(f"Unknown SC-dLLM discrete sampler: {sampler}")
    if getattr(model.config, "prediction_alignment", None) != "same_position":
        raise ValueError("SC-dLLM discrete sampling requires a same-position checkpoint")
    if not isinstance(prompt_ids, torch.Tensor) or prompt_ids.ndim != 2:
        raise ValueError("prompt_ids must have shape [1, P]")
    if prompt_ids.shape[0] != 1:
        raise ValueError("sample only supports a batch of one prompt")
    if prompt_ids.dtype != torch.long:
        raise TypeError("prompt_ids must be a torch.long tensor")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if subblock_size <= 0 or block_size % subblock_size != 0:
        raise ValueError("subblock_size must divide block_size")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")

    embedding = model.get_input_embeddings()
    embedding_weight = embedding.weight
    device = embedding_weight.device
    prompt_ids = prompt_ids.to(device=device, dtype=torch.long)
    prompt_len = int(prompt_ids.shape[1])
    if prompt_len < 1:
        raise ValueError("prompt_ids must contain at least one token")
    if prompt_len > max_context:
        raise ValueError(f"prompt length exceeds the {max_context}-token context budget")

    generation_budget = min(int(max_new_tokens), max_context - prompt_len)
    model.eval()
    generator = _make_generator(device, seed)
    use_continuous = sampler == "S1" and continuous

    counts = {"prefill": 0, "denoise": 0, "flush_boundary": 0, "total": 0}
    blocks = []
    token_by_position: Dict[int, int] = {}
    past_key_values: Any = None

    _sync(device)
    start_time = time.perf_counter()

    # Nothing can be generated, so avoid a needless model call while keeping
    # the exact P+min(max_new_tokens, 2048-P) budget contract.
    if generation_budget == 0:
        _sync(device)
        elapsed = time.perf_counter() - start_time
        return {
            "sampler": f"SC-dLLM-D{float(threshold)}",
            "generated_ids": [],
            "stop_reason": "budget",
            "counts": counts,
            "elapsed_seconds": elapsed,
            "tokens_per_second": 0.0,
        }

    complete_prefix_len = (prompt_len // block_size) * block_size
    if complete_prefix_len > 0:
        output = _call_forward(
            model,
            input_ids=prompt_ids[:, :complete_prefix_len],
            past_key_values=None,
            update_past_key_values=True,
            block_size=block_size,
        )
        past_key_values = _output_value(output, "past_key_values", 1)
        counts["prefill"] += 1

    # Prefill only builds clean K/V; its last logit predicts its own slot.
    block_start = (prompt_len // block_size) * block_size

    target_end = prompt_len + generation_budget
    stop_reason = "budget"
    terminal_position: Optional[int] = None
    embedding_fp32: Optional[torch.Tensor] = None

    while block_start < target_end and terminal_position is None:
        # Active state always has exactly 32 slots.  Prefix tokens before the
        # active block are represented by persistent past_key_values.
        block_tokens = torch.full(
            (block_size,), mask_id, device=device, dtype=torch.long
        )
        block_prompt_start = max(block_start, 0)
        block_prompt_end = min(prompt_len, block_start + block_size)
        if block_prompt_end > block_prompt_start:
            block_tokens[: block_prompt_end - block_start] = prompt_ids[
                0, block_prompt_start:block_prompt_end
            ]

        committed_local = torch.zeros((block_size,), device=device, dtype=torch.bool)
        if block_start < prompt_len:
            prompt_slots = block_prompt_end - block_start
            if prompt_slots:
                committed_local[:prompt_slots] = True

        block_eligible_start = max(prompt_len, block_start)
        block_eligible_end = min(target_end, block_start + block_size)
        if block_eligible_end <= block_eligible_start:
            break
        block_report = dict(block_start=block_start, U=block_eligible_end - block_eligible_start,
                            K=0, denoise=0, flush=0, transitions=0, commitment="during_denoising")
        blocks.append(block_report)

        if use_continuous:
            state_z = embedding_weight[block_tokens].float().clone()
            if embedding_fp32 is None:
                # Keep one current-E snapshot for all q@E reductions in this
                # no-grad call; model weights do not change during sampling.
                embedding_fp32 = embedding_weight.detach().float()
            state_t = torch.zeros((block_size,), device=device, dtype=torch.float32)
            state_t[committed_local] = 1.0
        else:
            state_z = None
            state_t = None

        terminal_local: Optional[int] = None

        # Denoise in the fixed physical subblock order.  The position order
        # for each subblock is captured once and never compacted/re-numbered.
        for sub_start in range(0, block_size, subblock_size):
            sub_end = sub_start + subblock_size
            sub_positions = [
                pos
                for pos in range(max(sub_start, block_eligible_start - block_start),
                                 min(sub_end, block_eligible_end - block_start))
                if not bool(committed_local[pos])
            ]
            if terminal_local is not None:
                sub_positions = [p for p in sub_positions if p < terminal_local]
            if not sub_positions:
                continue

            U = len(sub_positions)
            remaining = set(sub_positions)
            k = 0

            # At least one candidate is committed per call, so this loop is at
            # most U forward calls, exactly as required by the clock contract.
            while remaining:
                if terminal_local is not None:
                    remaining = {p for p in remaining if p < terminal_local}
                    if not remaining:
                        break

                if use_continuous:
                    planned_t = _time_clock(k, U, device=device)
                    progress = torch.zeros(
                        (1, block_size), device=device, dtype=torch.float32
                    )
                    progress[0, committed_local] = 1.0
                    for offset, pos in enumerate(sub_positions):
                        if pos in remaining:
                            progress[0, pos] = planned_t[offset]
                    active_embeds = state_z.to(dtype=embedding_weight.dtype).unsqueeze(0)
                    output = _call_forward(
                        model,
                        inputs_embeds=active_embeds,
                        progress=progress,
                        past_key_values=past_key_values,
                        update_past_key_values=False,
                        block_size=block_size,
                    )
                else:
                    output = _call_forward(
                        model,
                        input_ids=block_tokens.unsqueeze(0),
                        past_key_values=past_key_values,
                        update_past_key_values=False,
                        block_size=block_size,
                    )

                counts["denoise"] += 1
                block_report["denoise"] += 1
                block_report["K"] += 1
                logits = _output_value(output, "logits", 0)
                if logits.shape[1] != block_size:
                    raise ValueError(
                        f"active block forward returned {logits.shape[1]} positions; "
                        f"expected {block_size}"
                    )

                # Same-position prediction, with unchanged physical positions.
                target_logits = logits[0]
                candidate_positions = torch.tensor(
                    sorted(remaining), device=device, dtype=torch.long
                )
                q, token_ids, selected_positions = _sample_candidates(
                    target_logits.index_select(0, candidate_positions),
                    candidate_positions,
                    threshold=threshold,
                    mask_id=mask_id,
                )

                if record_commit_stats:
                    confidence = q.gather(-1, token_ids[:, None]).squeeze(-1)
                    diagnostic = block_report.setdefault('diagnostics', dict(
                        fallback=0, selections=0, commits=0, multi_commit_calls=0, interior_calls=0))
                    diagnostic['fallback'] += int(not bool((confidence > threshold).any()))
                    diagnostic['selections'] += 1

                selected_set = set(int(v) for v in selected_positions.tolist())
                # Apply the same q to commits and, for S1, to every position
                # that remains soft after this call.
                candidate_tokens = token_ids
                candidate_position_list = candidate_positions.tolist()
                candidate_token_list = candidate_tokens.tolist()
                eos_candidates = [
                    int(pos)
                    for pos, token in zip(candidate_position_list, candidate_token_list)
                    if int(token) == eos_id and int(pos) in selected_set
                ]
                if eos_candidates:
                    candidate_terminal = min(eos_candidates)
                    terminal_local = (
                        candidate_terminal
                        if terminal_local is None
                        else min(terminal_local, candidate_terminal)
                    )

                accepted_positions = [
                    int(pos)
                    for pos in selected_set
                    if terminal_local is None or int(pos) <= terminal_local
                ]
                accepted_set = set(accepted_positions)
                block_report.setdefault('commit_sizes', []).append(len(accepted_positions))
                if record_commit_stats:
                    diagnostic['commits'] += len(accepted_positions)
                    diagnostic['multi_commit_calls'] += int(len(accepted_positions) > 1)
                for pos, token in zip(candidate_position_list if fast_path else candidate_positions.tolist(),
                                      candidate_token_list if fast_path else candidate_tokens.tolist()):
                    pos = int(pos)
                    if pos not in accepted_set:
                        continue
                    token = int(token)
                    block_tokens[pos] = token
                    committed_local[pos] = True
                    if use_continuous:
                        # Promotion replaces the bridge state by the exact
                        # current embedding and moves the slot to endpoint 1.
                        state_z[pos] = embedding_weight[token].float()
                        state_t[pos] = 1.0
                    token_by_position[block_start + pos] = token
                    remaining.discard(pos)

                if terminal_local is not None:
                    # Positions after the first EOS are not part of the
                    # returned answer.  Their state is intentionally left
                    # unused, while every earlier slot remains mandatory.
                    remaining = {p for p in remaining if p < terminal_local}

                if terminal_local is not None and not remaining:
                    terminal_position = block_start + terminal_local
                    stop_reason = "eos"
                    break

                if use_continuous and remaining:
                    # q rows correspond to candidate_positions.  Update only
                    # positions still soft; each row gets a fresh independent
                    # random increment and its fixed subblock clock index.
                    if embedding_fp32 is None:  # defensive; initialized above
                        embedding_fp32 = embedding_weight.detach().float()
                    xhat = _embedding_expectation(q, embedding_fp32)
                    next_k = min(k + 1, U - 1)
                    next_planned_t = _time_clock(next_k, U, device=device)
                    position_to_offset = {pos: offset for offset, pos in enumerate(sub_positions)}
                    for row, pos_value in enumerate(candidate_positions.tolist()):
                        pos = int(pos_value)
                        if pos not in remaining:
                            continue
                        offset = position_to_offset[pos]
                        old_t = planned_t[offset]
                        new_t = next_planned_t[offset]
                        if float(new_t) <= float(old_t):
                            continue
                        noise = torch.randn(
                            (1, state_z.shape[-1]),
                            device=device,
                            dtype=torch.float32,
                            generator=generator,
                        )[0]
                        state_z[pos] = _bridge_transition(
                            state_z[pos],
                            xhat[row],
                            old_t,
                            new_t,
                            noise,
                            sigma=sigma,
                        )
                        state_t[pos] = new_t
                k += 1

                if k >= U and remaining:
                    raise RuntimeError(
                        "promotion fallback failed to complete the active subblock"
                    )

            if terminal_position is not None:
                break

        if terminal_position is not None:
            break

        # Every eligible slot in a partial final block is now committed.  A
        # completed physical block is flushed only when a following block is
        # actually needed; the flush call itself owns the boundary count.
        if block_eligible_end < block_start + block_size:
            break
        if block_start + block_size >= target_end:
            break

        flush_tokens = block_tokens.unsqueeze(0)
        output = _call_forward(
            model,
            input_ids=flush_tokens,
            past_key_values=past_key_values,
            update_past_key_values=True,
            block_size=block_size,
        )
        counts["flush_boundary"] += 1
        block_report["flush"] += 1
        past_key_values = _output_value(output, "past_key_values", 1)
        block_start += block_size

    _sync(device)
    elapsed = time.perf_counter() - start_time

    if terminal_position is not None:
        final_end = terminal_position + 1
        stop_reason = "eos"
    else:
        final_end = target_end
        stop_reason = "budget"
    generated = [
        token_by_position[pos]
        for pos in range(prompt_len, final_end)
    ]
    counts["total"] = counts["prefill"] + counts["denoise"] + counts["flush_boundary"]
    for block in blocks:
        block['generated_tokens'] = max(0, min(final_end, block['block_start'] + block_size)
                                       - max(prompt_len, block['block_start']))
    return {
        "sampler": f"SC-dLLM-D{float(threshold)}",
        "generated_ids": generated,
        "stop_reason": stop_reason,
        "counts": counts,
        "blocks": blocks,
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(generated) / elapsed if elapsed > 0 else 0.0,
    }
