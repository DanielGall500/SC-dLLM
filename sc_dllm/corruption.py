"""Corruption plans and raw-embedding bridges for the D/C training branches.

The public entry points are :func:`prepare_plan`, :func:`corrupt_embeddings`,
and the small bridge/time helpers below.  A plan keeps the Fast-dLLM two-stream
layout: ``input_ids`` has shape ``[B_exp, 2 * L]`` while ``segment_ids`` and
the loss-side tensors have shape ``[B_exp, L]`` and describe the original row
(the model applies the same segments to both streams).
For example::

    base = torch.Generator(device="cpu").manual_seed(0)
    hybrid = torch.Generator(device="cpu").manual_seed(1)
    plan = prepare_plan(ids, labels, segments, "C", base, hybrid)
    noisy, clean, t = corrupt_embeddings(model.get_input_embeddings(), plan, "cuda")

Only PyTorch is required.  Randomness used to choose physical-block masks is
owned by ``base_generator``; continuous-state noise is regenerated later from
the one ``noise_seed`` stored in a C plan.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch


_DEFAULT_MASK_ID = 151665
_BRIDGE_SIGMA = 0.2
_MIN_BLOCK_MASK_PROB = 0.001


def _generator_device(generator: torch.Generator) -> torch.device:
    """Return a generator's device without assuming it is a CPU generator."""

    return torch.device(getattr(generator, "device", "cpu"))


def _rand(
    shape: Tuple[int, ...],
    generator: torch.Generator,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw on the generator's device and return the sample on CPU."""

    device = _generator_device(generator)
    return torch.rand(shape, generator=generator, device=device, dtype=dtype).cpu()


def _randint_seed(generator: torch.Generator) -> int:
    """Consume one independent 64-bit seed from ``generator``."""

    device = _generator_device(generator)
    # Keep the high endpoint strictly within signed int64 so that the scalar
    # can be moved between CPU/CUDA and passed to manual_seed on every build.
    value = torch.randint(
        0,
        2**63 - 1,
        (1,),
        generator=generator,
        device=device,
        dtype=torch.int64,
    )
    return int(value.item())


def _copy_plan_inputs(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    segment_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Move plan inputs to CPU without mutating caller tensors."""

    batch, length = input_ids.shape
    return (
        input_ids.detach().to(device="cpu").clone(),
        labels.detach().to(device="cpu").clone(),
        segment_ids.detach().to(device="cpu").clone(),
        batch,
        length,
    )


def _physical_block_mask(
    batch: int,
    length: int,
    block_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw the shared A mask in the official flattened block order."""

    if length % block_size != 0:
        raise ValueError(f"Sequence length {length} must be divisible by block_size {block_size}")
    blocks = batch * length // block_size
    p = _MIN_BLOCK_MASK_PROB + (1.0 - _MIN_BLOCK_MASK_PROB) * _rand((blocks,), generator)
    slots = _rand((blocks, block_size), generator)
    return (slots < p[:, None]).reshape(batch, length)


def _eligible_response(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    segment_ids: torch.Tensor,
    mask_id: int,
) -> torch.Tensor:
    """Return valid response slots, including labelled row/segment starts."""

    return (labels != -100) & (input_ids != mask_id) & (segment_ids >= 0)


def _expand_plan_views(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    segment_ids: torch.Tensor,
    prediction_views: torch.Tensor,
    soft_views: torch.Tensor,
    progress_views: torch.Tensor,
    mask_id: int,
    branch: str,
) -> Dict[str, Any]:
    """Build the official ``[noisy, clean]`` sequence for one or more views."""

    # ``input_ids``/``segment_ids`` are the original [b, L] row tensors;
    # prediction/soft/progress carry the leading [views, b, L] dimension.
    views, batch, length = prediction_views.shape
    if input_ids.shape != (batch, length) or segment_ids.shape != (batch, length):
        raise ValueError("view tensors and original inputs have incompatible shapes")
    clean = input_ids.unsqueeze(0).expand(views, -1, -1).clone()
    noisy = clean.clone()
    noisy = noisy.reshape(views * batch, length)
    clean = clean.reshape(views * batch, length)
    noisy = torch.where(
        prediction_views.reshape(views * batch, length),
        torch.full_like(noisy, mask_id),
        noisy,
    )
    full_input_ids = torch.cat([noisy, clean], dim=1)

    seg = segment_ids.unsqueeze(0).expand(views, -1, -1).reshape(views * batch, length)
    # The lower model's block-mask helper maps both streams through this
    # original-length segment row, so segment_ids stay [B_exp, L].
    full_segment_ids = seg

    full_labels = labels.unsqueeze(0).expand(views, -1, -1).clone()
    full_labels = full_labels.masked_fill(~prediction_views, -100)
    full_labels = full_labels.reshape(views * batch, length)

    prediction_mask = prediction_views.reshape(views * batch, length).to(torch.bool)
    soft_mask = soft_views.reshape(views * batch, length).to(torch.bool)
    progress = progress_views.reshape(views * batch, length).to(torch.float32)

    return {
        "branch": branch,
        "mask_id": int(mask_id),
        "input_ids": full_input_ids.to(device="cpu"),
        "labels": full_labels.to(device="cpu"),
        "segment_ids": full_segment_ids.to(device="cpu"),
        "prediction_mask": prediction_mask.to(device="cpu"),
        "soft_mask": soft_mask.to(device="cpu"),
        "progress": progress.to(device="cpu"),
        # Stable identities let a full update and any microbatch slice use
        # the same per-row bridge noise.
        "row_ids": torch.arange(views * batch, dtype=torch.int64),
    }


def prepare_plan(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    segment_ids: torch.Tensor,
    branch: str,
    base_generator: torch.Generator,
    hybrid_generator: torch.Generator,
    mask_id: int = _DEFAULT_MASK_ID,
    block_size: int = 32,
    sigma: float = _BRIDGE_SIGMA,
) -> Dict[str, Any]:
    """Prepare a CPU corruption plan for the discrete (D) or hybrid (C) arm.

    ``base_generator`` is consumed identically for D and C: for every physical
    block a per-row ``p=.001+.999*u`` is drawn followed by one uniform draw per
    slot.  D expands to two complementary views and C keeps one view.  D never
    touches ``hybrid_generator``.  C draws independent hard/soft choices and
    gamma values only for selected eligible slots, then consumes one seed for
    embedding noise.

    Returned ``input_ids`` has shape ``[B_exp, 2*L]``; ``segment_ids``,
    ``labels``, ``prediction_mask``, ``soft_mask``, and ``progress`` have shape
    ``[B_exp, L]`` and refer to the original/noisy stream.  The clean half is
    unlabelled and reuses the same segment ids in the attention mask.
    All tensor values are CPU resident so plans can be built before a forward.
    """

    input_ids, labels, segment_ids, batch, length = _copy_plan_inputs(
        input_ids, labels, segment_ids
    )
    branch = str(branch).upper()
    if branch not in {"D", "C"}:
        raise ValueError("branch must be 'D' or 'C'")
    if not isinstance(mask_id, int):
        raise TypeError("mask_id must be an integer")

    # This is deliberately the one shared base-mask path for both branches.
    base_mask = _physical_block_mask(batch, length, block_size, base_generator)
    eligible = _eligible_response(input_ids, labels, segment_ids, mask_id)
    selected = base_mask & eligible

    if branch == "D":
        # The complement is taken from the same A draw.  There is no hybrid
        # RNG use and no continuous state in this branch.
        prediction_views = torch.stack([selected, (~base_mask) & eligible], dim=0)
        soft_views = torch.zeros_like(prediction_views)
        progress_base = torch.where(
            input_ids == mask_id,
            torch.zeros_like(input_ids, dtype=torch.float32),
            torch.ones_like(input_ids, dtype=torch.float32),
        )
        progress_views = torch.stack(
            [progress_base.masked_fill(prediction_views[i], 0.0) for i in range(2)],
            dim=0,
        )
        plan = _expand_plan_views(
            input_ids,
            labels,
            segment_ids,
            prediction_views,
            soft_views,
            progress_views,
            mask_id,
            branch,
        )
        plan["noise_seed"] = torch.tensor(0, dtype=torch.int64)
    else:
        # Draw state choices only where A selected an eligible response slot.
        # This keeps every selected slot independent while avoiding hidden
        # branch-dependent draws for prompt/padding positions.
        noise_seed = _randint_seed(hybrid_generator)
        soft = torch.zeros_like(selected)
        selected_positions = selected.nonzero(as_tuple=False)
        if selected_positions.numel() > 0:
            state_draws = _rand((selected_positions.shape[0],), hybrid_generator)
            soft[selected_positions[:, 0], selected_positions[:, 1]] = state_draws < 0.5

        progress = torch.where(
            input_ids == mask_id,
            torch.zeros_like(input_ids, dtype=torch.float32),
            torch.ones_like(input_ids, dtype=torch.float32),
        )
        soft_positions = soft.nonzero(as_tuple=False)
        if soft_positions.numel() > 0:
            gamma_u = _rand((soft_positions.shape[0],), hybrid_generator)
            gamma = -10.0 + 16.0 * gamma_u
            t = gamma_to_time(gamma, sigma=sigma).to(torch.float32)
            progress[soft_positions[:, 0], soft_positions[:, 1]] = t
        progress[selected & ~soft] = 0.0

        plan = _expand_plan_views(
            input_ids,
            labels,
            segment_ids,
            selected.unsqueeze(0),
            soft.unsqueeze(0),
            progress.unsqueeze(0),
            mask_id,
            branch,
        )
        plan["noise_seed"] = torch.tensor(noise_seed, dtype=torch.int64)

    prediction_mask = plan["prediction_mask"]
    soft_mask = plan["soft_mask"]
    plan["sigma"] = float(sigma)
    plan["count"] = int(prediction_mask.sum().item())
    plan["hard_count"] = int((prediction_mask & ~soft_mask).sum().item())
    plan["soft_count"] = int((prediction_mask & soft_mask).sum().item())
    return plan


def prepare_full_bb_plan(
    input_ids,
    labels,
    segment_ids,
    generator,
    mask_id=_DEFAULT_MASK_ID,
    sigma=_BRIDGE_SIGMA,
):
    """One iid interior-time view over every eligible response; no base mask draw."""
    input_ids, labels, segment_ids, _, _ = _copy_plan_inputs(input_ids, labels, segment_ids)
    eligible = _eligible_response(input_ids, labels, segment_ids, mask_id)
    count = int(eligible.sum())
    progress = (input_ids != mask_id).float()
    noise_seed = _randint_seed(generator)
    progress[eligible] = gamma_to_time(-10.0 + 16.0 * _rand((count,), generator), sigma=sigma).float()
    plan = _expand_plan_views(input_ids, labels, segment_ids, eligible[None], eligible[None],
                              progress[None], mask_id, "BB")
    plan.update(noise_seed=torch.tensor(noise_seed, dtype=torch.int64),
                sigma=float(sigma),
                count=count, hard_count=0, soft_count=count)
    return plan


def _time_like(t: Union[torch.Tensor, float], reference: torch.Tensor) -> torch.Tensor:
    """Cast a time value to a reference device/dtype and add trailing axes."""

    if isinstance(t, torch.Tensor):
        result = t.to(device=reference.device, dtype=reference.dtype)
    else:
        result = torch.as_tensor(t, device=reference.device, dtype=reference.dtype)
    while result.ndim < reference.ndim:
        result = result.unsqueeze(-1)
    return result


def gamma_to_time(
    gamma: Union[torch.Tensor, float], sigma: float = _BRIDGE_SIGMA
) -> torch.Tensor:
    """Map bridge gamma to progress ``sigmoid(log(sigma**2) - gamma)``."""

    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if isinstance(gamma, torch.Tensor):
        if gamma.is_floating_point():
            gamma_tensor = gamma
        else:
            gamma_tensor = gamma.to(torch.float32)
    else:
        gamma_tensor = torch.as_tensor(gamma, dtype=torch.float32)
    sigma_sq = torch.as_tensor(
        sigma * sigma, device=gamma_tensor.device, dtype=gamma_tensor.dtype
    )
    return torch.sigmoid(torch.log(sigma_sq) - gamma_tensor)


def bridge_state(
    mask: torch.Tensor,
    endpoint: torch.Tensor,
    t: Union[torch.Tensor, float],
    noise: torch.Tensor,
    sigma: float = _BRIDGE_SIGMA,
) -> torch.Tensor:
    """Evaluate the raw-embedding bridge state at time ``t``.

    The caller supplies FP32 tensors for the training path.  No normalization
    or embedding-scale adjustment is applied here.
    """

    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    work_dtype = torch.promote_types(torch.promote_types(mask.dtype, endpoint.dtype), noise.dtype)
    if not torch.empty((), dtype=work_dtype).is_floating_point():
        work_dtype = torch.float32
    mask = mask.to(dtype=work_dtype)
    endpoint = endpoint.to(dtype=work_dtype)
    noise = noise.to(dtype=work_dtype)
    time = _time_like(t, mask)
    variance_scale = torch.sqrt(time * (1.0 - time))
    return (1.0 - time) * mask + time * endpoint + sigma * variance_scale * noise


def bridge_transition(
    z: torch.Tensor,
    xhat: torch.Tensor,
    t: Union[torch.Tensor, float],
    t_next: Union[torch.Tensor, float],
    noise: torch.Tensor,
    sigma: float = _BRIDGE_SIGMA,
) -> torch.Tensor:
    """Advance a bridge state using the conditional transition formula.

    ``t_next == t`` is returned exactly from ``z``.  This explicit branch also
    avoids a ``0/0`` at the terminal endpoint ``t=t_next=1``.
    """

    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    work_dtype = torch.promote_types(torch.promote_types(z.dtype, xhat.dtype), noise.dtype)
    if not torch.empty((), dtype=work_dtype).is_floating_point():
        work_dtype = torch.float32
    z = z.to(dtype=work_dtype)
    xhat = xhat.to(dtype=work_dtype)
    noise = noise.to(dtype=work_dtype)
    time = _time_like(t, z)
    next_time = _time_like(t_next, z)

    same = next_time == time
    # A safe denominator makes the candidate finite for the exact terminal
    # equality case; torch.where below selects z there without changing it.
    denominator = torch.where(same, torch.ones_like(time), 1.0 - time)
    delta = next_time - time
    a = delta / denominator
    variance = torch.sqrt(torch.clamp(delta * (1.0 - next_time) / denominator, min=0.0))
    candidate = (1.0 - a) * z + a * xhat + sigma * variance * noise
    return torch.where(same, z, candidate)


def time_clock(
    k: int, U: int, device: Optional[Union[torch.device, str]] = None, lag: float = 0.15
) -> torch.Tensor:
    """Return the fixed per-slot clock from the S1 decoding specification."""

    if not isinstance(U, int) or U <= 0:
        raise ValueError("U must be a positive integer")
    if not isinstance(k, int) or k < 0 or k >= U:
        raise ValueError("k must satisfy 0 <= k < U")
    if lag < 0 or lag >= 1:
        raise ValueError("lag must lie in [0, 1)")
    if U == 1:
        return torch.zeros((1,), dtype=torch.float32, device=device)
    if k == 0:
        return torch.zeros((U,), dtype=torch.float32, device=device)

    u = float(k) / float(U - 1)
    slots = torch.arange(U, dtype=torch.float32, device=device)
    lag_j = lag * slots / float(U - 1)
    r = torch.clamp((u - lag_j) / (1.0 - lag_j), min=0.0, max=1.0)
    gamma = 6.0 - 16.0 * r
    times = gamma_to_time(gamma, sigma=_BRIDGE_SIGMA).to(torch.float32)
    return torch.where(r == 0, torch.zeros_like(times), times)


def probability_hybrid(step: Union[int, float, torch.Tensor]) -> Union[float, torch.Tensor]:
    """Return the prescribed H1 probability of choosing the C branch."""

    if isinstance(step, torch.Tensor):
        value = step.to(dtype=torch.float32)
        zero = torch.zeros_like(value)
        ramp = 0.5 * (value - 600.0) / 600.0
        result = torch.where(value <= 600.0, zero, torch.where(value <= 1200.0, ramp, torch.full_like(value, 0.5)))
        return result
    value = float(step)
    if value <= 600.0:
        return 0.0
    if value <= 1200.0:
        return 0.5 * (value - 600.0) / 600.0
    return 0.5


def corrupt_embeddings(
    embedding_module: Any, plan: Dict[str, Any], device: Union[torch.device, str]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create differentiable noisy/clean embeddings from a prepared plan.

    Embeddings and bridge arithmetic are evaluated in FP32.  The returned pair
    has shape ``[B_exp, L, H]`` and remains differentiable with respect to the
    current embedding module, including the mask embedding and soft endpoints.
    The noise generator is created on ``device`` from the plan's one seed.
    """

    target_device = torch.device(device)
    expanded_ids = plan["input_ids"].to(device=target_device)
    progress = plan["progress"].to(device=target_device, dtype=torch.float32)
    soft_mask = plan.get("soft_mask")
    if soft_mask is None:
        soft_mask = torch.zeros_like(progress, dtype=torch.bool)
    else:
        soft_mask = soft_mask.to(device=target_device, dtype=torch.bool)

    batch, expanded_length = expanded_ids.shape
    length = progress.shape[1]
    if expanded_length == 2 * length:
        clean_ids = expanded_ids[:, length:]
    elif expanded_length == length:
        # This fallback keeps the helper usable with a compact manually-built
        # plan; prepare_plan always emits the official two-stream layout.
        clean_ids = expanded_ids
    else:
        raise ValueError("plan input_ids must have length L or 2*L")

    clean_embeddings = embedding_module(clean_ids).float()
    mask_id = int(plan.get("mask_id", _DEFAULT_MASK_ID))
    mask_token = torch.full((1,), mask_id, dtype=torch.long, device=target_device)
    mask_embedding = embedding_module(mask_token).float()[0]
    mask_embedding = mask_embedding.view(*([1] * (clean_embeddings.ndim - 1)), -1)
    mask_embedding = mask_embedding.expand_as(clean_embeddings)

    t = progress.unsqueeze(-1)
    t_zero = progress == 0
    t_one = progress == 1
    interior = ~(t_zero | t_one)

    # Use explicit endpoint selection so padding and hard masks cannot expose
    # their clean token through labels or an approximate t value.
    noisy_embeddings = torch.where(t_zero.unsqueeze(-1), mask_embedding, clean_embeddings)
    noisy_embeddings = torch.where(t_one.unsqueeze(-1), clean_embeddings, noisy_embeddings)

    if bool(torch.any(interior)):
        seed_tensor = plan.get("noise_seed", torch.tensor(0, dtype=torch.int64))
        seed = int(seed_tensor.item()) if isinstance(seed_tensor, torch.Tensor) else int(seed_tensor)
        row_ids = plan.get("row_ids")
        if row_ids is None:
            row_ids = torch.arange(batch, dtype=torch.int64)
        row_ids = row_ids.to(device="cpu", dtype=torch.int64)
        # Seed one generator per expanded row.  A microbatch can therefore
        # slice any rows from the update without resetting their noise stream.
        noise_rows = []
        for row in range(batch):
            row_seed = (seed + int(row_ids[row].item())) % (2**63 - 1)
            noise_generator = torch.Generator(device=target_device)
            noise_generator.manual_seed(row_seed)
            noise_rows.append(
                torch.randn(
                    clean_embeddings[row].shape,
                    generator=noise_generator,
                    device=target_device,
                    dtype=torch.float32,
                )
            )
        noise = torch.stack(noise_rows, dim=0)
        bridge = bridge_state(
            mask_embedding,
            clean_embeddings,
            progress,
            noise,
            sigma=float(plan.get("sigma", _BRIDGE_SIGMA)),
        )
        noisy_embeddings = torch.where(interior.unsqueeze(-1), bridge, noisy_embeddings)

    return noisy_embeddings, clean_embeddings, progress


__all__ = [
    "prepare_plan",
    "prepare_full_bb_plan",
    "corrupt_embeddings",
    "gamma_to_time",
    "bridge_state",
    "bridge_transition",
    "time_clock",
    "probability_hybrid",
]
