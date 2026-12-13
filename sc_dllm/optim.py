"""Same-position CE updates with one globally seeded corruption plan."""

from contextlib import nullcontext
from functools import partial
import random

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.fsdp import BackwardPrefetch, FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .corruption import _BRIDGE_SIGMA, _DEFAULT_MASK_ID, _eligible_response, prepare_full_bb_plan, prepare_plan
from .model import SCDLLMTimeConditioner, exact_ce, resolve_mask_id
from .schedule import learning_rate


def make_plan(batch, step, branch, *, mask_id=_DEFAULT_MASK_ID, block_size=32, sigma=_BRIDGE_SIGMA):
    ids, labels, segments = (batch[name] for name in ("input_ids", "labels", "segment_ids"))
    hybrid = torch.Generator().manual_seed(84242 + step * 1013)
    if branch == "BB_IID":
        return prepare_full_bb_plan(ids, labels, segments, hybrid, mask_id=mask_id, sigma=sigma)
    if branch != "D":
        raise ValueError(f"Unknown training branch: {branch}")
    if not _eligible_response(ids, labels, segments, mask_id).any():
        raise ValueError("The packed batch has no training labels")
    base = torch.Generator().manual_seed(42 + step * 1009)
    while True:
        plan = prepare_plan(ids, labels, segments, "D", base, hybrid,
                            mask_id=mask_id, block_size=block_size, sigma=sigma)
        if plan["count"]:
            return plan


def microplans(plan, original_rows, microbatch, branch):
    views = 2 if branch == "D" else 1
    expanded = original_rows * views
    for start in range(0, original_rows, microbatch):
        stop = min(start + microbatch, original_rows)
        indices = torch.cat([torch.arange(start + view * original_rows, stop + view * original_rows)
                             for view in range(views)])
        part = {key: (value[indices] if isinstance(value, torch.Tensor) and value.ndim
                      and value.shape[0] == expanded else value)
                for key, value in plan.items()}
        part["count"] = int(part["prediction_mask"].sum())
        yield part


class SCDLLMTrainingObjective(nn.Module):
    def __init__(self, student, chunk_size):
        super().__init__()
        self.student = student
        self.chunk_size = chunk_size

    def forward(self, part):
        device_type = self.student.device.type
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
            hidden = self.student.prepared_hidden(part)
            return exact_ce(self.student, hidden, part, self.chunk_size)


def build_sc_dllm_objective(model, cfg):
    objective = SCDLLMTrainingObjective(model, cfg["exact_ce_chunk_size"])
    parallel = cfg.get("parallel", "ddp")
    if parallel == "single":
        return objective
    if parallel == "fsdp":
        strategy = ShardingStrategy.FULL_SHARD if dist.get_world_size() > 1 else ShardingStrategy.NO_SHARD
        return FSDP(objective, sharding_strategy=strategy,
                    auto_wrap_policy=partial(transformer_auto_wrap_policy,
                        transformer_layer_cls={type(model.model.layers[0]), SCDLLMTimeConditioner}),
                    device_id=torch.cuda.current_device(), limit_all_gathers=True,
                    backward_prefetch=BackwardPrefetch.BACKWARD_POST, forward_prefetch=False,
                    use_orig_params=False, sync_module_states=True)
    return DistributedDataParallel(
        objective,
        device_ids=[torch.cuda.current_device()], find_unused_parameters=True,
        broadcast_buffers=False, gradient_as_bucket_view=True,
    )


def optimizer_for(model, cfg):
    params = list(model.parameters())
    on_cuda = bool(params) and params[0].device.type == "cuda"
    opt_name = str(cfg.get("optimizer", "adamw")).lower()
    betas = tuple(cfg["betas"])
    lr = cfg["learning_rate"]
    eps = cfg["eps"]
    weight_decay = cfg["weight_decay"]

    if opt_name in ("paged_adamw_8bit", "adamw_8bit", "bnb_adamw_8bit"):
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ImportError(
                f"optimizer={opt_name!r} requires bitsandbytes. Install it with: pip install bitsandbytes"
            ) from exc
        opt_cls = bnb.optim.PagedAdamW8bit if opt_name == "paged_adamw_8bit" else bnb.optim.AdamW8bit
        return opt_cls(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    if opt_name in ("adamw", "adamw_torch", "adamw_torch_fused"):
        return torch.optim.AdamW(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fused=on_cuda
        )

    raise ValueError(
        f"Unknown optimizer {opt_name!r}; expected 'adamw', 'adamw_torch', 'paged_adamw_8bit', or 'adamw_8bit'."
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unwrap_student(objective):
    if hasattr(objective, "module"):
        return objective.module.student
    return objective.student


def update_sc_dllm(objective, optimizer, batch, step, branch, cfg):
    """Accumulate the global loss denominator across all labels and D views."""
    distributed = dist.is_available() and dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    objective.train()
    student = _unwrap_student(objective)
    mask_id = resolve_mask_id(model=student, mask_id=cfg.get("mask_token_id"))
    block_size = int(cfg.get("block_size", getattr(student.config, "bd_size", 32)))
    sigma = float(cfg.get("sigma", getattr(student.config, "sigma", _BRIDGE_SIGMA)))
    plan = make_plan(batch, step, branch, mask_id=mask_id, block_size=block_size, sigma=sigma)
    denominator = int(plan["count"])
    if not denominator:
        raise ValueError("The packed batch has no training labels")
    parts = list(microplans(plan, len(batch["input_ids"]), cfg["microbatch"], branch))[rank::world]
    optimizer.zero_grad(set_to_none=True)
    sharded = isinstance(objective, FSDP)
    is_ddp = isinstance(objective, DistributedDataParallel)
    rate = learning_rate(cfg, step)
    for group in optimizer.param_groups:
        group["lr"] = rate
    keys = ("hard_ce_sum", "soft_ce_sum", "hard_count", "soft_count", "count")
    totals = dict.fromkeys(keys, 0)
    for index, part in enumerate(parts):
        sync = objective.no_sync() if is_ddp and index < len(parts) - 1 else nullcontext()
        with sync:
            loss_sum, metrics = objective(part)
            (world * loss_sum / denominator).backward()
        for key in keys:
            totals[key] += metrics[key]
        del loss_sum, metrics
    if sharded:
        grad = objective.clip_grad_norm_(cfg["max_grad_norm"])
        if not torch.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient at update {step}")
    else:
        grad = torch.nn.utils.clip_grad_norm_(student.parameters(),
                                              cfg["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    if sharded:
        optimizer.zero_grad(set_to_none=True)
    if distributed:
        reduced = torch.tensor(list(totals.values()), dtype=torch.float64, device=grad.device)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        totals = dict(zip(keys, reduced.cpu().tolist()))
    for key in ("hard_count", "soft_count", "count"):
        totals[key] = int(totals[key])
    return dict(step=step, branch=branch, **totals,
                loss=(totals["hard_ce_sum"] + totals["soft_ce_sum"]) / denominator,
                denominator=denominator, grad_norm=float(grad), learning_rate=rate)
