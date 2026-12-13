"""Dense and FSDP checkpoint I/O, including the existing SC-dLLM formats."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                    ShardedOptimStateDictConfig, ShardedStateDictConfig,
                                    StateDictType)
from transformers.modeling_utils import no_init_weights

from .model import SCDLLMConfig, SCDLLMModel, load_sc_dllm_from_ar, load_sc_dllm_from_qwen


def read(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state_all(rng["cuda"])


def write_new(path, write):
    """Publish a complete new checkpoint without replacing an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def save_dense(path, model, optimizer, step, cursor):
    optimizer.zero_grad(set_to_none=True)
    record = dict(step=step, data_cursor=cursor, model=model.state_dict(),
                  model_config=model.config.to_dict(), optimizer=optimizer.state_dict(),
                  rank_states=[{"rng": capture_rng()}])
    write_new(path, lambda stream: torch.save(record, stream))


def restore_dense(path, model, optimizer):
    record = read(path)
    model.load_state_dict(record["model"], strict=True)
    optimizer.load_state_dict(record["optimizer"])
    return record["step"], record["data_cursor"], record["rank_states"][0]["rng"]


def shard_paths(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    root = Path(manifest.get("storage_root", path.parent)) / manifest["generation"]
    return [root / name for name in manifest["rank_files"]]


@contextmanager
def sharded_state(objective):
    with FSDP.state_dict_type(objective, StateDictType.SHARDED_STATE_DICT,
                             ShardedStateDictConfig(offload_to_cpu=True),
                             ShardedOptimStateDictConfig(offload_to_cpu=True)):
        yield


def save_sharded(path, objective, optimizer, step, cursor):
    path = Path(path).resolve()
    rank, world = dist.get_rank(), dist.get_world_size()
    chosen = [None]
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        chosen[0] = tempfile.mkdtemp(prefix=f"{path.stem}-", dir=path.parent)
    dist.broadcast_object_list(chosen, src=0)
    target = Path(chosen[0])
    with sharded_state(objective):
        model = objective.state_dict()
        optim = FSDP.optim_state_dict(objective, optimizer)
    payload = dict(model=model, optimizer=optim, rng=capture_rng(),
                   model_config=objective.module.student.config.to_dict(),
                   state=dict(step=step, data_cursor=cursor))
    write_new(target / f"rank-{rank}.pt", lambda stream: torch.save(payload, stream))
    dist.barrier()
    if rank == 0:
        manifest = dict(generation=target.name, step=step,
                        rank_files=[f"rank-{index}.pt" for index in range(world)])
        write_new(path, lambda stream: stream.write(json.dumps(manifest).encode()))
    dist.barrier()


def restore_sharded(path, objective, optimizer):
    record = read(shard_paths(path)[dist.get_rank()])
    with sharded_state(objective):
        objective.load_state_dict(record["model"], strict=True)
        local_optimizer = FSDP.optim_state_dict_to_load(objective, optimizer, record["optimizer"])
        optimizer.load_state_dict(local_optimizer)
    state = record["state"]
    return state["step"], state["data_cursor"], record["rng"]


@contextmanager
def decode_local_shards():
    """Deserialize each legacy FSDP rank into its CPU-local tensors."""
    from torch.distributed._shard.sharded_tensor import ShardedTensor

    def local_only(value, state):
        (value._local_shards, value._metadata, value._saved_process_group_state,
         value._sharding_spec, value._init_rrefs) = state

    original = ShardedTensor.__setstate__
    ShardedTensor.__setstate__ = local_only
    try:
        yield ShardedTensor
    finally:
        ShardedTensor.__setstate__ = original


def load_sharded_weights(path):
    """Assemble model tensors only, without writing a converted checkpoint."""
    full = {}
    config = None
    with decode_local_shards() as shard_type:
        for rank in shard_paths(path):
            record = read(rank)
            config = record["model_config"]
            for key, value in record["model"].items():
                name = key.removeprefix("student.")
                if isinstance(value, shard_type):
                    if name not in full:
                        metadata = value._metadata
                        full[name] = torch.empty(tuple(metadata.size), dtype=metadata.tensor_properties.dtype)
                    for shard in value._local_shards:
                        offsets = shard.metadata.shard_offsets
                        sizes = shard.metadata.shard_sizes
                        indices = tuple(slice(start, start + size) for start, size in zip(offsets, sizes))
                        full[name][indices].copy_(shard.tensor)
                elif name not in full:
                    full[name] = value.clone()
            del record
    return config, full


def _load_legacy_inference_model(path, device, qwen):
    if path.suffix == ".json":
        config, weights = load_sharded_weights(path)
    else:
        record = read(path)
        config, weights = record.get("model_config"), record["model"]
    if config is None:
        model = load_sc_dllm_from_qwen(qwen or record["config"]["qwen"], device, gradient_checkpointing=False)
        model.config.history_conditioning = record["config"].get("history_conditioning", "noisy")
        model.load_state_dict(weights, strict=True)
    else:
        with no_init_weights():
            model = SCDLLMModel(SCDLLMConfig.from_dict(config))
        model.load_state_dict(weights, strict=True, assign=True)
        if model.config.tie_word_embeddings:
            model.tie_weights()
        model.to(device)
    return model


def export_hf_checkpoint(path, model, tokenizer=None, dtype=torch.bfloat16):
    """Export an SC-dLLM model (and optional tokenizer) as a HuggingFace safetensors directory."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state_dict = {
        key: value.detach().to(device="cpu", dtype=dtype if value.is_floating_point() else value.dtype)
        for key, value in model.state_dict().items()
    }
    model.save_pretrained(path, state_dict=state_dict, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(path)
    return path


def load_sc_dllm_for_inference(path, device="cuda", qwen=None):
    path = Path(path)
    if path.is_dir():
        model, loading_info = SCDLLMModel.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
            torch_dtype="auto", output_loading_info=True,
        )
        if any(loading_info.values()):
            raise ValueError(f"Incomplete SC-dLLM weights in {path}: {loading_info}")
        model.to(device)
    else:
        model = _load_legacy_inference_model(path, device, qwen)
    model.gradient_checkpointing_disable()
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = True
    return model
