"""Train SC-dLLM or continue from an existing checkpoint."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from . import checkpoint
from .data import SCDLLMPackedDataset
from .model import load_sc_dllm_from_ar, load_sc_dllm_tokenizer
from .optim import build_sc_dllm_objective, optimizer_for, seed_all, update_sc_dllm
from .schedule import branches


def train_sc_dllm(cfg, model_path, data, output, resume=None, stop_step=None, export_hf=None):
    output = Path(output)
    model_path = model_path or cfg.get("base_model")
    if not model_path:
        raise ValueError("Provide --model/--qwen or set 'base_model' in the recipe config")
    if resume is None and cfg.get("start_update", 0):
        raise ValueError("This continuation recipe requires --resume")

    parallel = cfg.get("parallel", "ddp")
    use_dist = parallel != "single"
    if use_dist:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        device = f"cuda:{local_rank}"
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        rank, world = 0, 1

    do_export_hf = cfg.get("export_hf", False) if export_hf is None else bool(export_hf)
    try:
        rows_per_update = cfg["global_batch"]
        if rows_per_update % (cfg["microbatch"] * world):
            raise ValueError("Global batch must divide evenly into microbatches across ranks")
        rows = SCDLLMPackedDataset(data)
        mask_token = cfg.get("mask_token", "|<MASK>|")
        tokenizer = load_sc_dllm_tokenizer(model_path, mask_token=mask_token)
        model = load_sc_dllm_from_ar(
            model_path,
            device=device,
            gradient_checkpointing=cfg.get("gradient_checkpointing", True),
            tokenizer=tokenizer,
            mask_token=mask_token,
            bd_size=cfg.get("block_size", 32),
            subblock_size=cfg.get("subblock_size", 8),
            sigma=cfg.get("sigma", 0.2),
            attention_bias=cfg.get("attention_bias", None),
            torch_dtype=cfg.get("model_dtype", "fp32"),
        )
        model.config.history_conditioning = cfg["history_conditioning"]
        objective = build_sc_dllm_objective(model, cfg)
        sharded = parallel == "fsdp"
        optimizer = optimizer_for(objective if sharded else model, cfg)
        seed_all(cfg["training_seed"])
        step, cursor = 0, 0
        if resume is not None:
            if sharded:
                step, cursor, rng = checkpoint.restore_sharded(resume, objective, optimizer)
            else:
                step, cursor, rng = checkpoint.restore_dense(resume, model, optimizer)
            checkpoint.restore_rng(rng)
        if step < cfg.get("start_update", 0):
            raise ValueError("Checkpoint precedes the start of this continuation recipe")
        end = cfg["max_updates"] if stop_step is None else stop_step
        curriculum = branches(cfg)
        if end > cfg["max_updates"] or end <= step:
            raise ValueError("Stop step must follow the starting step and fit the recipe")
        if cursor + (end - step) * rows_per_update > rows.count:
            raise ValueError("The packed data ends before the requested stop step")
        for step in range(step + 1, end + 1):
            record = update_sc_dllm(objective, optimizer, rows.batch_at(cursor, rows_per_update),
                                    step, curriculum[step - 1], cfg)
            cursor += rows_per_update
            if rank == 0:
                print(json.dumps(dict(record, data_cursor=cursor)), flush=True)
            if step % cfg["save_every"] == 0 or step == end:
                if sharded:
                    checkpoint.save_sharded(output / f"step-{step:05d}.json",
                                            objective, optimizer, step, cursor)
                elif rank == 0:
                    checkpoint.save_dense(output / f"step-{step:05d}.pt",
                                          model, optimizer, step, cursor)
        if do_export_hf and not sharded and rank == 0:
            checkpoint.export_hf_checkpoint(output / "checkpoint-final", model, tokenizer=tokenizer)
    finally:
        if use_dist and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--model", "--qwen", dest="model", default=None,
                        help="AR base model directory or HF repo ID (overrides recipe base_model)")
    parser.add_argument("--data", type=Path, required=True, help="Packed .npy arrays directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-step", type=int)
    parser.add_argument("--export-hf", action="store_true", default=None,
                        help="Export a HuggingFace safetensors checkpoint-final directory on completion")
    args = parser.parse_args()
    train_sc_dllm(json.loads(args.recipe.read_text()), args.model, args.data, args.output,
                  args.resume, args.stop_step, export_hf=args.export_hf)


if __name__ == "__main__":
    main()
