"""Generate with SC-dLLM's native discrete and continuous samplers."""

import argparse
import json
from pathlib import Path

import torch

from .batch import generate_sc_dllm_batch
from .checkpoint import load_sc_dllm_for_inference
from .model import load_sc_dllm_tokenizer
from .sampling_discrete import sample_sc_dllm_discrete
from .tau import sample_sc_dllm_tau


def generate_sc_dllm(model, prompt_ids, *, mode="tau", threshold=None,
                     seed=2718, max_new_tokens=1024, trace=False, trace_max_blocks=2,
                     trace_predictions=False, mask_id=None, eos_id=None,
                     block_size=None, subblock_size=None, max_context=2048, sigma=None):
    """Generate one prompt with optional Tau step and posterior traces."""
    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        if mode == "tau":
            return sample_sc_dllm_tau(model, prompt_ids, m=8, seed=seed, max_new_tokens=max_new_tokens,
                                     trace=trace, release_threshold=0.9 if threshold is None else threshold,
                                     fast_path=True, early_finish=False, trace_max_blocks=trace_max_blocks,
                                     trace_predictions=trace_predictions,
                                     mask_id=mask_id, eos_id=eos_id,
                                     block_size=block_size, subblock_size=subblock_size,
                                     max_context=max_context, sigma=sigma)
        if mode == "discrete":
            return sample_sc_dllm_discrete(model, prompt_ids,
                                           threshold=1.0 if threshold is None else threshold,
                                           seed=seed, max_new_tokens=max_new_tokens,
                                           mask_id=mask_id, eos_id=eos_id,
                                           block_size=block_size, subblock_size=subblock_size,
                                           max_context=max_context, sigma=sigma)
    raise ValueError(f"Unknown sampler mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Safetensors export directory or legacy checkpoint file")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", "--qwen", dest="qwen",
                        help="Base AR model directory for legacy dense checkpoints")
    parser.add_argument("--mask-token", default="|<MASK>|")
    parser.add_argument("--raw-prompt", action="store_true",
                        help="Encode --prompt as raw text without applying chat template")
    parser.add_argument("--mode", choices=("tau", "discrete"), default="tau")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--trace", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-ids", type=Path, help="A JSON array of token IDs or an array of Tau prompts")
    args = parser.parse_args()
    tokenizer = load_sc_dllm_tokenizer(args.tokenizer, mask_token=args.mask_token)
    if args.prompt_ids:
        prompts = json.loads(args.prompt_ids.read_text())
        if prompts and isinstance(prompts[0], list):
            if args.mode != "tau" or args.trace:
                parser.error("Batched token IDs use Tau without per-step trace")
            model = load_sc_dllm_for_inference(args.checkpoint, qwen=args.qwen)
            results, batch = generate_sc_dllm_batch(
                model, prompts, seed=args.seed, max_new_tokens=args.max_new_tokens,
                threshold=0.9 if args.threshold is None else args.threshold,
            )
            for result in results:
                result["text"] = tokenizer.decode(result["generated_ids"], skip_special_tokens=True)
            print(json.dumps(dict(results=results, batch=batch), ensure_ascii=False))
            return
        ids = torch.tensor([prompts], dtype=torch.long)
    else:
        if not args.raw_prompt and getattr(tokenizer, "chat_template", None):
            ids = tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                                                 add_generation_prompt=True, return_tensors="pt")
        else:
            ids = tokenizer(args.prompt, add_special_tokens=True, return_tensors="pt")["input_ids"]
    model = load_sc_dllm_for_inference(args.checkpoint, qwen=args.qwen)
    result = generate_sc_dllm(model, ids, mode=args.mode, threshold=args.threshold, seed=args.seed,
                              max_new_tokens=args.max_new_tokens, trace=args.trace)
    result["text"] = tokenizer.decode(result["generated_ids"], skip_special_tokens=True)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
