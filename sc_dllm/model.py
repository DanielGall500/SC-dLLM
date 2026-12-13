"""Continuous time conditioning and exact same-position cross entropy."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoTokenizer

from .corruption import _BRIDGE_SIGMA, _DEFAULT_MASK_ID, corrupt_embeddings
from .vendor.configuration import Fast_dLLM_QwenConfig as _BackboneConfig
from .vendor.modeling import Fast_dLLM_QwenForCausalLM as _BackboneModel
from .vendor.modeling import block_diff_mask

_DEFAULT_EOS_ID = 151645

# Static D/C shapes and the four fixed validation lengths share this function.
# torch2.6 FlexAttention cannot autotune symbolic mask-capture dimensions.
torch._dynamo.config.cache_size_limit = 32


class SCDLLMConfig(_BackboneConfig):
    model_type = "sc_dllm"

    def __init__(self, **kwargs):
        kwargs.pop("model_type", None)
        kwargs["architectures"] = ["SCDLLMModel"]
        super().__init__(**kwargs)


class SCDLLMTimeConditioner(nn.Module):
    """64 fixed sin/cos features; frequencies exp(-log(10000)*j/32)."""

    def __init__(self, hidden_size, sigma=_BRIDGE_SIGMA):
        super().__init__()
        self.sigma = float(sigma)
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(32).float() / 32))
        self.w1 = nn.Linear(64, 256)
        self.w2 = nn.Linear(256, hidden_size)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, t):
        interior = (t > 0) & (t < 1)
        # Never evaluate log(0) at exact endpoints, even in an inactive branch.
        safe = torch.where(interior, t.float(), torch.full_like(t, 0.5))
        gamma = math.log(self.sigma * self.sigma) + torch.log1p(-safe) - torch.log(safe)
        phase = gamma[..., None] * self.frequencies
        features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        residual = self.w2(F.silu(self.w1(features)))
        return torch.where(interior[..., None], 4 * safe[..., None] * (1 - safe[..., None]) * residual, 0.0)


def segment_attention(segment_ids, block_size=32):
    """Upstream dual-stream mask intersected with whole-example segments."""
    batch, length = segment_ids.shape

    def mask(b, h, q, k):
        qs = segment_ids[b, q % length]
        ks = segment_ids[b, k % length]
        same = (qs == ks) & (qs >= 0)
        allowed = block_diff_mask(b, h, q, k, block_size=block_size, n=length)
        # All row-tail padding queries retain self attention; no real query can
        # read them. Sample-end block padding shares its sample's segment.
        return (same & allowed) | ((qs < 0) & (q == k))

    if segment_ids.device.type != "cuda":
        q = torch.arange(2 * length, device=segment_ids.device)[:, None]
        k = torch.arange(2 * length, device=segment_ids.device)[None, :]
        allowed = block_diff_mask(None, None, q, k, block_size=block_size, n=length)
        qs = segment_ids[:, torch.arange(2 * length, device=segment_ids.device) % length]
        same = (qs[:, :, None] == qs[:, None, :]) & (qs[:, :, None] >= 0)
        self_pad = (qs[:, :, None] < 0) & (q[None, :, :] == k[None, :, :])
        return ((same & allowed[None, :, :]) | self_pad).unsqueeze(1)

    return create_block_mask(mask, B=batch, H=None, Q_LEN=2 * length,
                             KV_LEN=2 * length, device=segment_ids.device,
                             _compile=True)


class SCDLLMModel(_BackboneModel):
    config_class = SCDLLMConfig

    def __init__(self, config: SCDLLMConfig):
        for key, expected in (("prediction_alignment", "same_position"),
                              ("time_condition_kind", "endpoint_zero_input_residual")):
            setattr(config, key, expected)
        super().__init__(config)
        self.time_condition = SCDLLMTimeConditioner(
            config.hidden_size, sigma=getattr(config, "sigma", _BRIDGE_SIGMA)
        )

    def prepared_streams(self, plan):
        """Reuse corruption and time conditioning when constructing BB history."""
        noisy, clean, progress = corrupt_embeddings(self.get_input_embeddings(), plan, self.device)
        if bool(plan["soft_mask"].any()):
            noisy = noisy + self.time_condition(progress)
        mode = plan.get("history_conditioning", getattr(self.config, "history_conditioning", "clean"))
        # D retains clean history; BB uses the identical state in both streams.
        history = noisy if mode == "noisy" and plan["branch"] == "BB" else clean
        return torch.cat((noisy, history), dim=1)

    def prepared_hidden(self, plan):
        """Single explicit corruption; never call upstream automatic masking."""
        if not self.training:
            raise ValueError("Dual-stream forwards require training semantics, also under no_grad validation")
        device = self.device
        streams = self.prepared_streams(plan)
        segments = plan["segment_ids"].to(device)
        attention = segment_attention(segments, self.config.bd_size)
        out = self.model(inputs_embeds=streams, labels=plan["labels"].to(device),
                         attention_mask=attention, use_cache=False)
        return out.last_hidden_state[:, :plan["progress"].shape[1]]

    def forward(self, input_ids=None, inputs_embeds=None, progress=None, **kwargs):
        if self.training or kwargs.get("labels") is not None:
            raise ValueError("No-shift training requires prepared_hidden + exact_ce; causal loss is incompatible")
        if progress is not None:
            if inputs_embeds is None or input_ids is not None:
                raise ValueError("progress requires inputs_embeds alone")
            inputs_embeds = inputs_embeds + self.time_condition(progress)
        return super().forward(input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs)

    def generate(self, *args, **kwargs):
        raise ValueError("Use generate_sc_dllm for SC-dLLM inference")

def exact_ce(model, hidden, plan, chunk_size=128):
    """Same-position full vocabulary FP32 CE, differentiable sum per update.

    Checkpointing the head chunks avoids retaining all vocabulary logits for a
    microbatch. Each chunk uses precisely the same full softmax as unchunked CE.
    """
    device = hidden.device
    prediction = plan["prediction_mask"].to(device)
    labels = plan["labels"].to(device)
    soft = plan["soft_mask"].to(device)
    rows, targets = torch.where(prediction)
    h = hidden[rows, targets]
    y = labels[rows, targets]
    kinds = soft[rows, targets]
    weights = plan.get('loss_weights')
    if weights is not None:
        weights = weights.to(device)[rows, targets]
    total = hidden.new_zeros((), dtype=torch.float32)
    hard_sum = 0.0
    soft_sum = 0.0

    def head_ce(h_chunk, y_chunk):
        logits = model.lm_head(h_chunk)
        return F.cross_entropy(logits.float(), y_chunk, reduction="none")

    for start in range(0, len(y), chunk_size):
        end = start + chunk_size
        if torch.is_grad_enabled():
            losses = checkpoint(head_ce, h[start:end], y[start:end], use_reentrant=False)
        else:
            losses = head_ce(h[start:end], y[start:end])
        total = total + (losses.sum() if weights is None else (losses * weights[start:end]).sum())
        hard_sum += losses[~kinds[start:end]].detach().sum().item()
        soft_sum += losses[kinds[start:end]].detach().sum().item()
    return total, {"hard_ce_sum": hard_sum, "soft_ce_sum": soft_sum,
                   "hard_count": int((~kinds).sum()), "soft_count": int(kinds.sum()),
                   "count": len(y)}


def resolve_mask_id(model=None, tokenizer=None, mask_id=None, mask_token="|<MASK>|"):
    """Resolve the diffusion mask token ID without truthiness checks (safe for ID 0)."""
    if mask_id is not None:
        return int(mask_id)
    if model is not None:
        cfg_mask = getattr(model.config, "mask_token_id", None)
        if cfg_mask is not None:
            return int(cfg_mask)
    if tokenizer is not None:
        if getattr(tokenizer, "mask_token_id", None) is not None:
            return int(tokenizer.mask_token_id)
        vocab = tokenizer.get_vocab()
        if mask_token in vocab:
            return int(vocab[mask_token])
    return _DEFAULT_MASK_ID


def resolve_eos_id(model=None, tokenizer=None, eos_id=None):
    """Resolve the EOS token ID without truthiness checks (safe for eos_token_id == 0)."""
    if eos_id is not None:
        return int(eos_id)
    if model is not None:
        cfg_eos = getattr(model.config, "eos_token_id", None)
        if isinstance(cfg_eos, (list, tuple)) and cfg_eos:
            cfg_eos = cfg_eos[0]
        if cfg_eos is not None:
            return int(cfg_eos)
    if tokenizer is not None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            return int(tok_eos)
    return _DEFAULT_EOS_ID


def load_sc_dllm_tokenizer(path, mask_token="|<MASK>|"):
    tokenizer = AutoTokenizer.from_pretrained(path)
    if mask_token not in tokenizer.get_vocab():
        if tokenizer.mask_token is None:
            tokenizer.add_special_tokens({"mask_token": mask_token})
        else:
            tokenizer.add_special_tokens({"additional_special_tokens": [mask_token]})
    elif tokenizer.mask_token is None:
        tokenizer.mask_token = mask_token
    return tokenizer


def _resolve_torch_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    key = str(dtype).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported torch_dtype: {dtype!r}")
    return mapping[key]


def load_sc_dllm_from_ar(
    path,
    *,
    device="cuda",
    gradient_checkpointing=True,
    tokenizer=None,
    mask_token="|<MASK>|",
    bd_size=32,
    subblock_size=8,
    sigma=_BRIDGE_SIGMA,
    attention_bias=None,
    torch_dtype=torch.float32,
    local_files_only=False,
):
    """Initialize SC-dLLM from any Llama- or Qwen2-compatible AR checkpoint."""
    torch.manual_seed(42)
    path_obj = Path(path)
    if path_obj.is_dir() and (path_obj / "config.json").is_file():
        raw = json.loads((path_obj / "config.json").read_text())
        use_local = True
    else:
        raw = AutoConfig.from_pretrained(str(path), local_files_only=local_files_only).to_dict()
        use_local = local_files_only

    # Qwen2 configs omit attention_bias (default True); Llama/Boldt configs set False.
    inferred_bias = raw.pop("attention_bias", True)
    resolved_bias = inferred_bias if attention_bias is None else bool(attention_bias)

    raw.pop("model_type", None)
    raw.pop("architectures", None)
    raw.pop("bd_size", None)
    raw.pop("subblock_size", None)
    raw.pop("sigma", None)

    config = SCDLLMConfig(
        **raw,
        attention_bias=resolved_bias,
        bd_size=int(bd_size),
        subblock_size=int(subblock_size),
        sigma=float(sigma),
    )
    resolved_dtype = _resolve_torch_dtype(torch_dtype)
    model = SCDLLMModel.from_pretrained(
        str(path),
        config=config,
        torch_dtype=resolved_dtype,
        local_files_only=use_local,
    )
    # from_pretrained initializes missing modules after construction.
    nn.init.zeros_(model.time_condition.w2.weight)
    nn.init.zeros_(model.time_condition.w2.bias)

    if tokenizer is not None:
        vocab_size = model.get_input_embeddings().num_embeddings
        if len(tokenizer) > vocab_size:
            model.resize_token_embeddings(len(tokenizer))
        model.config.mask_token_id = resolve_mask_id(
            model=model, tokenizer=tokenizer, mask_token=mask_token
        )
        if model.config.eos_token_id is None and tokenizer.eos_token_id is not None:
            model.config.eos_token_id = int(tokenizer.eos_token_id)

    if model.config.tie_word_embeddings:
        model.tie_weights()
    model.to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def load_sc_dllm_from_qwen(path, device="cuda", gradient_checkpointing=True, **kwargs):
    """Backward-compatible wrapper for initializing SC-dLLM from a local Qwen directory."""
    kwargs.setdefault("local_files_only", True)
    return load_sc_dllm_from_ar(
        path,
        device=device,
        gradient_checkpointing=gradient_checkpointing,
        **kwargs,
    )
