"""Tests for parameterized Llama/Boldt-1B and Qwen2 support in SC-dLLM."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from sc_dllm import checkpoint
from sc_dllm.batch import generate_sc_dllm_batch
from sc_dllm.corruption import prepare_full_bb_plan, prepare_plan
from sc_dllm.data import SCDLLMPackedDataset
from sc_dllm.generate import generate_sc_dllm
from sc_dllm.likelihood import score_sc_dllm_first_token
from sc_dllm.model import (
    SCDLLMConfig,
    SCDLLMModel,
    load_sc_dllm_from_ar,
    resolve_eos_id,
    resolve_mask_id,
)
from sc_dllm.optim import build_sc_dllm_objective, optimizer_for, update_sc_dllm
from sc_dllm.pack import pack_sc_dllm_records
from sc_dllm.sampling_block import sample_sc_dllm_block
from sc_dllm.schedule import branches, learning_rate
from sc_dllm.tau import sample_sc_dllm_tau


class DummyTokenizer:
    """Minimal Boldt-like tokenizer (eos_token_id=0, tight vocab_size=64 -> 65 with mask)."""

    def __init__(self, vocab_size=64, mask_token="<|mask|>"):
        self._vocab = {f"tok_{i}": i for i in range(vocab_size)}
        self._vocab[mask_token] = vocab_size
        self.mask_token = mask_token
        self.mask_token_id = vocab_size
        self.eos_token_id = 0
        self.chat_template = None

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return len(self._vocab)

    def save_pretrained(self, path):
        (Path(path) / "dummy_tokenizer.json").write_text(json.dumps({"vocab_size": len(self._vocab)}))


def _make_tiny_llama_dir(tmp_path: Path, vocab_size: int = 64) -> Path:
    src = tmp_path / "tiny-boldt"
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=1,
        tie_word_embeddings=False,
    )
    llama = LlamaForCausalLM(cfg)
    llama.save_pretrained(src)
    return src


def test_boldt_config_json_is_valid():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "sc-dllm-boldt-1b.json"
    cfg = json.loads(cfg_path.read_text())
    assert cfg["base_model"] == "Boldt/Boldt-1B"
    assert cfg["attention_bias"] is False
    assert cfg["eos_token_id"] == 0
    assert cfg["mask_token_id"] == 32000
    assert cfg["seq_len"] % cfg["block_size"] == 0
    assert cfg["block_size"] % cfg["subblock_size"] == 0
    assert cfg["global_batch"] % cfg["microbatch"] == 0


def test_resolve_ids_handles_eos_zero():
    model = SimpleNamespace(config=SimpleNamespace(mask_token_id=32000, eos_token_id=0))
    assert resolve_mask_id(model=model) == 32000
    assert resolve_eos_id(model=model) == 0
    assert resolve_eos_id(model=model, eos_id=0) == 0


def test_attention_bias_defaults_qwen_vs_llama():
    qwen_cfg = SCDLLMConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4)
    qwen_model = SCDLLMModel(qwen_cfg)
    assert qwen_model.model.layers[0].self_attn.q_proj.bias is not None

    llama_cfg = SCDLLMConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
                             attention_bias=False)
    llama_model = SCDLLMModel(llama_cfg)
    assert llama_model.model.layers[0].self_attn.q_proj.bias is None
    assert llama_model.model.layers[0].self_attn.k_proj.bias is None
    assert llama_model.model.layers[0].self_attn.v_proj.bias is None


def test_load_from_llama_resizes_embeddings_and_preserves_weights(tmp_path):
    src = _make_tiny_llama_dir(tmp_path, vocab_size=64)
    llama_ref = LlamaForCausalLM.from_pretrained(src)
    tok = DummyTokenizer(vocab_size=64, mask_token="<|mask|>")

    model = load_sc_dllm_from_ar(
        src,
        device="cpu",
        gradient_checkpointing=False,
        tokenizer=tok,
        mask_token="<|mask|>",
        bd_size=16,
        subblock_size=4,
        sigma=0.25,
    )
    assert model.config.attention_bias is False
    assert model.config.eos_token_id == 0
    assert model.config.mask_token_id == 64
    assert model.get_input_embeddings().num_embeddings == 65
    assert model.lm_head.weight.shape[0] == 65
    assert model.model.layers[0].self_attn.q_proj.bias is None
    assert torch.allclose(model.get_input_embeddings().weight[:64], llama_ref.model.embed_tokens.weight)
    assert torch.allclose(model.model.layers[0].self_attn.q_proj.weight, llama_ref.model.layers[0].self_attn.q_proj.weight)
    assert torch.all(model.time_condition.w2.weight == 0)
    assert model.time_condition.sigma == pytest.approx(0.25)


def test_pack_train_export_and_sample_end_to_end(tmp_path):
    src = _make_tiny_llama_dir(tmp_path, vocab_size=64)
    tok = DummyTokenizer(vocab_size=64, mask_token="<|mask|>")
    model = load_sc_dllm_from_ar(
        src,
        device="cpu",
        gradient_checkpointing=False,
        tokenizer=tok,
        mask_token="<|mask|>",
        bd_size=16,
        subblock_size=4,
        sigma=0.2,
    )
    model.config.history_conditioning = "noisy"

    # Pack synthetic records with Boldt-style mask_id=64 and eos_id=0
    records = [
        {"input_ids": [2, 3, 4, 5, 6, 7, 8, 9, 10, 0], "loss_mask": [False, False] + [True] * 8}
        for _ in range(16)
    ]
    data_dir = tmp_path / "packed"
    pack_sc_dllm_records(records, data_dir, rows=4, mask_id=64, seq_len=64, block_size=16)
    ds = SCDLLMPackedDataset(data_dir)
    batch = ds.batch_at(0, 4)
    assert batch["input_ids"].shape == (4, 64)
    assert int((batch["input_ids"] == 64).sum()) > 0

    cfg = {
        "parallel": "single",
        "exact_ce_chunk_size": 32,
        "global_batch": 4,
        "microbatch": 2,
        "max_updates": 4,
        "endpoint_init_updates": 2,
        "d_fraction": 0.5,
        "warmup_updates": 1,
        "lr_schedule": "cosine",
        "learning_rate": 1e-4,
        "min_learning_rate": 1e-5,
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "block_size": 16,
        "subblock_size": 4,
        "sigma": 0.2,
        "mask_token_id": 64,
        "curriculum_seed": 7,
    }
    sched = branches(cfg)
    assert sched[:2] == ["D", "D"]
    assert set(sched[2:]) == {"D", "BB_IID"}
    assert learning_rate(cfg, 1) == pytest.approx(1e-4)
    assert learning_rate(cfg, 4) == pytest.approx(1e-5)

    objective = build_sc_dllm_objective(model, cfg)
    opt = optimizer_for(model, cfg)
    rec_d = update_sc_dllm(objective, opt, batch, step=1, branch="D", cfg=cfg)
    rec_bb = update_sc_dllm(objective, opt, batch, step=2, branch="BB_IID", cfg=cfg)
    assert rec_d["hard_count"] > 0 and rec_d["soft_count"] == 0
    assert rec_bb["soft_count"] > 0 and rec_bb["hard_count"] == 0
    assert np.isfinite(rec_d["loss"]) and np.isfinite(rec_bb["loss"])

    # Export to HF safetensors and reload cleanly
    export_dir = tmp_path / "hf-export"
    checkpoint.export_hf_checkpoint(export_dir, model, tokenizer=tok, dtype=torch.float32)
    reloaded = checkpoint.load_sc_dllm_for_inference(export_dir, device="cpu")
    assert reloaded.config.mask_token_id == 64
    assert reloaded.config.eos_token_id == 0
    assert reloaded.config.attention_bias is False

    prompt = torch.tensor([[2, 3, 4, 5, 6]], dtype=torch.long)

    # Tau sampler
    out_tau = generate_sc_dllm(reloaded, prompt, mode="tau", threshold=0.9, max_new_tokens=16, max_context=64)
    assert len(out_tau["generated_ids"]) >= 1
    assert 64 not in out_tau["generated_ids"]

    # Discrete sampler
    out_disc = generate_sc_dllm(reloaded, prompt, mode="discrete", threshold=0.9, max_new_tokens=16, max_context=64)
    assert len(out_disc["generated_ids"]) >= 1
    assert 64 not in out_disc["generated_ids"]

    # BlockSDE sampler
    out_blk = sample_sc_dllm_block(reloaded, prompt, sampler="SC-dLLM-BlockSDE", max_new_tokens=16, max_context=64)
    assert len(out_blk["generated_ids"]) >= 1
    assert 64 not in out_blk["generated_ids"]

    # Batched Tau sampler (exercises AST rewrite of tau.py)
    batch_res, batch_meta = generate_sc_dllm_batch(
        reloaded, [[2, 3, 4, 5], [7, 8, 9, 10]], max_new_tokens=16, threshold=0.9, max_context=64
    )
    assert len(batch_res) == 2
    assert batch_meta["active_requests"] == 2
    for res in batch_res:
        assert 64 not in res["generated_ids"]

    # Likelihood scoring with eos_id=0 and mask_id=64
    scores = score_sc_dllm_first_token(reloaded, [([2, 3, 4], [5]), ([7, 8], [9, 10])], max_context=64)
    assert len(scores) == 2 and all(np.isfinite(s) for s in scores)


def test_eos_zero_stops_generation_immediately():
    cfg = SCDLLMConfig(
        vocab_size=65,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_bias=False,
        bd_size=16,
        subblock_size=4,
        mask_token_id=64,
        eos_token_id=0,
    )
    model = SCDLLMModel(cfg).eval()
    # Force lm_head to overwhelmingly predict token 0 (EOS)
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[0].fill_(10.0)
        model.model.norm.weight.fill_(1.0)
        model.model.embed_tokens.weight.fill_(1.0)

    prompt = torch.tensor([[2, 3, 4]], dtype=torch.long)
    out = sample_sc_dllm_tau(model, prompt, release_threshold=0.9, max_new_tokens=32, max_context=64)
    assert out["stop_reason"] == "eos"
    assert out["generated_ids"] == [0]


def test_upstream_qwen_schedule_preserved():
    qwen_cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "sc-dllm-1.5b-base.json").read_text()
    )
    sched = branches(qwen_cfg)
    assert len(sched) == 6000
    assert sched[:1000] == ["D"] * 1000
    assert sched[1000:].count("D") == 2500
    assert sched[1000:].count("BB_IID") == 2500
    assert learning_rate(qwen_cfg, 250) == pytest.approx(1e-5)
    assert learning_rate(qwen_cfg, 500) == pytest.approx(2e-5)
