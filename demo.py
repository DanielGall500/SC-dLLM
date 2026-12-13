# SPDX-License-Identifier: Apache-2.0
# Modified for SC-dLLM Tau inference and per-step token previews.
import argparse
import html
import json
import re
from pathlib import Path

import torch

from sc_dllm.checkpoint import load_sc_dllm_for_inference
from sc_dllm.generate import generate_sc_dllm
from sc_dllm.model import load_sc_dllm_tokenizer, resolve_eos_id, resolve_mask_id
from sc_dllm.tau import EOS, MASK


DEFAULT_PROMPT = "Solve 37 * 48 and explain the intermediate reasoning briefly."

STAGE_WIDTH = 720
STAGE_MIN_HEIGHT = 620
STAGE_FINAL_HEIGHT_VH = 72
STAGE_FINAL_MAX_HEIGHT = 860
TOKEN_GRID_MIN_HEIGHT = 600
FINAL_MARKDOWN_BASE_FONT_SIZE = 20
FINAL_MARKDOWN_MIN_FONT_SIZE = 11
PLAYBACK_INTERVAL_MS = 180


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize the full step-by-step decoding process of the diffusion LM."
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer")
    parser.add_argument("--model", "--qwen", dest="qwen", help="Base AR model for legacy dense checkpoints")
    parser.add_argument("--mask-token", default="|<MASK>|")
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--gsm8k-index", type=int, default=1)
    parser.add_argument("--gen-length", "--max-new-tokens", type=int, default=1024)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_prompt(args):
    if args.prompt is not None:
        return args.prompt

    try:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        return ds[args.gsm8k_index]["question"] + "\nLet's think step by step\n"
    except Exception:
        return DEFAULT_PROMPT


def tokenize_prompt(tokenizer, prompt, raw_prompt=False):
    if not raw_prompt and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        )
    return tokenizer(prompt, return_tensors="pt").input_ids


def format_token_label(tokenizer, token_id, mask_id, eos_id):
    if token_id == mask_id:
        return "[MASK]"
    if eos_id is not None and token_id == eos_id:
        return "[EOS]"

    text = tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if not text:
        text = tokenizer.convert_ids_to_tokens(token_id)
    if text is None:
        text = str(token_id)

    text = (
        text.replace("\n", "↵")
        .replace("\t", "⇥")
        .replace("\r", "␍")
        .replace(" ", "·")
    )
    if text == "":
        text = "∅"
    if len(text) > 20:
        text = text[:17] + "..."
    return text


def collect_token_labels(tokenizer, demo_trace):
    used_ids = set(demo_trace["generated_token_ids"])
    for frame in demo_trace["frames"]:
        used_ids.update(frame.get("visible_generated_ids", []))
    return {
        str(token_id): format_token_label(tokenizer, token_id, demo_trace["mask_id"], demo_trace["eos_id"])
        for token_id in sorted(used_ids)
    }


def enrich_demo_trace_for_render(
    tokenizer, prompt_length, result, threshold, *, mask_id=MASK, eos_id=EOS, block_length=32, subblock_size=8
):
    generated_ids = result["generated_ids"]
    initial_frame = {
        "state_mode": "before_first_step",
        "visible_generated_ids": [],
        "current_block_absolute_start": prompt_length,
        "block_end": prompt_length,
        "decoded_absolute_positions": [],
        "bridge_times": [],
        "top1_confidence": [],
    }
    frames = [initial_frame]
    blocks = []

    for block_id, block in enumerate(result["blocks"], start=1):
        block_start = block["block_start"]
        start = max(block_start, prompt_length)
        prefix = generated_ids[:start - prompt_length]
        committed = [mask_id] * (block["block_end"] - start)
        blocks.append(dict(block_id=block_id, block_start=block_start, steps=block["denoise"]))
        if block_id == 1:
            initial_frame.update(visible_generated_ids=committed.copy(), block_end=block["block_end"])

        for step_id, step in enumerate(block["steps"], start=1):
            visible = committed.copy()
            times = [None] * len(committed)
            confidence = [None] * len(committed)
            predictions = step["predictions"]
            for pos, token_id, t, p in zip(predictions["positions"], predictions["token_ids"],
                                           predictions["times"], predictions["confidence"]):
                index = block_start + pos - start
                visible[index], times[index], confidence[index] = token_id, t, p

            selected = [block_start + pos for pos in step["selected"]]
            for pos, token_id in zip(selected, step["selected_tokens"]):
                committed[pos - start] = token_id

            eos_pos = step["eos_position"]
            length = len(visible) if eos_pos is None else block_start + eos_pos + 1 - start
            visible_ids = prefix + visible[:length]
            preview_text = tokenizer.decode(
                [token_id for token_id in visible_ids if token_id != mask_id],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            frames.append({
                "state_mode": "after_step",
                "block_id": block_id,
                "step_id": step_id,
                "subblock_id": step["subblock_start"] // subblock_size + 1,
                "current_block_absolute_start": start,
                "block_end": start + length,
                "visible_generated_ids": visible_ids,
                "decoded_absolute_positions": selected,
                "bridge_times": times[:length],
                "top1_confidence": confidence[:length],
                "preview_text": preview_text,
            })

    frames.append({"state_mode": "final", "stop_reason": result["stop_reason"]})
    return dict(prompt_length=prompt_length, block_length=block_length, threshold=threshold,
                frames=frames, blocks=blocks, mask_id=mask_id, eos_id=eos_id,
                generated_token_ids=generated_ids)


def markdown_to_html(text):
    escaped = html.escape(text.replace("\r\n", "\n").replace("\r", "\n"))
    code_blocks = []

    def stash_code(match):
        code = match.group(1).strip("\n")
        placeholder = f"@@CODEBLOCK{len(code_blocks)}@@"
        code_blocks.append(f"<pre><code>{code}</code></pre>")
        return placeholder

    escaped = re.sub(r"```(?:[^\n`]*)\n(.*?)```", stash_code, escaped, flags=re.S)

    def format_inline(content):
        content = re.sub(r"`([^`]+)`", r"<code>\1</code>", content)
        content = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", content)
        content = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", content)
        return content

    parts = []
    paragraph_lines = []
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            parts.append("</ul>")
            in_ul = False
        if in_ol:
            parts.append("</ol>")
            in_ol = False

    def flush_paragraph():
        nonlocal paragraph_lines
        if paragraph_lines:
            merged_parts = []
            non_empty_lines = [line for line in paragraph_lines if line.strip()]
            for idx, line in enumerate(non_empty_lines):
                hard_break = line.endswith("  ") or line.endswith("\\")
                content = line[:-1] if line.endswith("\\") else line
                merged_parts.append(format_inline(content.strip()))
                if idx < len(non_empty_lines) - 1:
                    merged_parts.append("<br />" if hard_break else " ")
            merged = "".join(merged_parts)
            if merged:
                parts.append(f"<p>{merged}</p>")
        paragraph_lines = []

    for raw_line in escaped.split("\n"):
        line = raw_line
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            close_lists()
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        unordered = re.match(r"^[-*+]\s+(.*)$", stripped)
        ordered = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        code_block = re.fullmatch(r"@@CODEBLOCK(\d+)@@", stripped)

        if code_block:
            flush_paragraph()
            close_lists()
            parts.append(stripped)
        elif heading:
            flush_paragraph()
            close_lists()
            level = len(heading.group(1))
            parts.append(f"<h{level}>{format_inline(heading.group(2))}</h{level}>")
        elif unordered:
            flush_paragraph()
            if in_ol:
                parts.append("</ol>")
                in_ol = False
            if not in_ul:
                parts.append("<ul>")
                in_ul = True
            parts.append(f"<li>{format_inline(unordered.group(1))}</li>")
        elif ordered:
            flush_paragraph()
            if in_ul:
                parts.append("</ul>")
                in_ul = False
            if not in_ol:
                parts.append(f'<ol start="{ordered.group(1)}">')
                in_ol = True
            parts.append(f"<li>{format_inline(ordered.group(2))}</li>")
        else:
            close_lists()
            paragraph_lines.append(line)

    flush_paragraph()
    close_lists()
    rendered = "\n".join(parts)
    for idx, block in enumerate(code_blocks):
        rendered = rendered.replace(f"@@CODEBLOCK{idx}@@", block)
    return rendered


def build_demo_payload(prompt, generated_answer, demo_trace, nfe, token_labels):
    generated_token_count = len(demo_trace["generated_token_ids"])
    tpf = generated_token_count / nfe if nfe else 0.0
    sampler = demo_trace.get("sampler", "tau")
    return {
        "sampler": sampler,
        "title": "Fast-dLLM v2 Decoding Demo" if sampler == "fast-v2" else "SC-dLLM Tau Decoding Demo",
        "prompt": prompt,
        "generated_answer": generated_answer,
        "nfe": nfe,
        "tpf": tpf,
        "prompt_length": demo_trace["prompt_length"],
        "block_length": demo_trace["block_length"],
        "threshold": demo_trace["threshold"],
        "frames": demo_trace["frames"],
        "blocks": demo_trace["blocks"],
        "token_labels": token_labels,
        "mask_id": demo_trace["mask_id"],
        "eos_id": demo_trace["eos_id"],
        "generated_token_ids": demo_trace["generated_token_ids"],
        "generated_html": markdown_to_html(generated_answer),
    }


def render_html(payload):
    payload_json = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SC-dLLM Tau Decoding Demo</title>
  <style>
    :root {{
      --bg: #f5efe5;
      --bg-soft: #f9f5ee;
      --panel: rgba(255, 252, 247, 0.82);
      --ink: #1d1b18;
      --muted: #6d665d;
      --line: rgba(68, 55, 39, 0.12);
      --accent: #b85c38;
      --accent-2: #0f766e;
      --prompt: #d9e6f2;
      --active-token: #d7efe7;
      --active-mask: #f8e3b3;
      --decoded: #ffd7c2;
      --stable: #dde8ff;
      --shadow: 0 24px 60px rgba(102, 73, 31, 0.12);
      --radius: 22px;
    }}

    .fast-v2 {{
      --active-token: #e8e8e8;
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(184, 92, 56, 0.10), transparent 28%),
        radial-gradient(circle at top right, rgba(15, 118, 110, 0.10), transparent 24%),
        linear-gradient(180deg, #fcf8f2 0%, var(--bg) 100%);
    }}

    .page {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 28px 20px 40px;
    }}

    .hero {{
      display: grid;
      grid-template-columns: 1.35fr 0.95fr;
      gap: 20px;
      margin-bottom: 20px;
    }}

    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(10px);
    }}

    .hero-main {{
      padding: 24px 26px;
      position: relative;
      overflow: hidden;
    }}

    .hero-main::after {{
      content: "";
      position: absolute;
      inset: auto -10% -45% auto;
      width: 280px;
      height: 280px;
      border-radius: 999px;
      background: radial-gradient(circle, rgba(184, 92, 56, 0.12), transparent 68%);
      pointer-events: none;
    }}

    .eyebrow {{
      margin: 0 0 8px;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      font-size: 12px;
      color: var(--accent);
      font-weight: 700;
    }}

    h1 {{
      margin: 0;
      font-size: clamp(32px, 5vw, 56px);
      line-height: 0.95;
      letter-spacing: -0.03em;
    }}

    .hero-copy {{
      margin-top: 14px;
      max-width: 60ch;
      color: var(--muted);
      font-size: 16px;
      line-height: 1.6;
    }}

    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      padding: 20px;
    }}

    .metric {{
      padding: 18px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.64);
      border: 1px solid var(--line);
    }}

    .metric-label {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 8px;
    }}

    .metric-value {{
      font-size: 28px;
      line-height: 1;
      font-weight: 700;
    }}

    .metric-sub {{
      margin-top: 8px;
      font-size: 13px;
      color: var(--muted);
    }}

    .content {{
      max-width: calc(__STAGE_WIDTH__px + 42px);
      margin: 0 auto;
    }}

    .workspace {{
      padding: 20px;
    }}

    .prompt-section {{
      margin-bottom: 20px;
    }}

    .section-title {{
      margin: 0 0 12px;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--muted);
    }}

    .prompt-box,
    .answer-box {{
      padding: 16px 18px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.7);
      line-height: 1.6;
      white-space: pre-wrap;
      word-break: break-word;
      color: #2b2621;
    }}

    .answer-box {{
      width: 100%;
      height: 100%;
      min-height: 0;
      font-size: __FINAL_MARKDOWN_BASE_FONT_SIZE__px;
      line-height: 1.08;
      padding: 10px 12px;
      overflow: auto;
    }}

    .answer-box h1,
    .answer-box h2,
    .answer-box h3,
    .answer-box h4 {{
      margin: 0;
      line-height: 1.02;
      font-size: 1em;
      font-weight: 700;
    }}

    .answer-box p,
    .answer-box ul,
    .answer-box ol,
    .answer-box pre {{
      margin: 0;
    }}

    .answer-box ul,
    .answer-box ol {{
      padding-left: 0.95em;
    }}

    .answer-box li {{
      margin: 0;
    }}

    .answer-box code {{
      font-family: "SFMono-Regular", Menlo, Consolas, monospace;
      background: rgba(31, 92, 87, 0.08);
      padding: 0.03em 0.16em;
      border-radius: 4px;
    }}

    .answer-box pre {{
      overflow: hidden;
      padding: 4px 6px;
      border-radius: 6px;
      background: rgba(29, 27, 24, 0.06);
    }}

    .answer-box pre code {{
      background: transparent;
      padding: 0;
    }}

    .answer-box > * + * {{
      margin-top: 0 !important;
    }}

    .controls {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 16px;
    }}

    button {{
      border: 0;
      border-radius: 999px;
      padding: 10px 14px;
      background: #1f5c57;
      color: white;
      cursor: pointer;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}

    button.secondary {{
      background: rgba(31, 92, 87, 0.12);
      color: #1f5c57;
    }}

    input[type="range"] {{
      width: 100%;
      accent-color: var(--accent);
    }}

    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      background: rgba(184, 92, 56, 0.12);
      color: var(--accent);
    }}

    .token-section {{
      margin-top: 14px;
      width: 100%;
    }}

    .token-section h3 {{
      margin: 0 0 10px;
      font-size: 16px;
    }}

    #step-preview {{
      margin: 0 0 10px;
      font: inherit;
      font-size: 14px;
    }}

    .stage-box {{
      width: 100%;
      min-height: __STAGE_MIN_HEIGHT__px;
      max-width: __STAGE_WIDTH__px;
      margin: 0 auto;
      padding: 10px;
      border-radius: 22px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.6);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45);
      overflow: visible;
      display: block;
    }}

    .stage-box.final-stage {{
      height: __STAGE_FINAL_HEIGHT_VH__vh;
      max-height: __STAGE_FINAL_MAX_HEIGHT__px;
      overflow: hidden;
    }}

    .token-grid {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: flex-start;
      align-content: flex-start;
      width: 100%;
      height: auto;
      min-height: __TOKEN_GRID_MIN_HEIGHT__px;
      overflow: visible;
    }}

    .token {{
      position: relative;
      min-width: 38px;
      max-width: 96px;
      padding: 6px 7px 5px;
      border-radius: 12px;
      border: 1px solid rgba(53, 44, 33, 0.12);
      background: rgba(255, 255, 255, 0.88);
      overflow: hidden;
      box-shadow: 0 6px 14px rgba(61, 48, 31, 0.05);
    }}

    .token::before {{
      content: "";
      position: absolute;
      left: 0;
      top: 0;
      bottom: 0;
      width: calc(var(--conf, 0) * 100%);
      background: linear-gradient(90deg, rgba(184, 92, 56, 0.14), rgba(15, 118, 110, 0.20));
      pointer-events: none;
    }}

    .token.prompt {{ background: var(--prompt); }}
    .token.mask {{ background: var(--active-mask); }}
    .token.token-index {{ background: var(--stable); }}
    .token.decoded {{ background: var(--decoded); }}
    .token.refreshed {{ background: var(--active-token); }}
    .token.committed {{ background: rgba(255, 255, 255, 0.96); }}
    .token.current-block {{
      outline: 2px solid rgba(109, 74, 162, 0.18);
      outline-offset: 1px;
    }}

    .token.revised,
    .swatch.revised {{
      border-color: var(--accent-2);
      box-shadow: inset 0 0 0 1px var(--accent-2);
    }}

    .fast-v2 .token.decoded,
    .fast-v2 .token.token-index,
    .fast-v2 .token.committed,
    .fast-v2 .swatch.decoded {{
      background: #fff;
    }}

    .token.reset-to-mask .token-label {{
      font-weight: 700;
    }}

    .fast-v2 .workspace,
    .fast-v2 .stage-box,
    .fast-v2 .token {{
      box-shadow: none;
    }}

    .fast-v2 .token {{
      outline: none;
    }}

    .fast-v2 .token::before {{
      content: none;
    }}

    .token-label {{
      position: relative;
      z-index: 1;
      font-family: "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 10px;
      line-height: 1.15;
      word-break: break-word;
      white-space: pre-wrap;
    }}

    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 10px;
    }}

    .legend span {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
    }}

    .legend .fast-v2-legend,
    .fast-v2 .legend .tau-legend {{
      display: none;
    }}

    .fast-v2 .legend .fast-v2-legend {{
      display: inline-flex;
    }}

    .swatch {{
      width: 14px;
      height: 14px;
      border-radius: 999px;
      border: 1px solid rgba(0, 0, 0, 0.08);
    }}

    .token-caption {{
      margin: 0 0 6px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.5;
    }}

    .legend[hidden],
    .legend [hidden],
    .token-caption[hidden],
    .token-grid[hidden],
    .answer-box[hidden],
    .stage-placeholder[hidden] {{
      display: none !important;
    }}

    .stage-placeholder {{
      width: 100%;
      height: 100%;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px dashed var(--line);
      color: var(--muted);
      background: rgba(255, 255, 255, 0.58);
      font-size: 13px;
      display: flex;
      align-items: center;
      justify-content: center;
      text-align: center;
    }}

    @media (max-width: 1100px) {{
      .hero {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <section class="hero">
      <div class="panel hero-main">
        <p class="eyebrow">Diffusion Language Model</p>
        <h1 id="demo-title">SC-dLLM Tau Decoding</h1>
        <div class="hero-copy" id="demo-description">
          Read the token predictions at each continuous sampling step.
        </div>
      </div>
      <div class="panel summary-grid">
        <div class="metric">
          <div class="metric-label">TPF</div>
          <div class="metric-value" id="metric-frames"></div>
          <div class="metric-sub">Generated tokens / NFE</div>
        </div>
        <div class="metric">
          <div class="metric-label">NFE</div>
          <div class="metric-value" id="metric-nfe"></div>
          <div class="metric-sub">Forward passes</div>
        </div>
        <div class="metric">
          <div class="metric-label">Generated Tokens</div>
          <div class="metric-value" id="metric-gen"></div>
          <div class="metric-sub">Final visible answer length</div>
        </div>
        <div class="metric">
          <div class="metric-label">Threshold</div>
          <div class="metric-value" id="metric-threshold"></div>
          <div class="metric-sub">Token commit threshold</div>
        </div>
      </div>
    </section>

    <section class="content">
      <main class="panel workspace">
        <section class="prompt-section" aria-labelledby="prompt-title">
          <h2 class="section-title" id="prompt-title">Prompt</h2>
          <div class="prompt-box" id="prompt-box"></div>
        </section>

        <div class="controls">
          <button id="play-btn">Play</button>
          <button id="prev-btn" class="secondary">Prev</button>
          <button id="next-btn" class="secondary">Next</button>
          <span class="badge" id="convergence-badge">Running</span>
        </div>
        <input id="frame-slider" type="range" min="0" max="0" value="0" />

        <section class="token-section">
          <h3 id="stage-title">Progressive decoding</h3>
          <p class="token-caption" id="token-caption"></p>
          <pre class="prompt-box" id="step-preview" hidden></pre>
          <div class="legend">
            <span><i class="swatch" style="background: var(--active-mask);"></i>Mask</span>
            <span><i class="swatch" style="background: var(--active-token);"></i>Top-1 candidate</span>
            <span class="fast-v2-legend"><i class="swatch decoded"></i>Decoded</span>
            <span class="tau-legend"><i class="swatch revised"></i>Changed from previous step</span>
            <span class="tau-legend"><i class="swatch" style="background: var(--decoded);"></i>Committed this step</span>
            <span class="tau-legend"><i class="swatch" style="background: var(--stable);"></i>Earlier commit</span>
            <span class="tau-legend"><i class="swatch" style="background: rgba(255, 255, 255, 0.96);"></i>Committed previous block</span>
          </div>
          <div class="stage-box">
            <div class="token-grid" id="tokens-step"></div>
            <div class="answer-box" id="answer-box" hidden></div>
            <div class="stage-placeholder" id="stage-placeholder" hidden></div>
          </div>
        </section>
      </main>
    </section>
  </div>

  <script>
    const DATA = __PAYLOAD_JSON__;
    const isFastV2 = DATA.sampler === "fast-v2";
    const slider = document.getElementById("frame-slider");
    const playBtn = document.getElementById("play-btn");
    const prevBtn = document.getElementById("prev-btn");
    const nextBtn = document.getElementById("next-btn");
    const promptBox = document.getElementById("prompt-box");
    const answerBox = document.getElementById("answer-box");
    const metricFrames = document.getElementById("metric-frames");
    const metricNfe = document.getElementById("metric-nfe");
    const metricGen = document.getElementById("metric-gen");
    const metricThreshold = document.getElementById("metric-threshold");
    const convergenceBadge = document.getElementById("convergence-badge");
    const stageTitle = document.getElementById("stage-title");
    const stepPreview = document.getElementById("step-preview");
    const stageBox = document.querySelector(".stage-box");
    const tokensStep = document.getElementById("tokens-step");
    const stagePlaceholder = document.getElementById("stage-placeholder");
    const tokenCaption = document.getElementById("token-caption");
    const legend = document.querySelector(".legend");

    let currentFrame = 0;
    let timer = null;

    function tokenLabel(tokenId) {{
      return DATA.token_labels[String(tokenId)] ?? String(tokenId);
    }}

    function buildTokenEl(tokenId, localIndex, frame, previousId) {{
      const el = document.createElement("div");
      const absolutePos = DATA.prompt_length + localIndex;
      const inCurrentBlock =
        absolutePos >= frame.current_block_absolute_start && absolutePos < frame.block_end;
      const blockLocalIndex = inCurrentBlock ? absolutePos - frame.current_block_absolute_start : -1;
      const t = frame.bridge_times[blockLocalIndex] ?? null;
      const top1Conf = frame.top1_confidence[blockLocalIndex] ?? null;
      const candidate = top1Conf !== null && tokenId !== DATA.mask_id;
      const reset = frame.reset_absolute_positions?.includes(absolutePos);
      const revised = !isFastV2 && candidate && previousId !== undefined &&
        previousId !== DATA.mask_id && previousId !== tokenId;

      let cls = [];
      if (inCurrentBlock) {{
        cls.push("current-block");
        if (frame.decoded_absolute_positions.includes(absolutePos)) cls.push("decoded");
        else if (candidate) cls.push("refreshed");
        else if (tokenId === DATA.mask_id) cls.push("mask");
        else cls.push("token-index");
      }} else {{
        cls.push("committed");
      }}
      if (revised) cls.push("revised");
      if (reset) cls.push("reset-to-mask");

      el.className = `token ${cls.join(" ")}`.trim();
      el.style.setProperty("--conf", top1Conf ?? 0);
      el.title = `abs pos: ${absolutePos}\\nid: ${tokenId}`;
      if (t !== null) el.title += `\\nbridge t: ${t.toFixed(6)}`;
      if (top1Conf !== null) el.title += `\\ntop-1 confidence: ${top1Conf.toFixed(3)}`;
      if (revised) el.title += `\\nprevious candidate: ${tokenLabel(previousId)}`;
      if (reset) el.title += `\\ndiscarded candidate: ${tokenLabel(previousId)}`;

      const label = document.createElement("div");
      label.className = "token-label";
      label.textContent = tokenLabel(tokenId);
      el.append(label);
      return el;
    }}

    function renderTokenRow(container, frame, previousIds) {{
      container.innerHTML = "";
      frame.visible_generated_ids.forEach((tokenId, idx) => {{
        container.appendChild(buildTokenEl(tokenId, idx, frame, previousIds[idx]));
      }});
    }}

    function fitFinalMarkdown() {{
      if (answerBox.hidden) return;

      let fontSize = __FINAL_MARKDOWN_BASE_FONT_SIZE__;
      let lineHeight = 1.08;
      let guard = 0;

      answerBox.style.fontSize = `${fontSize}px`;
      answerBox.style.lineHeight = String(lineHeight);

      while (answerBox.scrollHeight > answerBox.clientHeight && guard < 24) {{
        fontSize = Math.max(__FINAL_MARKDOWN_MIN_FONT_SIZE__, fontSize - 0.5);
        lineHeight = Math.max(0.95, lineHeight - 0.01);
        answerBox.style.fontSize = `${fontSize}px`;
        answerBox.style.lineHeight = String(lineHeight);
        guard += 1;
      }}
    }}

    function renderFrame(frameIndex) {{
      currentFrame = frameIndex;
      const frame = DATA.frames[frameIndex];
      if (!frame) return;
      const isFinalFrame = frame.state_mode === "final";
      const isInitialFrame = frame.state_mode === "before_first_step";

      slider.value = String(frameIndex);
      stepPreview.hidden = isFinalFrame || isInitialFrame;
      stepPreview.textContent = frame.preview_text ?? "";

      if (isFinalFrame) {{
        convergenceBadge.textContent = frame.stop_reason === "eos" ? "EOS" : "Token budget";
        stageBox.classList.add("final-stage");
        stageTitle.textContent = "Final markdown response";
        tokensStep.hidden = true;
        tokensStep.innerHTML = "";
        stagePlaceholder.hidden = true;
        stagePlaceholder.textContent = "";
        answerBox.hidden = false;
        answerBox.innerHTML = DATA.generated_html;
        answerBox.style.fontSize = "";
        answerBox.style.lineHeight = "";
        tokenCaption.hidden = true;
        legend.hidden = true;
        requestAnimationFrame(fitFinalMarkdown);
      }} else {{
        stageBox.classList.remove("final-stage");
        stageTitle.textContent = frame.phase === "reset" ? "Reset to MASK" : "Progressive decoding";
        answerBox.hidden = true;
        answerBox.innerHTML = "";
        tokensStep.hidden = false;
        stagePlaceholder.hidden = true;
        const previousIds = DATA.frames[frameIndex - 1]?.visible_generated_ids ?? [];
        renderTokenRow(tokensStep, frame, previousIds);
        tokenCaption.hidden = false;
        legend.hidden = false;
        if (isInitialFrame) {{
          convergenceBadge.textContent = "Start";
          tokenCaption.textContent = "0 tokens committed";
        }} else {{
          const prefixLength = frame.current_block_absolute_start - DATA.prompt_length;
          const earlierCommits = frame.top1_confidence.filter((p, i) =>
            p === null && frame.visible_generated_ids[prefixLength + i] !== DATA.mask_id &&
            !frame.decoded_absolute_positions.includes(frame.current_block_absolute_start + i)).length;
          const newCommits = frame.decoded_absolute_positions.length;
          const committed = prefixLength + earlierCommits + newCommits;
          const stepLabel = frame.phase === "boundary" ? "Boundary token" : `Step ${frame.step_id}`;
          const status = `${committed} tokens committed (+${newCommits})`;
          convergenceBadge.textContent = `Block ${frame.block_id}/${DATA.blocks.length} · ${stepLabel}`;
          if (frame.phase === "boundary") {{
            tokenCaption.textContent = status;
          }} else {{
            let detail = "Top-1 predictions";
            if (frame.phase === "reset") {{
              detail = `${frame.reset_absolute_positions.length} returned to MASK`;
            }} else if (!isFastV2) {{
              const times = frame.bridge_times.filter(t => t !== null);
              const first = Math.min(...times).toFixed(6);
              const last = Math.max(...times).toFixed(6);
              const range = first === last ? first : `${first}–${last}`;
              detail = `bridge t = ${range}`;
            }}
            tokenCaption.textContent = `${status} · Sub-block ${frame.subblock_id} · ${detail}`;
          }}
        }}

        if (isInitialFrame && frame.visible_generated_ids.length === 0) {{
          tokensStep.hidden = true;
          stagePlaceholder.hidden = false;
          stagePlaceholder.textContent = "No generated tokens yet.";
        }}
      }}
    }}

    function stopPlayback() {{
      if (timer !== null) {{
        clearInterval(timer);
        timer = null;
      }}
      playBtn.textContent = "Play";
    }}

    function togglePlayback() {{
      if (timer !== null) {{
        stopPlayback();
        return;
      }}
      playBtn.textContent = "Pause";
      timer = setInterval(() => {{
        if (currentFrame >= DATA.frames.length - 1) {{
          stopPlayback();
          return;
        }}
        renderFrame(currentFrame + 1);
      }}, __PLAYBACK_INTERVAL_MS__);
    }}

    if (isFastV2) {{
      document.body.classList.add("fast-v2");
      document.title = DATA.title;
      document.getElementById("demo-title").textContent = "Fast-dLLM v2 Decoding";
      document.getElementById("demo-description").textContent = "Read top-1 candidates and see rejected slots return to MASK.";
    }}
    metricFrames.textContent = Number(DATA.tpf).toFixed(2);
    metricNfe.textContent = String(DATA.nfe);
    metricGen.textContent = String(DATA.generated_token_ids.length);
    metricThreshold.textContent = Number(DATA.threshold).toFixed(2);
    promptBox.textContent = DATA.prompt;
    slider.max = String(Math.max(DATA.frames.length - 1, 0));

    renderFrame(0);

    slider.addEventListener("input", (event) => {{
      stopPlayback();
      renderFrame(Number(event.target.value));
    }});
    playBtn.addEventListener("click", togglePlayback);
    prevBtn.addEventListener("click", () => {{
      stopPlayback();
      renderFrame(Math.max(0, currentFrame - 1));
    }});
    nextBtn.addEventListener("click", () => {{
      stopPlayback();
      renderFrame(Math.min(DATA.frames.length - 1, currentFrame + 1));
    }});
    window.addEventListener("resize", () => {{
      if (!answerBox.hidden) {{
        fitFinalMarkdown();
      }}
    }});
  </script>
</body>
</html>
"""
    html = html.replace("{{", "{").replace("}}", "}")
    html = html.replace("__STAGE_WIDTH__", str(STAGE_WIDTH))
    html = html.replace("__STAGE_MIN_HEIGHT__", str(STAGE_MIN_HEIGHT))
    html = html.replace("__STAGE_FINAL_HEIGHT_VH__", str(STAGE_FINAL_HEIGHT_VH))
    html = html.replace("__STAGE_FINAL_MAX_HEIGHT__", str(STAGE_FINAL_MAX_HEIGHT))
    html = html.replace("__TOKEN_GRID_MIN_HEIGHT__", str(TOKEN_GRID_MIN_HEIGHT))
    html = html.replace(
        "__FINAL_MARKDOWN_BASE_FONT_SIZE__", str(FINAL_MARKDOWN_BASE_FONT_SIZE)
    )
    html = html.replace(
        "__FINAL_MARKDOWN_MIN_FONT_SIZE__", str(FINAL_MARKDOWN_MIN_FONT_SIZE)
    )
    html = html.replace("__PLAYBACK_INTERVAL_MS__", str(PLAYBACK_INTERVAL_MS))
    return html.replace("__PAYLOAD_JSON__", payload_json)


def main():
    args = parse_args()
    prompt = load_prompt(args)

    default_tokenizer = str(args.checkpoint) if args.checkpoint.is_dir() else "Efficient-Large-Model/Fast_dLLM_v2_7B"
    tokenizer = load_sc_dllm_tokenizer(args.tokenizer or default_tokenizer, mask_token=args.mask_token)
    input_ids = tokenize_prompt(tokenizer, prompt, raw_prompt=args.raw_prompt)
    model = load_sc_dllm_for_inference(args.checkpoint, device=args.device, qwen=args.qwen)
    mask_id = resolve_mask_id(model=model, tokenizer=tokenizer, mask_token=args.mask_token)
    eos_id = resolve_eos_id(model=model, tokenizer=tokenizer)
    block_length = int(getattr(model.config, "bd_size", 32))
    subblock_size = int(getattr(model.config, "subblock_size", 8))
    result = generate_sc_dllm(
        model, input_ids, threshold=args.threshold, seed=args.seed,
        max_new_tokens=args.gen_length, trace=True, trace_max_blocks=None, trace_predictions=True,
        mask_id=mask_id, eos_id=eos_id, block_size=block_length, subblock_size=subblock_size,
    )
    nfe = result["counts"]["total"]
    demo_trace = enrich_demo_trace_for_render(
        tokenizer, input_ids.shape[1], result, args.threshold,
        mask_id=mask_id, eos_id=eos_id, block_length=block_length, subblock_size=subblock_size,
    )
    default_output = Path("outputs/sc-dllm-demo.html")
    generated_answer = tokenizer.decode(
        demo_trace["generated_token_ids"],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    token_labels = collect_token_labels(tokenizer, demo_trace)
    payload = build_demo_payload(
        prompt=prompt,
        generated_answer=generated_answer,
        demo_trace=demo_trace,
        nfe=nfe,
        token_labels=token_labels,
    )

    output_path = (args.output or default_output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html(payload), encoding="utf-8")

    print(f"Saved demo to: {output_path}")
    print(f"Blocks: {len(demo_trace['blocks'])}")
    print(f"Denoising steps: {sum(block['steps'] for block in demo_trace['blocks'])}")
    print(f"NFE: {nfe}")
    print(f"Generated tokens: {len(demo_trace['generated_token_ids'])}")
    print(f"Stop reason: {demo_trace['frames'][-1]['stop_reason']}")


if __name__ == "__main__":
    main()
