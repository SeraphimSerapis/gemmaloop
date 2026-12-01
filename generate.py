"""Run single-prompt or interactive inference with Looped Gemma 4 26B-A4B."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import load

from eval_looped_gemma4 import _split_gemma4_thinking
from gemma4_assistant import Gemma4AssistantModel, load_gemma4_assistant
from looped_gemma4 import LoopedGemma4, LoopGemma4Config
from speculative_gemma4 import speculative_generate
from train_loop_gemma4 import _detect_thinking_stop_token_id, _unwrap_template_ids


def _resolve_adapter(adapter: str, adapter_file: str) -> tuple[Path, Path]:
    """Resolve adapter ``.safetensors`` and sibling ``.json`` from a local path or HF repo ID."""
    local = Path(adapter)
    if local.is_file():
        meta = local.with_suffix(".json")
        if not meta.exists():
            raise FileNotFoundError(f"Missing adapter metadata JSON: {meta}")
        return local, meta
    if local.is_dir():
        sf = local / adapter_file
        if not sf.exists():
            raise FileNotFoundError(f"Missing {adapter_file} inside {local}")
        meta = sf.with_suffix(".json")
        if not meta.exists():
            raise FileNotFoundError(f"Missing adapter metadata JSON: {meta}")
        return sf, meta

    from huggingface_hub import hf_hub_download

    meta_name = Path(adapter_file).with_suffix(".json").name
    sf_path = Path(hf_hub_download(repo_id=adapter, filename=adapter_file))
    meta_path = Path(hf_hub_download(repo_id=adapter, filename=meta_name))
    return sf_path, meta_path


def _generate_nonspec(
    backbone: LoopedGemma4,
    prompt_ids: list[int],
    *,
    num_passes: int,
    omega: float,
    max_tokens: int,
    eos_ids: set[int],
) -> tuple[list[int], dict[str, Any]]:
    backbone.cfg.num_passes = int(num_passes)
    backbone.cfg.loop_cd_omega = float(omega)
    cache = backbone.make_loop_cache(num_passes=num_passes)
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    lg = backbone(p_arr, cache=cache, num_passes=num_passes, deep_supervision=False)
    nxt = mx.argmax(lg[:, -1:], axis=-1)
    mx.eval(nxt)
    first = int(nxt.item())
    if first in eos_ids or max_tokens <= 0:
        wall_s = time.perf_counter() - t0
        del cache
        mx.clear_cache()
        return [], {
            "total_tokens": 0,
            "tok_per_s": 0.0,
            "wall_s": round(wall_s, 3),
            "finish": "stop" if first in eos_ids else "length",
        }

    out = [first]
    t_dec0 = time.perf_counter()
    finish = "length"
    for _ in range(max_tokens - 1):
        lg = backbone(nxt, cache=cache, num_passes=num_passes, deep_supervision=False)
        nxt = mx.argmax(lg[:, -1:], axis=-1)
        mx.eval(nxt)
        tid = int(nxt.item())
        if tid in eos_ids:
            finish = "stop"
            break
        out.append(tid)

    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    wall_s = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    return out, {
        "total_tokens": len(out),
        "tok_per_s": round(len(out) / dec_s, 2),
        "wall_s": round(wall_s, 3),
        "finish": finish,
    }


def _run_once(
    backbone: LoopedGemma4,
    tok: Any,
    assistant: Gemma4AssistantModel | None,
    prompt: str,
    *,
    num_passes: int,
    omega: float,
    max_tokens: int,
    enable_thinking: bool,
    show_thinking: bool,
    num_draft: int,
    eos_ids: set[int],
    stop_tid: int | None,
) -> None:
    prompt_ids = _unwrap_template_ids(
        tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=enable_thinking,
        )
    )
    if assistant is not None:
        gen_ids, stats = speculative_generate(
            backbone,
            assistant,
            prompt_ids,
            num_passes=num_passes,
            omega=omega,
            max_tokens=max_tokens,
            eos_ids=eos_ids,
            num_draft=num_draft,
        )
    else:
        gen_ids, stats = _generate_nonspec(
            backbone,
            prompt_ids,
            num_passes=num_passes,
            omega=omega,
            max_tokens=max_tokens,
            eos_ids=eos_ids,
        )

    think_tokens, answer_text, _ = _split_gemma4_thinking(
        gen_ids, tok, stop_tid, enable_thinking=enable_thinking
    )
    if show_thinking and enable_thinking:
        print(tok.decode(gen_ids, skip_special_tokens=False))
    else:
        print(answer_text if answer_text else tok.decode(gen_ids, skip_special_tokens=True))

    extra = (
        f" | mean_acc={stats['mean_accepted_per_step']:.3f}"
        if "mean_accepted_per_step" in stats
        else ""
    )
    print(
        f"\n[stats] passes={num_passes} omega={omega} think_tokens={think_tokens} "
        f"total_tokens={stats['total_tokens']} tok_per_s={stats['tok_per_s']:.2f} "
        f"wall_s={stats['wall_s']:.2f}s{extra}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate with Looped Gemma 4 26B-A4B (MLX).")
    ap.add_argument("--model", default="mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    ap.add_argument("--adapter", default="runs/pilot_gemma4_v1/ckpt_400.safetensors")
    ap.add_argument("--adapter-file", default="ckpt_400.safetensors")
    ap.add_argument("--prompt", default=None, help="Single prompt; omit for interactive REPL.")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--speculative", action="store_true")
    ap.add_argument("--assistant", default="google/gemma-4-26B-A4B-it-assistant")
    ap.add_argument("--num-draft", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--show-thinking", action="store_true")
    args = ap.parse_args()

    sf_path, meta_path = _resolve_adapter(args.adapter, args.adapter_file)
    meta = json.loads(meta_path.read_text())
    enable_thinking = not args.no_thinking
    cfg = LoopGemma4Config.from_metadata(
        meta,
        num_passes=args.passes,
        loop_cd_omega=args.omega,
        loop_cd_thinking=enable_thinking,
    )

    base, tok = load(args.model)
    base.eval()
    backbone = LoopedGemma4(base, cfg)
    backbone.load_adapters(sf_path, strict=True)
    backbone.eval()

    assistant: Gemma4AssistantModel | None = None
    if args.speculative:
        assistant, _ = load_gemma4_assistant(args.assistant)

    eos_ids = set(tok.eos_token_ids or [tok.eos_token_id])
    stop_tid = _detect_thinking_stop_token_id(tok)

    if args.prompt is not None:
        _run_once(
            backbone,
            tok,
            assistant,
            args.prompt,
            num_passes=args.passes,
            omega=args.omega,
            max_tokens=args.max_tokens,
            enable_thinking=enable_thinking,
            show_thinking=args.show_thinking,
            num_draft=args.num_draft,
            eos_ids=eos_ids,
            stop_tid=stop_tid,
        )
        return

    print("Interactive Looped Gemma 4 session (Ctrl-D or empty line to quit).")
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            break
        if not line:
            break
        _run_once(
            backbone,
            tok,
            assistant,
            line,
            num_passes=args.passes,
            omega=args.omega,
            max_tokens=args.max_tokens,
            enable_thinking=enable_thinking,
            show_thinking=args.show_thinking,
            num_draft=args.num_draft,
            eos_ids=eos_ids,
            stop_tid=stop_tid,
        )


if __name__ == "__main__":
    main()
