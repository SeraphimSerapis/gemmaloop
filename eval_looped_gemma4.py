"""Phase 3 paired A/B evaluation for Looped Gemma 4 MoE.

Compares 4 arms on the exact same prompts using greedy single-stream decoding:
  1. T1_base   : num_passes=1, loop_cd_omega=0.0  (bit-exact Stock Gemma 4)
  2. T2_loop   : num_passes=2, loop_cd_omega=0.0
  3. T3_loop   : num_passes=3, loop_cd_omega=0.0
  4. T3_loopcd : num_passes=3, loop_cd_omega=0.15
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import load

from looped_gemma4 import LoopedGemma4, LoopGemma4Config
from train_loop_gemma4 import _detect_thinking_stop_token_id, _unwrap_template_ids

NUMBER_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
COT_ANSWER_RE = re.compile(r"^[ \t]*####[ \t]+([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*$", re.MULTILINE)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

GSM_DIRECT_PROMPT = (
    "Solve the math word problem. Reply with only the final number.\n\n"
    "Problem: {q}\nAnswer:"
)
GSM_COT_PROMPT = (
    "Solve the math word problem. Think step by step, then write the final "
    "answer as: #### <number>\n\nProblem: {q}\nAnswer:"
)
AIME_PROMPT = (
    "Solve this AIME math competition problem. Think carefully step by step, "
    "and put your final integer answer (0 to 999) inside \\boxed{{}}.\n\n{q}"
)
HUMANEVAL_PROMPT = (
    "Complete the following Python function. Return the complete function implementation "
    "inside a single ```python``` code block.\n\n```python\n{p}\n```"
)


def _canonical_number(text: str) -> str:
    whole, _, fraction = text.replace(",", "").lstrip("+-").partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    if fraction:
        whole += "." + fraction
    return "-" + whole if text.startswith("-") and whole != "0" else whole


def _split_gemma4_thinking(
    gen_ids: list[int], tok: Any, stop_tid: int | None, *, enable_thinking: bool
) -> tuple[int, str, bool]:
    """Return ``(think_tokens, answer_text, thinking_closed)``."""
    if not enable_thinking:
        raw = tok.decode(gen_ids, skip_special_tokens=True)
        if "<channel|>" in raw:
            _, _, ans = raw.rpartition("<channel|>")
            return 0, ans.strip(), True
        return 0, raw.strip(), True

    if stop_tid is not None and stop_tid in gen_ids:
        idx = gen_ids.index(stop_tid)
        think_tokens = idx + 1
        ans = tok.decode(gen_ids[idx + 1 :], skip_special_tokens=True).strip()
        return think_tokens, ans, True

    raw = tok.decode(gen_ids, skip_special_tokens=False)
    if "<channel|>" in raw:
        before, _, ans = raw.rpartition("<channel|>")
        est_think = max(1, int(len(gen_ids) * (len(before) / max(1, len(raw)))))
        clean_ans = ans.replace("<turn|>", "").replace("<eos>", "").strip()
        return est_think, clean_ans, True

    return len(gen_ids), "", False


def _grade_gsm8k(answer_text: str, gold_raw: str, *, direct: bool) -> tuple[bool, str | None, str]:
    gold = _canonical_number(gold_raw.split("####")[-1].strip())
    if not answer_text:
        return False, None, gold
    if direct:
        m = NUMBER_RE.search(answer_text.strip())
        pred = _canonical_number(m.group()) if m else None
        return pred == gold, pred, gold
    matches = COT_ANSWER_RE.findall(answer_text)
    if matches:
        pred = _canonical_number(matches[-1])
        return pred == gold, pred, gold
    boxed = BOXED_RE.findall(answer_text)
    if boxed:
        m = NUMBER_RE.search(boxed[-1])
        if m:
            pred = _canonical_number(m.group())
            return pred == gold, pred, gold
    nums = NUMBER_RE.findall(answer_text)
    pred = _canonical_number(nums[-1]) if nums else None
    return pred == gold, pred, gold


def _grade_aime(answer_text: str, gold_raw: str) -> tuple[bool, str | None, str]:
    gold = str(int(str(gold_raw).strip()))
    if not answer_text:
        return False, None, gold
    boxed = BOXED_RE.findall(answer_text)
    if boxed:
        m = re.findall(r"\d+", boxed[-1])
        if m:
            pred = str(int(m[-1]))
            return pred == gold, pred, gold
    cot = COT_ANSWER_RE.findall(answer_text)
    if cot:
        pred = str(int(float(cot[-1].replace(",", ""))))
        return pred == gold, pred, gold
    ints = re.findall(r"\b\d{1,3}\b", answer_text)
    pred = str(int(ints[-1])) if ints else None
    return pred == gold, pred, gold


def _grade_humaneval(item: dict, answer_text: str, timeout_s: float = 8.0) -> tuple[bool, str]:
    if not answer_text:
        return False, "empty_or_unclosed_thinking"
    blocks = CODE_BLOCK_RE.findall(answer_text)
    code = blocks[-1].strip() if blocks else answer_text.strip()
    if not code:
        return False, "no_code"
    ep = item["entry_point"]
    if f"def {ep}" in code:
        src = (
            "from typing import *\n"
            "import math, re, collections, heapq, bisect, itertools, functools\n"
            + item["prompt"]
            + "\n    pass\n\n"
            + code
            + "\n\n"
            + item["test"]
            + f"\ncheck({ep})\n"
        )
    else:
        src = item["prompt"] + code + "\n\n" + item["test"] + f"\ncheck({ep})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", src],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0, ("ok" if proc.returncode == 0 else proc.stderr[-200:])
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, str(exc)


def _generate_one(
    model: LoopedGemma4,
    tok: Any,
    prompt_text: str,
    *,
    num_passes: int,
    omega: float,
    max_tokens: int,
    enable_thinking: bool,
    eos_ids: set[int],
) -> tuple[list[int], str, float, float]:
    model.cfg.num_passes = num_passes
    model.cfg.loop_cd_omega = omega
    p_ids = _unwrap_template_ids(
        tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=enable_thinking,
        )
    )
    p_arr = mx.array([p_ids], dtype=mx.int32)
    cache = model.make_loop_cache(num_passes=num_passes)
    t0 = time.perf_counter()
    lg = model(p_arr, cache=cache, num_passes=num_passes, deep_supervision=False)
    mx.eval(lg)
    nxt = mx.argmax(lg[:, -1:], axis=-1)
    t_dec0 = time.perf_counter()
    gen: list[int] = []
    finish = "length"
    for _ in range(max_tokens):
        tid = int(nxt.item())
        if tid in eos_ids:
            finish = "stop"
            break
        gen.append(tid)
        lg = model(nxt, cache=cache, num_passes=num_passes, deep_supervision=False)
        nxt = mx.argmax(lg[:, -1:], axis=-1)
        mx.eval(nxt)
    total_s = time.perf_counter() - t0
    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    tok_s = len(gen) / dec_s
    del cache
    mx.clear_cache()
    return gen, finish, tok_s, total_s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval-slice", default="data/eval_slice.json")
    ap.add_argument("--out", default="runs/eval_pilot_v1")
    ap.add_argument("--aime-max-tokens", type=int, default=2048)
    ap.add_argument("--gsm-think-max-tokens", type=int, default=1024)
    ap.add_argument("--humaneval-max-tokens", type=int, default=1536)
    ap.add_argument("--gsm-direct-max-tokens", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_data = json.loads(Path(args.eval_slice).read_text())

    meta_p = Path(args.checkpoint).with_suffix(".json")
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    cfg = LoopGemma4Config.from_metadata(meta, num_passes=3, loop_cd_omega=0.0)

    base, tok = load(args.model)
    base.eval()
    model = LoopedGemma4(base, cfg)
    model.load_adapters(args.checkpoint, strict=True)
    model.eval()

    stop_tid = _detect_thinking_stop_token_id(tok)
    eos_ids = set(tok.eos_token_ids or [tok.eos_token_id])
    for extra in ("<turn|>", "<eos>"):
        if hasattr(tok, "convert_tokens_to_ids"):
            tid = tok.convert_tokens_to_ids(extra)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

    arms = [
        ("T1_base", 1, 0.0),
        ("T2_loop", 2, 0.0),
        ("T3_loop", 3, 0.0),
        ("T3_loopcd", 3, 0.15),
    ]
    benchmarks = [
        ("gsm8k_direct", slice_data["gsm8k_direct"], False, args.gsm_direct_max_tokens),
        ("gsm8k_think", slice_data["gsm8k_think"], True, args.gsm_think_max_tokens),
        ("humaneval_plus", slice_data["humaneval_plus"], True, args.humaneval_max_tokens),
        ("aime_2024", slice_data["aime_2024"], True, args.aime_max_tokens),
    ]

    all_rows: dict[str, list[dict]] = {}
    for arm_name, T, omega in arms:
        arm_path = out_dir / f"{arm_name}.jsonl"
        existing: dict[tuple[str, int], dict] = {}
        if arm_path.exists():
            for ln in arm_path.read_text().splitlines():
                if ln.strip():
                    row = json.loads(ln)
                    existing[(row["benchmark"], row["idx"])] = row

        arm_rows: list[dict] = []
        with arm_path.open("a", buffering=1) as fh:
            for bname, items, use_think, max_toks in benchmarks:
                for idx, item in enumerate(items):
                    key = (bname, idx)
                    if key in existing:
                        arm_rows.append(existing[key])
                        continue
                    if bname in ("gsm8k_direct", "gsm8k_think"):
                        p_txt = (GSM_DIRECT_PROMPT if bname == "gsm8k_direct" else GSM_COT_PROMPT).format(
                            q=item["question"].strip()
                        )
                    elif bname == "humaneval_plus":
                        p_txt = HUMANEVAL_PROMPT.format(p=item["prompt"].strip())
                    else:
                        p_txt = AIME_PROMPT.format(q=item["problem"].strip())

                    gen, finish, tok_s, wall_s = _generate_one(
                        model,
                        tok,
                        p_txt,
                        num_passes=T,
                        omega=omega,
                        max_tokens=max_toks,
                        enable_thinking=use_think,
                        eos_ids=eos_ids,
                    )
                    think_toks, ans_txt, closed = _split_gemma4_thinking(
                        gen, tok, stop_tid, enable_thinking=use_think
                    )
                    if bname == "gsm8k_direct":
                        ok, pred, gold = _grade_gsm8k(ans_txt, item["answer"], direct=True)
                    elif bname == "gsm8k_think":
                        ok, pred, gold = _grade_gsm8k(ans_txt, item["answer"], direct=False)
                    elif bname == "aime_2024":
                        ok, pred, gold = _grade_aime(ans_txt, item["answer"])
                    else:
                        ok, note = _grade_humaneval(item, ans_txt)
                        pred, gold = note, item["task_id"]

                    row = {
                        "arm": arm_name,
                        "T": T,
                        "omega": omega,
                        "benchmark": bname,
                        "idx": idx,
                        "ok": bool(ok),
                        "pred": pred,
                        "gold": gold,
                        "think_tokens": think_toks,
                        "total_tokens": len(gen),
                        "finish": finish,
                        "thinking_closed": closed,
                        "tok_per_s": round(tok_s, 2),
                        "wall_s": round(wall_s, 2),
                    }
                    arm_rows.append(row)
                    fh.write(json.dumps(row) + "\n")
                    print(
                        f"[{arm_name:9s}] {bname:14s} #{idx:2d} ok={int(ok)} "
                        f"think={think_toks:4d} tot={len(gen):4d} {tok_s:5.1f}tok/s {wall_s:5.1f}s",
                        flush=True,
                    )
        all_rows[arm_name] = arm_rows

    # Aggregate summary with paired +W/-L vs T1_base
    base_ok = {(r["benchmark"], r["idx"]): r["ok"] for r in all_rows["T1_base"]}
    summary: dict[str, Any] = {}
    for arm_name, _, _ in arms:
        rows = all_rows[arm_name]
        by_b: dict[str, list[dict]] = {}
        for r in rows:
            by_b.setdefault(r["benchmark"], []).append(r)
        arm_sum: dict[str, Any] = {}
        hard_rows: list[dict] = []
        for bname in ("gsm8k_think", "humaneval_plus", "aime_2024", "gsm8k_direct"):
            brows = by_b.get(bname, [])
            if bname != "gsm8k_direct":
                hard_rows.extend(brows)
            n = len(brows)
            ok_n = sum(1 for r in brows if r["ok"])
            wins = sum(1 for r in brows if r["ok"] and not base_ok[(bname, r["idx"])])
            losses = sum(1 for r in brows if (not r["ok"]) and base_ok[(bname, r["idx"])])
            arm_sum[bname] = {
                "ok": ok_n,
                "n": n,
                "acc": round(ok_n / max(1, n), 4),
                "wins_vs_t1": wins,
                "losses_vs_t1": losses,
                "mean_think_tokens": round(sum(r["think_tokens"] for r in brows) / max(1, n), 1),
                "mean_total_tokens": round(sum(r["total_tokens"] for r in brows) / max(1, n), 1),
                "caps": sum(1 for r in brows if r["finish"] == "length"),
                "mean_tok_per_s": round(sum(r["tok_per_s"] for r in brows) / max(1, n), 2),
                "mean_wall_s": round(sum(r["wall_s"] for r in brows) / max(1, n), 2),
            }
        nh = len(hard_rows)
        ok_h = sum(1 for r in hard_rows if r["ok"])
        w_h = sum(1 for r in hard_rows if r["ok"] and not base_ok[(r["benchmark"], r["idx"])])
        l_h = sum(1 for r in hard_rows if (not r["ok"]) and base_ok[(r["benchmark"], r["idx"])])
        arm_sum["overall_30_hard"] = {
            "ok": ok_h,
            "n": nh,
            "acc": round(ok_h / max(1, nh), 4),
            "wins_vs_t1": w_h,
            "losses_vs_t1": l_h,
            "mean_think_tokens": round(sum(r["think_tokens"] for r in hard_rows) / max(1, nh), 1),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in hard_rows) / max(1, nh), 1),
            "caps": sum(1 for r in hard_rows if r["finish"] == "length"),
            "mean_tok_per_s": round(sum(r["tok_per_s"] for r in hard_rows) / max(1, nh), 2),
            "mean_wall_s": round(sum(r["wall_s"] for r in hard_rows) / max(1, nh), 2),
        }
        summary[arm_name] = arm_sum

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
