"""Benchmark speculative decoding across Stock T=1 and Looped T=3+CD Gemma 4 arms."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import load

from eval_looped_gemma4 import AIME_PROMPT, GSM_COT_PROMPT, HUMANEVAL_PROMPT
from gemma4_assistant import Gemma4AssistantModel, load_gemma4_assistant
from looped_gemma4 import LoopedGemma4, LoopGemma4Config
from speculative_gemma4 import speculative_generate
from train_loop_gemma4 import _unwrap_template_ids


def _nonspec_greedy(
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
        return [], {"total_tokens": 0, "tok_per_s": 0.0, "wall_s": round(wall_s, 3)}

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


def _check_speculative_consistency(
    backbone: LoopedGemma4,
    prompt_ids: list[int],
    generated: list[int],
    *,
    num_passes: int,
    omega: float,
) -> tuple[float, float]:
    """Return ``(token_match_rate, max_logit_gap)`` vs uncached full M>1 forward pass."""
    if not generated:
        return 1.0, 0.0
    backbone.cfg.num_passes = int(num_passes)
    backbone.cfg.loop_cd_omega = float(omega)
    full = mx.array([prompt_ids + generated[:-1]], dtype=mx.int32)
    lg_full = backbone(full, num_passes=num_passes, deep_supervision=False)
    slice_lg = lg_full[0, len(prompt_ids) - 1 :, :]
    preds = [int(x) for x in mx.argmax(slice_lg, axis=-1).tolist()]
    matches = 0
    max_gap = 0.0
    for i, (pred_id, spec_id) in enumerate(zip(preds, generated)):
        if pred_id == spec_id:
            matches += 1
        else:
            gap = float((slice_lg[i, pred_id] - slice_lg[i, spec_id]).item())
            max_gap = max(max_gap, gap)
    return matches / len(generated), max_gap


def _build_bench_problems(eval_slice: dict[str, Any], tok: Any) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    for idx, row in enumerate(eval_slice["gsm8k_think"][:4]):
        p = GSM_COT_PROMPT.format(q=row["question"])
        problems.append({"id": f"gsm8k_think_{idx}", "prompt": p})
    for idx, row in enumerate(eval_slice["humaneval_plus"][:4]):
        p = HUMANEVAL_PROMPT.format(p=row["prompt"].rstrip())
        problems.append({"id": f"humaneval_plus_{idx}", "prompt": p})
    for idx, row in enumerate(eval_slice["aime_2024"][:2]):
        p = AIME_PROMPT.format(q=row["problem"])
        problems.append({"id": f"aime_2024_{idx}", "prompt": p})

    for item in problems:
        item["prompt_ids"] = _unwrap_template_ids(
            tok.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=True,
            )
        )
    return problems


def _run_spec_arm(
    arm_name: str,
    backbone: LoopedGemma4,
    assistant: Gemma4AssistantModel,
    problems: list[dict[str, Any]],
    ref_tokens_by_id: dict[str, list[int]],
    ref_wall_by_id: dict[str, float],
    ref_tps_by_id: dict[str, float],
    *,
    num_passes: int,
    omega: float,
    num_draft: int,
    max_tokens: int,
    eos_ids: set[int],
) -> dict[str, Any]:
    mx.reset_peak_memory()
    rows: list[dict[str, Any]] = []
    tot_acc = 0
    tot_prop = 0
    tot_steps = 0
    tot_tok = 0
    pos_hits = [0] * num_draft
    match_rates: list[float] = []
    max_gaps: list[float] = []
    m1_ok = 0

    for item in problems:
        pid = item["id"]
        spec, st = speculative_generate(
            backbone,
            assistant,
            item["prompt_ids"],
            num_passes=num_passes,
            omega=omega,
            max_tokens=max_tokens,
            eos_ids=eos_ids,
            num_draft=num_draft,
        )
        match_rate, max_gap = _check_speculative_consistency(
            backbone, item["prompt_ids"], spec, num_passes=num_passes, omega=omega
        )
        m1_exact = spec == ref_tokens_by_id[pid]
        match_rates.append(match_rate)
        max_gaps.append(max_gap)
        m1_ok += int(m1_exact)

        tot_acc += int(st["accepted_drafts"])
        tot_prop += int(st["proposed_drafts"])
        tot_steps += int(st["target_steps"])
        tot_tok += int(st["total_tokens"])
        for j, r in enumerate(st["per_pos_accept"]):
            # Recover per-position rates cleanly for summary averaging below.
            pos_hits[j] += float(r)

        speedup_tok = st["tok_per_s"] / max(1e-6, ref_tps_by_id[pid])
        speedup_wall = ref_wall_by_id[pid] / max(1e-6, st["wall_s"])
        rec = {
            "id": pid,
            "total_tokens": st["total_tokens"],
            "target_steps": st["target_steps"],
            "accepted_drafts": st["accepted_drafts"],
            "proposed_drafts": st["proposed_drafts"],
            "mean_accepted_per_step": st["mean_accepted_per_step"],
            "accept_rate": st["accept_rate"],
            "per_pos_accept": st["per_pos_accept"],
            "tok_per_s": st["tok_per_s"],
            "wall_s": st["wall_s"],
            "speedup_tok_per_s": round(speedup_tok, 3),
            "speedup_wall": round(speedup_wall, 3),
            "full_match_rate": round(match_rate, 4),
            "max_logit_gap": round(max_gap, 4),
            "m1_exact": m1_exact,
        }
        rows.append(rec)
        print(
            f"  [{arm_name}] {pid}: tok={st['total_tokens']} acc={st['mean_accepted_per_step']:.3f} "
            f"rate={st['accept_rate']:.3f} tps={st['tok_per_s']:.1f} ({speedup_tok:.2f}x) "
            f"match={match_rate:.3f} gap={max_gap:.3f} M1={m1_exact}"
        )

    n = len(problems)
    mean_acc_step = tot_acc / max(1, tot_steps)
    accept_rate = tot_acc / max(1, tot_prop)
    mean_tps = sum(r["tok_per_s"] for r in rows) / max(1, n)
    mean_wall = sum(r["wall_s"] for r in rows) / max(1, n)
    mean_ref_tps = sum(ref_tps_by_id[p["id"]] for p in problems) / max(1, n)
    mean_ref_wall = sum(ref_wall_by_id[p["id"]] for p in problems) / max(1, n)
    peak_gb = mx.get_peak_memory() / (1024**3)
    return {
        "arm": arm_name,
        "num_passes": num_passes,
        "omega": omega,
        "num_draft": num_draft,
        "n_problems": n,
        "total_tokens": tot_tok,
        "mean_accepted_per_step": round(mean_acc_step, 3),
        "accept_rate": round(accept_rate, 4),
        "per_pos_accept": [round(pos_hits[j] / max(1, n), 4) for j in range(num_draft)],
        "mean_tok_per_s": round(mean_tps, 2),
        "mean_wall_s": round(mean_wall, 3),
        "speedup_vs_nonspec_tps": round(mean_tps / max(1e-6, mean_ref_tps), 3),
        "speedup_vs_nonspec_wall": round(mean_ref_wall / max(1e-6, mean_wall), 3),
        "mean_full_match_rate": round(sum(match_rates) / max(1, n), 4),
        "max_logit_gap": round(max(max_gaps, default=0.0), 4),
        "m1_exact": f"{m1_ok}/{n}",
        "peak_gb": round(peak_gb, 3),
        "problems": rows,
    }


def _run_nonspec_arm(
    arm_name: str,
    backbone: LoopedGemma4,
    problems: list[dict[str, Any]],
    *,
    num_passes: int,
    omega: float,
    max_tokens: int,
    eos_ids: set[int],
) -> tuple[dict[str, Any], dict[str, list[int]], dict[str, float], dict[str, float]]:
    mx.reset_peak_memory()
    rows: list[dict[str, Any]] = []
    tokens_by_id: dict[str, list[int]] = {}
    wall_by_id: dict[str, float] = {}
    tps_by_id: dict[str, float] = {}

    for item in problems:
        pid = item["id"]
        out, st = _nonspec_greedy(
            backbone,
            item["prompt_ids"],
            num_passes=num_passes,
            omega=omega,
            max_tokens=max_tokens,
            eos_ids=eos_ids,
        )
        tokens_by_id[pid] = out
        wall_by_id[pid] = float(st["wall_s"])
        tps_by_id[pid] = float(st["tok_per_s"])
        rows.append({"id": pid, **st})
        print(f"  [{arm_name}] {pid}: tok={st['total_tokens']} tps={st['tok_per_s']:.1f} wall={st['wall_s']:.2f}s")

    n = len(problems)
    summary = {
        "arm": arm_name,
        "num_passes": num_passes,
        "omega": omega,
        "n_problems": n,
        "total_tokens": sum(r["total_tokens"] for r in rows),
        "mean_tok_per_s": round(sum(r["tok_per_s"] for r in rows) / max(1, n), 2),
        "mean_wall_s": round(sum(r["wall_s"] for r in rows) / max(1, n), 3),
        "peak_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "problems": rows,
    }
    return summary, tokens_by_id, wall_by_id, tps_by_id


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark speculative decoding on Stock and Looped Gemma 4.")
    ap.add_argument("--model", default="mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    ap.add_argument("--ckpt", default="runs/pilot_gemma4_v1/ckpt_400.safetensors")
    ap.add_argument("--stock-assistant", default="google/gemma-4-26B-A4B-it-assistant")
    ap.add_argument("--calib-assistant", default="runs/pilot_gemma4_v1/assistant_calibrated_v2")
    ap.add_argument("--eval-slice", default="data/eval_slice.json")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--out", default="runs/eval_pilot_v1/speculative_bench.json")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    meta = json.loads(ckpt_path.with_suffix(".json").read_text())
    cfg = LoopGemma4Config.from_metadata(
        meta, num_passes=3, loop_cd_omega=args.omega, loop_cd_thinking=True
    )
    base, tok = load(args.model)
    base.eval()
    backbone = LoopedGemma4(base, cfg)
    backbone.load_adapters(ckpt_path, strict=True)
    backbone.eval()

    eos_ids = set(tok.eos_token_ids or [tok.eos_token_id])
    eval_slice = json.loads(Path(args.eval_slice).read_text())
    problems = _build_bench_problems(eval_slice, tok)

    stock_asst, _ = load_gemma4_assistant(args.stock_assistant)
    calib_asst, _ = load_gemma4_assistant(args.calib_assistant)

    results: dict[str, Any] = {"max_tokens": args.max_tokens, "arms": {}}

    print("1/5 Running T1_base (non-speculative) ...")
    t1_sum, t1_toks, t1_wall, t1_tps = _run_nonspec_arm(
        "T1_base", backbone, problems, num_passes=1, omega=0.0, max_tokens=args.max_tokens, eos_ids=eos_ids
    )
    results["arms"]["T1_base"] = t1_sum

    print("2/5 Running T1_base_stock_asst (K=4) ...")
    t1_spec = _run_spec_arm(
        "T1_base_stock_asst",
        backbone,
        stock_asst,
        problems,
        t1_toks,
        t1_wall,
        t1_tps,
        num_passes=1,
        omega=0.0,
        num_draft=4,
        max_tokens=args.max_tokens,
        eos_ids=eos_ids,
    )
    results["arms"]["T1_base_stock_asst"] = t1_spec

    print("3/5 Running T3_loopcd (non-speculative) ...")
    t3_sum, t3_toks, t3_wall, t3_tps = _run_nonspec_arm(
        "T3_loopcd",
        backbone,
        problems,
        num_passes=3,
        omega=args.omega,
        max_tokens=args.max_tokens,
        eos_ids=eos_ids,
    )
    results["arms"]["T3_loopcd"] = t3_sum

    print("4/5 Running T3_loopcd_stock_asst (K=4) ...")
    t3_stock = _run_spec_arm(
        "T3_loopcd_stock_asst",
        backbone,
        stock_asst,
        problems,
        t3_toks,
        t3_wall,
        t3_tps,
        num_passes=3,
        omega=args.omega,
        num_draft=4,
        max_tokens=args.max_tokens,
        eos_ids=eos_ids,
    )
    results["arms"]["T3_loopcd_stock_asst"] = t3_stock

    print("5/5 Running T3_loopcd_calib_asst (K=4) ...")
    t3_calib = _run_spec_arm(
        "T3_loopcd_calib_asst",
        backbone,
        calib_asst,
        problems,
        t3_toks,
        t3_wall,
        t3_tps,
        num_passes=3,
        omega=args.omega,
        num_draft=4,
        max_tokens=args.max_tokens,
        eos_ids=eos_ids,
    )
    results["arms"]["T3_loopcd_calib_asst"] = t3_calib

    best_label, best_asst, best_acc = (
        ("calib", calib_asst, t3_calib["mean_accepted_per_step"])
        if t3_calib["mean_accepted_per_step"] >= t3_stock["mean_accepted_per_step"]
        else ("stock", stock_asst, t3_stock["mean_accepted_per_step"])
    )
    if best_acc >= 2.5:
        k5_name = f"T3_loopcd_{best_label}_asst_k5"
        print(f"Bonus arm: {k5_name} (K=5, winner of K=4) ...")
        t3_best_k5 = _run_spec_arm(
            k5_name,
            backbone,
            best_asst,
            problems,
            t3_toks,
            t3_wall,
            t3_tps,
            num_passes=3,
            omega=args.omega,
            num_draft=5,
            max_tokens=args.max_tokens,
            eos_ids=eos_ids,
        )
        results["arms"][k5_name] = t3_best_k5

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved speculative benchmark -> {out_path}")

    # Assert speculative consistency across every speculative arm.
    for arm_name, arm_res in results["arms"].items():
        if "problems" not in arm_res or "mean_full_match_rate" not in arm_res:
            continue
        for row in arm_res["problems"]:
            if row["full_match_rate"] < 0.90 or row["max_logit_gap"] > 2.5:
                print(
                    f"ERROR: {arm_name} {row['id']} failed consistency "
                    f"(match={row['full_match_rate']}, gap={row['max_logit_gap']})",
                    file=sys.stderr,
                )
                sys.exit(1)


if __name__ == "__main__":
    main()
