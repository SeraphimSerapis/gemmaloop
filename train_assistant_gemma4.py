"""Calibrate ``Gemma4AssistantForCausalLM`` v2 (4-step unrolled, LoRA-only, balanced on-policy)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx import optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load

from gemma4_assistant import (
    Gemma4AssistantModel,
    attach_assistant_calibration_adapters,
    export_merged_assistant,
    load_gemma4_assistant,
)
from looped_gemma4 import LoopedGemma4, LoopGemma4Config
from speculative_gemma4 import speculative_generate
from train_loop_gemma4 import (
    _apply_template_safe,
    extract_topk_teacher,
    load_jsonl_or_parquet,
    lr_at,
)

STEP_WEIGHTS: tuple[float, ...] = (1.0, 0.7, 0.5, 0.35)


def _norm_text(s: str) -> str:
    return " ".join(str(s).split()).strip()


def _load_eval_prompts(eval_path: str | Path) -> set[str]:
    p = Path(eval_path)
    if not p.exists():
        return set()
    data = json.loads(p.read_text())
    prompts: set[str] = set()
    if isinstance(data, dict):
        for rows in data.values():
            if not isinstance(rows, list):
                continue
            for r in rows:
                for key in ("question", "prompt", "problem"):
                    if r.get(key):
                        prompts.add(_norm_text(r[key]))
    return prompts


def _is_no_wd_key(key: str) -> bool:
    return "norm" in key or "layer_scalar" in key


def _cast_trainable_to_fp32(assistant: Gemma4AssistantModel) -> None:
    """Keep frozen weights in BF16 while upgrading unfrozen small params to FP32."""
    trainable = dict(tree_flatten(assistant.trainable_parameters()))
    updates = [(k, v.astype(mx.float32)) for k, v in trainable.items() if v.dtype != mx.float32]
    if updates:
        assistant.update(tree_unflatten(updates))
        mx.eval(assistant.trainable_parameters())


def _build_assistant_optimizer_groups(
    assistant: Gemma4AssistantModel, lr: float, weight_decay: float = 0.05
):
    params = dict(tree_flatten(assistant.trainable_parameters()))
    nowd_keys = [k for k in params if _is_no_wd_key(k)]
    wd_keys = [k for k in params if not _is_no_wd_key(k)]
    groups = [
        ("nowd", nowd_keys, optim.AdamW(learning_rate=lr, weight_decay=0.0), lr),
        ("wd", wd_keys, optim.AdamW(learning_rate=lr, weight_decay=weight_decay), lr),
    ]
    for _, keys, opt, _ in groups:
        if keys:
            opt.init({k: params[k] for k in keys})
    return groups


def _target_task_quotas(count: int) -> dict[str, int]:
    """Allocate balanced quotas: 40% gsm8k_cot, 40% code_bugfix, 20% ret."""
    if count <= 0:
        return {"gsm8k_cot": 0, "code_bugfix": 0, "ret": 0}
    n_gsm = round(0.4 * count)
    n_code = round(0.4 * count)
    n_ret = max(0, count - n_gsm - n_code)
    return {"gsm8k_cot": n_gsm, "code_bugfix": n_code, "ret": n_ret}


def _ensure_balanced_on_policy_rollouts(
    backbone: LoopedGemma4,
    stock_assistant: Gemma4AssistantModel,
    tok: Any,
    train_items: list[dict[str, Any]],
    ret_items: list[dict[str, Any]],
    *,
    cache_path: Path,
    count: int,
    max_tokens: int = 384,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load or generate ``count`` balanced (gsm8k_cot / code_bugfix / ret) T3_loopcd rollouts."""
    rows: list[dict[str, Any]] = []
    if cache_path.exists():
        rows = load_jsonl_or_parquet(cache_path)
    quotas = _target_task_quotas(count)
    if len(rows) >= count:
        return rows[:count]

    have_counts: dict[str, int] = {"gsm8k_cot": 0, "code_bugfix": 0, "ret": 0}
    seen_prompts: set[str] = set()
    for r in rows:
        t = str(r.get("task", ""))
        if t in have_counts:
            have_counts[t] += 1
        if r.get("prompt"):
            seen_prompts.add(_norm_text(r["prompt"]))

    rng = random.Random(seed)
    pools: dict[str, list[dict[str, Any]]] = {
        "gsm8k_cot": [
            it
            for it in train_items
            if it.get("task") == "gsm8k_cot" and _norm_text(it.get("prompt", "")) not in seen_prompts
        ],
        "code_bugfix": [
            it
            for it in train_items
            if it.get("task") == "code_bugfix"
            and _norm_text(it.get("prompt", "")) not in seen_prompts
        ],
        "ret": [
            {**it, "task": "ret"}
            for it in ret_items
            if it.get("prompt") and _norm_text(it["prompt"]) not in seen_prompts
        ],
    }
    for pool in pools.values():
        rng.shuffle(pool)

    # Interleave task selection so partial runs remain balanced and deterministic.
    schedule: list[str] = []
    rem = {t: max(0, quotas[t] - have_counts[t]) for t in ("gsm8k_cot", "code_bugfix", "ret")}
    while sum(rem.values()) > 0:
        for t in ("gsm8k_cot", "code_bugfix", "ret"):
            if rem[t] > 0:
                schedule.append(t)
                rem[t] -= 1

    eos_ids = set(tok.eos_token_ids or [tok.eos_token_id])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    need = count - len(rows)
    print(f"Generating {need} balanced T3_loopcd rollouts ({quotas}) -> {cache_path} ...")
    t0 = time.perf_counter()
    pool_idx = {t: 0 for t in pools}

    with cache_path.open("a") as f:
        for task_name in schedule:
            pool = pools[task_name]
            while pool_idx[task_name] < len(pool):
                item = pool[pool_idx[task_name]]
                pool_idx[task_name] += 1
                p_norm = _norm_text(item["prompt"])
                if p_norm in seen_prompts:
                    continue
                p_ids = _apply_template_safe(
                    tok,
                    [{"role": "user", "content": item["prompt"]}],
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                if len(p_ids) > 384:
                    continue
                gen, stats = speculative_generate(
                    backbone,
                    stock_assistant,
                    p_ids,
                    num_passes=int(backbone.cfg.num_passes),
                    omega=float(backbone.cfg.loop_cd_omega),
                    max_tokens=max_tokens,
                    eos_ids=eos_ids,
                    num_draft=4,
                )
                if len(gen) < 16:
                    continue
                seen_prompts.add(p_norm)
                rec = {
                    "task": task_name,
                    "prompt": item["prompt"],
                    "prompt_ids": p_ids,
                    "full_ids": p_ids + gen,
                    "mean_acc_stock": stats["mean_accepted_per_step"],
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                rows.append(rec)
                if len(rows) % 10 == 0 or len(rows) == count:
                    print(
                        f"  on-policy {len(rows)}/{count} ({time.perf_counter() - t0:.1f}s) "
                        f"task={task_name} len={len(gen)} stock_acc={stats['mean_accepted_per_step']:.2f}"
                    )
                break

    if len(rows) < count:
        raise RuntimeError(f"Only generated {len(rows)}/{count} rollouts; check candidate pools.")
    return rows[:count]


def chunked_assistant_distill_loss(
    assistant: Gemma4AssistantModel,
    normed_h: mx.array,
    ref_idx: mx.array,
    ref_top_lp: mx.array,
    tgt_ids: mx.array,
    *,
    kl_weight: float = 0.8,
    ce_weight: float = 0.2,
    chunk_size: int = 64,
) -> mx.array:
    """Checkpointed chunked sparse-KL + argmax-CE over ``assistant.project_logits``."""
    B, W, _ = normed_h.shape
    if W <= 0:
        return mx.array(0.0, dtype=mx.float32)

    def _slice_loss(
        h_c: mx.array, idx_c: mx.array, lp_c: mx.array, tgt_c: mx.array
    ) -> mx.array:
        lg_c = assistant.project_logits(h_c)
        s_f32 = lg_c.astype(mx.float32)
        s_lse = mx.logsumexp(s_f32, axis=-1, keepdims=True)
        idx_stop = mx.stop_gradient(idx_c)
        lp_stop = mx.stop_gradient(lp_c)
        tgt_stop = mx.stop_gradient(tgt_c)

        s_top_lp = mx.take_along_axis(s_f32, idx_stop, axis=-1) - s_lse
        p_top = mx.exp(lp_stop)
        kl_top = mx.sum(p_top * (lp_stop - s_top_lp), axis=-1)
        p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
        s_prob_sum = mx.minimum(mx.sum(mx.exp(s_top_lp), axis=-1), 1.0 - 1e-7)
        q_tail = mx.maximum(1.0 - s_prob_sum, 1e-7)
        kl_tail = mx.maximum(p_tail * (mx.log(p_tail) - mx.log(q_tail)), 0.0)
        kl_val = kl_top + kl_tail

        tgt_logit = mx.take_along_axis(s_f32, tgt_stop[..., None], axis=-1)[..., 0]
        ce_val = s_lse[..., 0] - tgt_logit
        return mx.sum(kl_weight * kl_val + ce_weight * ce_val)

    ckpt_fn = mx.checkpoint(_slice_loss)
    total = mx.array(0.0, dtype=mx.float32)
    cs = max(16, int(chunk_size))
    pos = 0
    while pos < W:
        end = min(pos + cs, W)
        total = total + ckpt_fn(
            normed_h[:, pos:end, :],
            ref_idx[:, pos:end, :],
            ref_top_lp[:, pos:end, :],
            tgt_ids[:, pos:end],
        )
        pos = end
    return total / float(B * W)


def prepare_teacher_batch(
    backbone: LoopedGemma4,
    ids: mx.array,
    start: int,
    *,
    num_steps: int = 4,
    topk: int = 64,
) -> dict[str, Any]:
    """Run frozen looped backbone once outside ``value_and_grad`` for ``num_steps`` targets."""
    L = int(ids.shape[1])
    pad = num_steps + 1
    q_len = L - pad
    if q_len - start < 4:
        raise ValueError(
            f"Sequence too short for {num_steps}-step assistant distillation: L={L}, start={start}"
        )

    t_logits, t_hid, shared_kv = backbone(
        ids,
        num_passes=int(backbone.cfg.num_passes),
        deep_supervision=False,
        return_hidden=True,
        return_shared_kv=True,
    )

    embs = []
    idxs = []
    lps = []
    tgts = []
    for k in range(num_steps):
        emb_k = backbone.embed_tokens(ids[:, 1 + k : L - num_steps + k]) * backbone.embed_scale
        lg_k = t_logits[:, 1 + k + start : L - num_steps + k, :]
        idx_k, lp_k = extract_topk_teacher(lg_k, k=topk)
        tgt_k = mx.argmax(lg_k, axis=-1).astype(mx.int32)
        embs.append(mx.stop_gradient(emb_k))
        idxs.append(mx.stop_gradient(idx_k))
        lps.append(mx.stop_gradient(lp_k))
        tgts.append(mx.stop_gradient(tgt_k))

    hid_0 = mx.stop_gradient(t_hid[:, :q_len, :].astype(embs[0].dtype))
    skv_stop = {
        lt: (mx.stop_gradient(kv[0]), mx.stop_gradient(kv[1])) for lt, kv in shared_kv.items()
    }
    mx.eval(hid_0, *embs, *idxs, *lps, *tgts, *[x for kv in skv_stop.values() for x in kv])
    del t_logits, t_hid, shared_kv
    return {
        "hid_0": hid_0,
        "embs": embs,
        "shared_kv": skv_stop,
        "start": int(start),
        "q_len": int(q_len),
        "idxs": idxs,
        "lps": lps,
        "tgts": tgts,
    }


def _evaluate_val(
    assistant: Gemma4AssistantModel,
    val_batches: list[dict[str, Any]],
    *,
    window_size: int,
    step_weights: tuple[float, ...] = STEP_WEIGHTS,
    chunk_size: int = 64,
) -> tuple[float, list[float]]:
    """Compute held-out val loss and per-step top-1 agreement across ``len(step_weights)`` steps."""
    assistant.eval()
    k_steps = len(step_weights)
    w_sum = sum(step_weights)
    total_loss = 0.0
    hits = [0] * k_steps
    total_toks = 0

    for b in val_batches:
        skv = b["shared_kv"]
        masks = assistant.make_parallel_masks(
            b["q_len"],
            int(skv["full_attention"][0].shape[2]),
            int(skv["sliding_attention"][0].shape[2]),
            window_size,
            key_shift=0,
        )
        s = b["start"]
        cur_h = b["hid_0"]
        batch_loss = mx.array(0.0, dtype=mx.float32)

        for k in range(k_steps):
            emb_k = b["embs"][k]
            cur_inp = mx.concatenate([emb_k, cur_h.astype(emb_k.dtype)], axis=-1)
            cur_h, norm_k = assistant(cur_inp, skv, offset=1, masks=masks, return_normed=True)
            n_resp = norm_k[:, s:, :]
            l_k = chunked_assistant_distill_loss(
                assistant, n_resp, b["idxs"][k], b["lps"][k], b["tgts"][k], chunk_size=chunk_size
            )
            batch_loss = batch_loss + float(step_weights[k]) * l_k

            w = int(n_resp.shape[1])
            pos = 0
            c_k = 0
            while pos < w:
                end = min(pos + chunk_size, w)
                p_k = mx.argmax(assistant.project_logits(n_resp[:, pos:end, :]), axis=-1)
                h_k = (p_k == b["tgts"][k][:, pos:end]).sum()
                mx.eval(h_k)
                c_k += int(h_k.item())
                pos = end
            hits[k] += c_k
            if k == 0:
                total_toks += w

        batch_loss = batch_loss / float(w_sum)
        mx.eval(batch_loss)
        total_loss += float(batch_loss.item())

    assistant.train()
    n = max(1, len(val_batches))
    denom = max(1, total_toks)
    return total_loss / n, [h / denom for h in hits]


def _split_train_val(onpolicy_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reserve 4 gsm8k_cot + 4 code_bugfix balanced held-out validation items when available."""
    val_indices: set[int] = set()
    want = {"gsm8k_cot": 4, "code_bugfix": 4}
    got = {"gsm8k_cot": 0, "code_bugfix": 0}
    for idx, r in enumerate(onpolicy_rows):
        t = str(r.get("task", ""))
        if t in want and got[t] < want[t]:
            val_indices.add(idx)
            got[t] += 1
    if len(val_indices) < 2:
        n_val = min(4, max(1, len(onpolicy_rows) // 6))
        val_indices = set(range(len(onpolicy_rows) - n_val, len(onpolicy_rows)))
    val = [r for i, r in enumerate(onpolicy_rows) if i in val_indices]
    train = [r for i, r in enumerate(onpolicy_rows) if i not in val_indices]
    return train, val


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate Gemma 4 assistant v2 on LoopedGemma4.")
    ap.add_argument("--model", default="mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    ap.add_argument("--assistant", default="google/gemma-4-26B-A4B-it-assistant")
    ap.add_argument("--ckpt", default="runs/pilot_gemma4_v1/ckpt_400.safetensors")
    ap.add_argument("--data", default="data/train_pilot.jsonl")
    ap.add_argument("--ret-data", default="data/ret_pilot.jsonl")
    ap.add_argument("--eval-slice", default="data/eval_slice.json")
    ap.add_argument("--on-policy-cache", default="data/assistant_onpolicy_t3cd_v2.jsonl")
    ap.add_argument("--on-policy-count", type=int, default=80)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--ce-chunk-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/pilot_gemma4_v1/assistant_calibrated_v2")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(args.seed)
    rng = random.Random(args.seed)

    # 1. Load frozen looped backbone.
    ckpt_path = Path(args.ckpt)
    meta = json.loads(ckpt_path.with_suffix(".json").read_text())
    cfg = LoopGemma4Config.from_metadata(
        meta, num_passes=args.num_passes, loop_cd_omega=args.omega, loop_cd_thinking=True
    )
    base, tok = load(args.model)
    base.eval()
    backbone = LoopedGemma4(base, cfg)
    backbone.load_adapters(ckpt_path, strict=True)
    backbone.eval()

    # 2. Load stock assistant for on-policy rollout generation and LoRA-only calibration.
    assistant, raw_cfg = load_gemma4_assistant(args.assistant)

    # 3. Filter datasets for strict disjointness against eval_slice.
    eval_prompts = _load_eval_prompts(args.eval_slice)
    train_items_raw = load_jsonl_or_parquet(args.data)
    ret_items_raw = load_jsonl_or_parquet(args.ret_data)
    train_items = [r for r in train_items_raw if _norm_text(r.get("prompt", "")) not in eval_prompts]
    ret_items = [r for r in ret_items_raw if _norm_text(r.get("prompt", "")) not in eval_prompts]
    assert train_items and ret_items, "Filtered train/ret items empty!"

    # 4. Generate or reuse balanced disjoint on-policy T3+LoopCD <|thought|> rollouts.
    onpolicy_rows = _ensure_balanced_on_policy_rollouts(
        backbone,
        assistant,
        tok,
        train_items,
        ret_items,
        cache_path=Path(args.on_policy_cache),
        count=int(args.on_policy_count),
        max_tokens=min(384, int(args.seq_len) - 128),
        seed=args.seed,
    )
    for r in onpolicy_rows:
        assert _norm_text(r.get("prompt", "")) not in eval_prompts, "Eval overlap in on-policy rows!"

    onpolicy_train, onpolicy_val = _split_train_val(onpolicy_rows)
    print(
        f"Data ready (100% on-policy <|thought|>): train={len(onpolicy_train)}, val={len(onpolicy_val)}"
    )

    k_steps = len(STEP_WEIGHTS)
    w_sum = sum(STEP_WEIGHTS)

    # Precompute held-out val teacher targets once.
    val_batches: list[dict[str, Any]] = []
    for vr in onpolicy_val:
        ids = mx.array([vr["full_ids"][: args.seq_len]], dtype=mx.int32)
        p_len = len(vr["prompt_ids"])
        start = max(0, p_len - 1)
        val_batches.append(
            prepare_teacher_batch(backbone, ids, start, num_steps=k_steps, topk=args.topk)
        )

    # 5. Attach LoRA-only trust-region adapters (pre/post projections + layer LoRAs).
    attach_assistant_calibration_adapters(
        assistant, rank=args.rank, alpha=args.alpha, lora_only=True
    )
    _cast_trainable_to_fp32(assistant)
    n_train = sum(int(v.size) for _, v in tree_flatten(assistant.trainable_parameters()))
    print(f"Assistant LoRA-only trainable params: {n_train:,}")

    groups = _build_assistant_optimizer_groups(assistant, args.lr, weight_decay=args.weight_decay)

    def _loss_on_batch(
        m: Gemma4AssistantModel, batch: dict[str, Any]
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
        skv = batch["shared_kv"]
        masks = m.make_parallel_masks(
            batch["q_len"],
            int(skv["full_attention"][0].shape[2]),
            int(skv["sliding_attention"][0].shape[2]),
            backbone.window_size,
            key_shift=0,
        )
        s = batch["start"]
        cur_h = batch["hid_0"]
        losses_per_step = []
        total = mx.array(0.0, dtype=mx.float32)

        for k in range(k_steps):
            emb_k = batch["embs"][k]
            cur_inp = mx.concatenate([emb_k, cur_h.astype(emb_k.dtype)], axis=-1)
            cur_h, norm_k = m(cur_inp, skv, offset=1, masks=masks, return_normed=True)
            l_k = chunked_assistant_distill_loss(
                m,
                norm_k[:, s:, :],
                batch["idxs"][k],
                batch["lps"][k],
                batch["tgts"][k],
                chunk_size=args.ce_chunk_size,
            )
            losses_per_step.append(l_k)
            total = total + float(STEP_WEIGHTS[k]) * l_k

        total = total / float(w_sum)
        return total, (losses_per_step[0], losses_per_step[1], losses_per_step[2], losses_per_step[3])

    vag = nn.value_and_grad(assistant, _loss_on_batch)

    valid_train = [
        row
        for row in onpolicy_train
        if len(row["full_ids"][: args.seq_len]) - (k_steps + 1) - max(0, len(row["prompt_ids"]) - 1)
        >= 4
    ]
    assert valid_train, "No valid on-policy training sequences long enough for 4-step unroll!"

    # Epoch-balanced random ordering over 100% on-policy rollouts.
    epoch_pool: list[dict[str, Any]] = []

    def _next_train_batch() -> tuple[mx.array, int]:
        if not epoch_pool:
            epoch_pool.extend(valid_train)
            rng.shuffle(epoch_pool)
        row = epoch_pool.pop()
        full = row["full_ids"][: args.seq_len]
        p_len = len(row["prompt_ids"])
        return mx.array([full], dtype=mx.int32), max(0, p_len - 1)

    # 6. Step-0 validation baseline (must match Stock assistant identically!).
    mx.reset_peak_memory()
    v0_loss, v0_accs = _evaluate_val(
        assistant, val_batches, window_size=backbone.window_size, chunk_size=args.ce_chunk_size
    )
    best_val_loss = v0_loss
    best_accs = list(v0_accs)
    best_step = 0
    best_state = [(k, mx.array(v)) for k, v in tree_flatten(assistant.trainable_parameters())]
    mx.eval(*[v for _, v in best_state])
    print(
        f"Step 0 (Stock baseline): val_loss={v0_loss:.4f} "
        f"top1=[{', '.join(f'{a:.4f}' for a in v0_accs)}]"
    )

    log_f = (out_dir / "train.jsonl").open("w")
    log_f.write(
        json.dumps(
            {
                "step": 0,
                "val_loss": round(v0_loss, 5),
                "val_top1": [round(a, 5) for a in v0_accs],
            }
        )
        + "\n"
    )
    log_f.flush()

    assistant.train()
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        accum_grads = None
        step_loss = 0.0
        step_ls = [0.0] * k_steps

        for _ in range(args.grad_accum):
            ids, start = _next_train_batch()
            batch = prepare_teacher_batch(
                backbone, ids, start, num_steps=k_steps, topk=args.topk
            )
            (loss, per_step), grads = vag(assistant, batch)
            if step == 1 and accum_grads is None:
                fg = dict(tree_flatten(grads))
                pre_g = float(fg["pre_projection.lora_b"].abs().max().item())
                post_g = float(fg["post_projection.lora_b"].abs().max().item())
                q_g = float(fg["model.layers.0.self_attn.q_proj.lora_b"].abs().max().item())
                assert pre_g > 0.0 and post_g > 0.0 and q_g > 0.0, (
                    f"Zero grad detected: pre={pre_g}, post={post_g}, q={q_g}"
                )
            mx.eval(loss, *per_step, grads)
            step_loss += float(loss.item()) / args.grad_accum
            for k in range(k_steps):
                step_ls[k] += float(per_step[k].item()) / args.grad_accum
            accum_grads = (
                grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
            )
            del batch

        inv_accum = 1.0 / float(args.grad_accum)
        flat_grads = {k: g * inv_accum for k, g in tree_flatten(accum_grads)}
        flat_grads, grad_norm = optim.clip_grad_norm(flat_grads, float(args.grad_clip))

        cur_params = dict(tree_flatten(assistant.trainable_parameters()))
        upd: dict[str, mx.array] = {}
        mult = lr_at(step - 1, args.steps, warmup_frac=0.05, min_ratio=0.1)
        for _, keys, opt, base_lr in groups:
            if not keys:
                continue
            opt.learning_rate = float(base_lr) * mult
            upd.update(
                opt.apply_gradients(
                    {k: flat_grads[k] for k in keys if k in flat_grads},
                    {k: cur_params[k] for k in keys if k in flat_grads},
                )
            )
        assistant.load_weights(list(upd.items()), strict=False)
        mx.eval(
            assistant.trainable_parameters(),
            grad_norm,
            *[opt.state for _, keys, opt, _ in groups if keys],
        )

        dt = time.perf_counter() - t0
        act_gb = mx.get_active_memory() / (1024**3)
        peak_gb = mx.get_peak_memory() / (1024**3)

        rec: dict[str, Any] = {
            "step": step,
            "loss": round(step_loss, 5),
            "step_losses": [round(x, 5) for x in step_ls],
            "lr": round(float(args.lr) * mult, 8),
            "sec": round(dt, 3),
            "active_gb": round(act_gb, 3),
            "peak_gb": round(peak_gb, 3),
        }

        if step % args.eval_every == 0 or step == args.steps:
            vl, vaccs = _evaluate_val(
                assistant,
                val_batches,
                window_size=backbone.window_size,
                chunk_size=args.ce_chunk_size,
            )
            rec["val_loss"] = round(vl, 5)
            rec["val_top1"] = [round(a, 5) for a in vaccs]
            if vl < best_val_loss:
                best_val_loss = vl
                best_accs = list(vaccs)
                best_step = step
                best_state = [
                    (k, mx.array(v)) for k, v in tree_flatten(assistant.trainable_parameters())
                ]
                mx.eval(*[v for _, v in best_state])
            print(
                f"step {step:3d}/{args.steps} | loss={step_loss:.4f} | val={vl:.4f} "
                f"top1=[{', '.join(f'{a:.4f}' for a in vaccs)}] | {dt:.2f}s | peak={peak_gb:.2f}GB"
            )
        elif step % 10 == 0 or step == 1:
            print(
                f"step {step:3d}/{args.steps} | loss={step_loss:.4f} "
                f"[{', '.join(f'{x:.3f}' for x in step_ls)}] | {dt:.2f}s | peak={peak_gb:.2f}GB"
            )

        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if step % 20 == 0:
            mx.clear_cache()

    log_f.close()

    assistant.update(tree_unflatten(best_state))
    mx.eval(assistant.trainable_parameters())
    assistant.eval()

    merged_path = export_merged_assistant(assistant, out_dir, raw_cfg=raw_cfg)
    summary = {
        "steps": args.steps,
        "trainable_params": n_train,
        "onpolicy_train": len(valid_train),
        "onpolicy_val": len(onpolicy_val),
        "baseline_val_loss": round(v0_loss, 5),
        "baseline_val_top1": [round(a, 5) for a in v0_accs],
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_top1": [round(a, 5) for a in best_accs],
        "max_peak_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "merged_checkpoint": str(merged_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved calibrated assistant v2 (best step {best_step}) -> {merged_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
