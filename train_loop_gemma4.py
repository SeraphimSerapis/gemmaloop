"""Training entrypoint for Looped Gemma 4 MoE (``google/gemma-4-26B-A4B-it``).

Ports ``loopedqwen``'s detached-stem trainer:
  * Runs the frozen stem (embed + prelude + pass-0 core) via ``model.compute_stem``
    outside ``nn.value_and_grad`` and reuses ``s0`` for ``T=1`` top-K KL retention.
  * Samples depth ``T in {2, 3, 4}`` across both supervised and retention steps.
  * Separates 4 AdamW optimizer groups (gates vs LoRA, weight decay vs zero-decay
    for all 1D norms, gates, and pass-scale vectors).
  * Supports ``--synthetic-smoke`` for zero-download end-to-end verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten

from looped_gemma4 import LoopedGemma4, LoopGemma4Config


def pass_weights(T: int, final_only: bool = False) -> list[float]:
    """Pass 0 is frozen; supervise either final pass only or quadratic multi-pass."""
    if T <= 1:
        return [1.0]
    if final_only:
        return [0.0] * (T - 1) + [1.0]
    raw = [float(p * p) for p in range(1, T)]
    s = sum(raw)
    return [0.0] + [r / s for r in raw]


def sample_depth(rng: random.Random, max_train_passes: int = 4, t2_prob: float = 0.45) -> int:
    if max_train_passes <= 2:
        return 2
    r = rng.random()
    p2 = max(0.20, min(0.90, float(t2_prob)))
    if max_train_passes == 3:
        return 2 if r < p2 else 3
    p3 = p2 + 0.70 * (1.0 - p2)
    return 2 if r < p2 else (3 if r < p3 else 4)


def lr_at(step: int, steps: int, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    w = max(1, int(steps * warmup_frac))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    cosine = 0.5 * (1.0 + math.cos(math.pi * t))
    return min_ratio + (1.0 - min_ratio) * cosine


def _unwrap_template_ids(ids: Any) -> list[int]:
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, Mapping) and "input_ids" in ids:
        ids = ids["input_ids"]
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _apply_template_safe(
    tok: Any,
    messages: list[dict],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> list[int]:
    for extra_kw in (
        {"enable_thinking": enable_thinking, "preserve_thinking": True}
        if enable_thinking
        else {"enable_thinking": False},
        {"enable_thinking": enable_thinking},
        {},
    ):
        try:
            ids = tok.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                **extra_kw,
            )
            return _unwrap_template_ids(ids)
        except TypeError:
            continue
    ids = tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt)
    return _unwrap_template_ids(ids)


def _detect_thinking_stop_token_id(tok: Any) -> int | None:
    for marker in ("<channel|>", "</think>"):
        tid = None
        if hasattr(tok, "convert_tokens_to_ids"):
            cand = tok.convert_tokens_to_ids(marker)
            unk = getattr(tok, "unk_token_id", None)
            if isinstance(cand, int) and cand >= 0 and cand != unk:
                tid = cand
        if tid is None and hasattr(tok, "encode"):
            toks = list(tok.encode(marker, add_special_tokens=False))
            if len(toks) == 1:
                tid = int(toks[0])
        if tid is not None:
            return tid
    return None


def encode_supervised(
    tok: Any,
    item: dict,
    seq_len: int,
    *,
    enable_thinking: bool = False,
    drop_truncated: bool = False,
) -> tuple[mx.array, int] | None:
    """Encode a supervised ``(prompt[, reasoning], answer)`` or ``messages`` item."""
    if "messages" in item and isinstance(item["messages"], list) and len(item["messages"]) >= 2:
        msgs = item["messages"]
        prefix_msgs = msgs[:-1]
        full_ids = _apply_template_safe(
            tok, msgs, add_generation_prompt=False, enable_thinking=enable_thinking
        )
        prompt_ids = _apply_template_safe(
            tok, prefix_msgs, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    else:
        user_msgs = [{"role": "user", "content": item["prompt"]}]
        use_think = bool(enable_thinking and item.get("reasoning"))
        prompt_ids = _apply_template_safe(
            tok, user_msgs, add_generation_prompt=True, enable_thinking=use_think
        )
        ans_text = str(item.get("answer") or "")
        if use_think:
            full_msgs = user_msgs + [
                {
                    "role": "assistant",
                    "content": ans_text,
                    "reasoning_content": str(item["reasoning"]),
                }
            ]
            full_ids = _apply_template_safe(
                tok, full_msgs, add_generation_prompt=False, enable_thinking=True
            )
            if len(full_ids) <= len(prompt_ids) + 2 or full_ids[: len(prompt_ids)] != prompt_ids:
                tail_str = tok.decode(prompt_ids[-8:]) if hasattr(tok, "decode") else ""
                r_clean = str(item["reasoning"]).strip()
                if "<|channel>thought" in tail_str:
                    cont = f"{r_clean}\n<channel|>{ans_text}"
                else:
                    cont = f"<|channel>thought\n{r_clean}\n<channel|>{ans_text}"
                cont_ids = list(tok.encode(cont, add_special_tokens=False))
                eos_id = getattr(tok, "eos_token_id", None)
                if eos_id is not None and (not cont_ids or cont_ids[-1] != eos_id):
                    cont_ids.append(int(eos_id))
                full_ids = prompt_ids + cont_ids
        else:
            full_msgs = user_msgs + [{"role": "assistant", "content": ans_text}]
            full_ids = _apply_template_safe(
                tok, full_msgs, add_generation_prompt=False, enable_thinking=False
            )
            if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
                ans_ids = list(tok.encode(ans_text, add_special_tokens=False))
                eos_id = getattr(tok, "eos_token_id", None)
                if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
                    ans_ids.append(int(eos_id))
                full_ids = prompt_ids + ans_ids

    if len(prompt_ids) > seq_len - 4:
        return None
    if drop_truncated and len(full_ids) > seq_len:
        return None
    ids = full_ids[:seq_len]
    prompt_len = len(prompt_ids)
    if len(ids) <= prompt_len:
        return None
    return mx.array([ids], dtype=mx.int32), prompt_len


def encode_retention(
    tok: Any,
    item: dict,
    seq_len: int,
    *,
    enable_thinking: bool = False,
) -> mx.array:
    sup = (
        encode_supervised(tok, item, seq_len, enable_thinking=enable_thinking)
        if item.get("answer") or item.get("messages")
        else None
    )
    if sup is not None:
        return sup[0]
    msgs = [{"role": "user", "content": item["prompt"]}]
    pids = _apply_template_safe(
        tok, msgs, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    return mx.array([pids[-seq_len:]], dtype=mx.int32)


def extract_topk_teacher(ref_logits: mx.array, k: int = 128) -> tuple[mx.array, mx.array]:
    """Compress teacher logits ``[B, W, V]`` into ``(topk_idx, topk_logprobs)``."""
    f32 = ref_logits.astype(mx.float32)
    vocab = f32.shape[-1]
    kk = min(k, vocab)
    lse = mx.logsumexp(f32, axis=-1, keepdims=True)
    logp = f32 - lse
    if kk == vocab:
        idx = mx.broadcast_to(mx.arange(vocab, dtype=mx.int32)[None, None, :], f32.shape)
        return mx.stop_gradient(idx), mx.stop_gradient(logp)
    idx = mx.argpartition(logp, kth=-kk, axis=-1)[..., -kk:]
    top_lp = mx.take_along_axis(logp, idx, axis=-1)
    return mx.stop_gradient(idx), mx.stop_gradient(top_lp)


def sparse_kl_div(student_logits: mx.array, ref_idx: mx.array, ref_top_lp: mx.array) -> mx.array:
    """KL(teacher_topK || student) with residual tail mass accounting."""
    s_f32 = student_logits.astype(mx.float32)
    s_lse = mx.logsumexp(s_f32, axis=-1, keepdims=True)
    s_top_lp = mx.take_along_axis(s_f32, ref_idx, axis=-1) - s_lse

    p_top = mx.exp(ref_top_lp)
    kl_top = mx.sum(p_top * (ref_top_lp - s_top_lp), axis=-1)

    p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
    s_prob_sum = mx.minimum(mx.sum(mx.exp(s_top_lp), axis=-1), 1.0 - 1e-7)
    q_tail = mx.maximum(1.0 - s_prob_sum, 1e-7)
    kl_tail = p_tail * (mx.log(p_tail) - mx.log(q_tail))
    return mx.mean(kl_top + mx.maximum(kl_tail, 0.0))


def chunked_sparse_kl_loss(
    model: LoopedGemma4,
    normed_h: mx.array,
    ref_idx: mx.array,
    ref_top_lp: mx.array,
    chunk_size: int = 64,
    stop_token_id: int | None = None,
    ref_stop_lp: mx.array | None = None,
    lam_stop: float = 0.0,
) -> mx.array:
    """Checkpointed slice-wise sparse KL over ``model._project_logits(normed_h)``."""
    W = int(normed_h.shape[1])
    if W <= 0:
        return mx.array(0.0, dtype=mx.float32)

    use_stop = stop_token_id is not None and ref_stop_lp is not None and lam_stop > 0.0

    def _slice_kl(h_c: mx.array, idx_c: mx.array, lp_c: mx.array) -> mx.array:
        lg_c = model._project_logits(h_c)
        s_f32 = lg_c.astype(mx.float32)
        s_lse = mx.logsumexp(s_f32, axis=-1, keepdims=True)
        s_top_lp = mx.take_along_axis(s_f32, mx.stop_gradient(idx_c), axis=-1) - s_lse
        lp_stop = mx.stop_gradient(lp_c)
        p_top = mx.exp(lp_stop)
        kl_top = mx.sum(p_top * (lp_stop - s_top_lp), axis=-1)
        p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
        s_prob_sum = mx.minimum(mx.sum(mx.exp(s_top_lp), axis=-1), 1.0 - 1e-7)
        q_tail = mx.maximum(1.0 - s_prob_sum, 1e-7)
        kl_tail = p_tail * (mx.log(p_tail) - mx.log(q_tail))
        return mx.sum(kl_top + mx.maximum(kl_tail, 0.0))

    def _slice_kl_with_stop(
        h_c: mx.array, idx_c: mx.array, lp_c: mx.array, rstop_c: mx.array
    ) -> mx.array:
        lg_c = model._project_logits(h_c)
        s_f32 = lg_c.astype(mx.float32)
        s_lse = mx.logsumexp(s_f32, axis=-1, keepdims=True)
        s_top_lp = mx.take_along_axis(s_f32, mx.stop_gradient(idx_c), axis=-1) - s_lse
        lp_stop = mx.stop_gradient(lp_c)
        p_top = mx.exp(lp_stop)
        kl_top = mx.sum(p_top * (lp_stop - s_top_lp), axis=-1)
        p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
        s_prob_sum = mx.minimum(mx.sum(mx.exp(s_top_lp), axis=-1), 1.0 - 1e-7)
        q_tail = mx.maximum(1.0 - s_prob_sum, 1e-7)
        kl_tail = p_tail * (mx.log(p_tail) - mx.log(q_tail))
        s_stop_lp = s_f32[..., int(stop_token_id)] - s_lse[..., 0]
        excess = mx.maximum(0.0, s_stop_lp - mx.stop_gradient(rstop_c))
        return mx.sum(kl_top + mx.maximum(kl_tail, 0.0) + lam_stop * (excess * excess))

    ckpt_kl = mx.checkpoint(_slice_kl_with_stop if use_stop else _slice_kl)
    total = mx.array(0.0, dtype=mx.float32)
    pos = 0
    cs = max(16, int(chunk_size))
    while pos < W:
        end = min(pos + cs, W)
        if use_stop:
            total = total + ckpt_kl(
                normed_h[:, pos:end, :],
                ref_idx[:, pos:end, :],
                ref_top_lp[:, pos:end, :],
                ref_stop_lp[:, pos:end],
            )
        else:
            total = total + ckpt_kl(
                normed_h[:, pos:end, :], ref_idx[:, pos:end, :], ref_top_lp[:, pos:end, :]
            )
        pos = end
    return total / float(W * int(normed_h.shape[0]))


def build_step_loss(
    model: LoopedGemma4,
    *,
    lam_kl: float,
    stop_token_id: int | None = None,
    lam_stop: float = 0.0,
    ce_chunk_size: int = 64,
):
    """Build detached-stem step loss (CE + pass-0 top-K KL retention across all T)."""

    def loss_fn(
        ids: mx.array,
        anchor: mx.array,
        s0: mx.array,
        prompt_len: int,
        weights: Sequence[float],
        is_ret: bool,
        apply_kl: bool,
        ref_idx: mx.array | None,
        ref_top_lp: mx.array | None,
        ref_stop_lp: mx.array | None = None,
    ):
        T = len(weights)
        L = int(ids.shape[1])
        ce_slice = slice(0, L) if is_ret else slice(prompt_len - 1, -1)
        ce_targets = ids[:, prompt_len:]
        active_passes = [p for p, w in enumerate(weights) if w > 0.0]

        head_list = model.forward_from_stem(
            anchor,
            s0,
            num_passes=T,
            deep_supervision=True,
            decode_passes=active_passes,
            logit_slice=ce_slice,
            skip_lm_head=True,
        )
        if not isinstance(head_list, list):
            head_list = [head_list]

        total = mx.array(0.0, dtype=mx.float32)
        ce_terms: list[mx.array] = []
        if not is_ret:
            for p, h_p in enumerate(head_list):
                if h_p is None or weights[p] == 0.0:
                    continue
                ce_p = model.chunked_lm_ce_loss(h_p, ce_targets, chunk_size=ce_chunk_size)
                ce_terms.append(ce_p)
                total = total + weights[p] * ce_p

        kl = mx.array(0.0, dtype=mx.float32)
        if is_ret and ref_idx is not None and ref_top_lp is not None:
            kl_w = int(ref_idx.shape[1])
            for p, h_p in enumerate(head_list):
                if h_p is None or weights[p] == 0.0:
                    continue
                kl_p = chunked_sparse_kl_loss(
                    model,
                    h_p[:, -kl_w:, :],
                    ref_idx,
                    ref_top_lp,
                    chunk_size=ce_chunk_size,
                    stop_token_id=stop_token_id,
                    ref_stop_lp=ref_stop_lp,
                    lam_stop=lam_stop,
                )
                kl = kl + weights[p] * kl_p
            total = total + lam_kl * kl
        elif apply_kl and ref_idx is not None and ref_top_lp is not None:
            h_last = head_list[-1]
            kl_w = int(ref_idx.shape[1])
            kl = chunked_sparse_kl_loss(
                model,
                h_last[:, -kl_w:, :],
                ref_idx,
                ref_top_lp,
                chunk_size=ce_chunk_size,
                stop_token_id=stop_token_id,
                ref_stop_lp=ref_stop_lp,
                lam_stop=lam_stop,
            )
            total = total + (0.5 * lam_kl) * kl

        return total, (ce_terms, kl)

    return loss_fn


def build_optimizer_groups(
    model: LoopedGemma4,
    lr: float,
    lora_lr: float,
    weight_decay: float = 0.01,
):
    """Partition trainable params into 4 disjoint AdamW groups (0 WD on 1D norms/gates)."""
    params = model.trainable_state()

    def _is_lora_group(k: str) -> bool:
        return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k)

    gate_nowd_keys = [
        k for k in params if not _is_lora_group(k) and LoopedGemma4.is_no_weight_decay_key(k)
    ]
    gate_wd_keys = [
        k for k in params if not _is_lora_group(k) and not LoopedGemma4.is_no_weight_decay_key(k)
    ]
    lora_wd_keys = [
        k for k in params if _is_lora_group(k) and not LoopedGemma4.is_no_weight_decay_key(k)
    ]
    lora_nowd_keys = [
        k for k in params if _is_lora_group(k) and LoopedGemma4.is_no_weight_decay_key(k)
    ]

    groups = [
        ("gate_nowd", gate_nowd_keys, optim.AdamW(learning_rate=lr, weight_decay=0.0), lr),
        ("gate_wd", gate_wd_keys, optim.AdamW(learning_rate=lr, weight_decay=weight_decay), lr),
        (
            "lora_wd",
            lora_wd_keys,
            optim.AdamW(learning_rate=lora_lr, weight_decay=weight_decay),
            lora_lr,
        ),
        (
            "lora_nowd",
            lora_nowd_keys,
            optim.AdamW(learning_rate=lora_lr, weight_decay=0.0),
            lora_lr,
        ),
    ]
    for _, keys, opt, _ in groups:
        if keys:
            opt.init({k: params[k] for k in keys})
    return groups


def restore_flat_adamw_state(opt: optim.Optimizer, sub: list[tuple[str, mx.array]]) -> None:
    """Restore ``tree_flatten(opt.state)`` entries into a flat dotted-key ``AdamW``."""
    for rk, rv in sub:
        if rk in ("step", "learning_rate"):
            opt.state[rk] = rv
        elif "." in rk:
            pkey, slot = rk.rsplit(".", 1)
            entry = opt.state.get(pkey)
            if isinstance(entry, dict):
                entry[slot] = rv


def load_jsonl_or_parquet(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(str(p)).to_pylist()
    rows: list[dict] = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_synthetic_gemma4(
    *,
    num_layers: int = 18,
    hidden_size: int = 64,
    num_experts: int = 8,
    top_k: int = 2,
    sliding_window: int = 8,
    vocab_size: int = 128,
    quantize_mixed: bool = True,
    dtype: mx.Dtype = mx.float32,
    seed: int = 7,
):
    """Build a miniature Gemma 4 MoE model (< 50 MB RAM) for offline verification."""
    from mlx_lm.models import gemma4, gemma4_text

    pattern = ["sliding_attention"] * 5 + ["full_attention"]
    layer_types = (pattern * ((num_layers // 6) + 1))[:num_layers]
    tc = {
        "model_type": "gemma4_text",
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "intermediate_size": hidden_size * 2,
        "num_attention_heads": 4,
        "head_dim": 16,
        "global_head_dim": 32,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 2,
        "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0,
        "vocab_size": vocab_size,
        "vocab_size_per_layer_input": 0,
        "rms_norm_eps": 1e-6,
        "sliding_window": sliding_window,
        "sliding_window_pattern": 6,
        "max_position_embeddings": 2048,
        "attention_k_eq_v": True,
        "final_logit_softcapping": 30.0,
        "use_double_wide_mlp": False,
        "enable_moe_block": True,
        "num_experts": num_experts,
        "top_k_experts": top_k,
        "moe_intermediate_size": hidden_size,
        "layer_types": layer_types,
        "tie_word_embeddings": True,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
        },
    }
    mx.random.seed(seed)
    base = gemma4.Model(
        gemma4.ModelArgs(model_type="gemma4", text_config=tc, vocab_size=vocab_size)
    )
    updates = []
    for k, v in tree_flatten(base.parameters()):
        if k.endswith("router.proj.weight"):
            updates.append((k, (mx.random.normal(v.shape) * 0.8).astype(dtype)))
        elif k.endswith(("router.scale", "router.per_expert_scale")) or (
            "norm" in k and k.endswith(".weight")
        ):
            updates.append((k, (1.0 + mx.random.normal(v.shape) * 0.05).astype(dtype)))
        elif k.endswith("layer_scalar"):
            updates.append((k, mx.ones(v.shape, dtype=dtype)))
        elif v.dtype in (mx.float32, mx.bfloat16, mx.float16):
            updates.append((k, (mx.random.normal(v.shape) * 0.04).astype(dtype)))
    base.load_weights(updates, strict=False)
    mx.eval(base.parameters())

    if quantize_mixed:

        def _mixed_predicate(path: str, module: nn.Module):
            if not hasattr(module, "to_quantized"):
                return False
            if "experts.switch_glu" in path:
                return {"group_size": 32, "bits": 4, "mode": "affine"}
            return {"group_size": 32, "bits": 8, "mode": "affine"}

        nn.quantize(base, class_predicate=_mixed_predicate)
        mx.eval(base.parameters())

    base.eval()
    # Validate config constructor sanity
    _ = gemma4_text.ModelArgs.from_dict(tc)
    return base


def _compute_teacher_from_s0(
    model: LoopedGemma4,
    s0: mx.array,
    l_slice: slice,
    *,
    kl_topk: int,
    stop_token_id: int | None = None,
) -> tuple[mx.array, mx.array, mx.array | None]:
    ref_logits = model.head_from_core(s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice)
    ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=kl_topk)
    ref_stop_lp = None
    if stop_token_id is not None:
        rl_f32 = ref_logits.astype(mx.float32)
        ref_stop_lp = mx.stop_gradient(rl_f32[..., stop_token_id] - mx.logsumexp(rl_f32, axis=-1))
    del ref_logits
    mx.eval(ref_idx, ref_top_lp, *([ref_stop_lp] if ref_stop_lp is not None else []))
    return ref_idx, ref_top_lp, ref_stop_lp


def _run_synthetic_smoke(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    mx.reset_peak_memory()

    base = make_synthetic_gemma4(
        num_layers=18, quantize_mixed=True, dtype=mx.float32, seed=args.seed
    )
    cfg = LoopGemma4Config(
        core_start=6,
        core_end=12,
        num_passes=args.max_train_passes,
        mode=args.mode,
        mixer_rank=32,
        entry_rank=32,
        lora_rank=8,
        router_lora_rank=8,
        coda_lora_rank=8,
        coda_lora_layers=3,
        lora_targets=args.lora_targets,
        lora_moe_router=not args.no_router_lora,
        deep_supervision=True,
        grad_checkpoint=True,
        max_passes=max(8, args.max_train_passes),
    )
    model = LoopedGemma4(base, cfg)
    model.train()
    print(f"[synthetic-smoke] trainable params: {model.num_trainable_parameters():,}", flush=True)

    opt_groups = build_optimizer_groups(model, lr=args.lr, lora_lr=args.lora_lr)
    loss_fn = build_step_loss(model, lam_kl=args.lam_kl, ce_chunk_size=16)
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    fixed_ids = mx.random.randint(0, 128, (1, 24), dtype=mx.int32)
    prompt_len = 8

    for step in range(args.steps):
        t0 = time.time()
        T = sample_depth(rng, args.max_train_passes, args.t2_prob)
        weights = pass_weights(T, final_only=not args.multi_coda_ds)
        is_ret = (step % 4) == 3

        anchor, s0 = model.compute_stem(fixed_ids)
        mx.eval(anchor, s0)

        l_slice = slice(0, 24) if is_ret else slice(prompt_len - 1, 23)
        ref_idx, ref_top_lp, ref_stop_lp = _compute_teacher_from_s0(model, s0, l_slice, kl_topk=32)

        (loss, (ce_terms, kl_v)), grads = loss_and_grad(
            fixed_ids,
            anchor,
            s0,
            prompt_len,
            weights,
            is_ret,
            True,
            ref_idx,
            ref_top_lp,
            ref_stop_lp,
        )
        flat_g = dict(tree_flatten(grads))
        mx.eval(loss, kl_v, *ce_terms, *flat_g.values())
        sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in flat_g.values())
        gnorm = mx.sqrt(sq_sum)
        mx.eval(gnorm)
        gnorm_val = float(gnorm.item())
        loss_val = float(loss.item())
        if not math.isfinite(gnorm_val) or not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite smoke step {step}: loss={loss_val}, gnorm={gnorm_val}")

        clip_scale = mx.minimum(1.0, 1.0 / (gnorm + 1e-6))
        clipped = {k: g * clip_scale for k, g in flat_g.items()}
        scale = lr_at(step, args.steps)
        cur_params = model.trainable_state()
        upd: dict[str, mx.array] = {}
        for _, keys, opt, base_lr in opt_groups:
            if not keys:
                continue
            opt.learning_rate = base_lr * scale
            upd.update(
                opt.apply_gradients(
                    {k: clipped[k] for k in keys},
                    {k: cur_params[k] for k in keys},
                )
            )
        model.load_weights(list(upd.items()), strict=False)
        mx.eval(
            model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys]
        )
        mx.clear_cache()

        peak_mb = mx.get_peak_memory() / (1024**2)
        print(
            f"smoke step {step:2d} T={T} ret={int(is_ret)} loss={loss_val:.4f} "
            f"kl={float(kl_v.item()):.4f} gnorm={gnorm_val:.3f} "
            f"{time.time() - t0:.2f}s peak={peak_mb:.1f}MB",
            flush=True,
        )
    ckpt = out / "smoke_ckpt.safetensors"
    model.save_adapters(ckpt, extra={"step": args.steps, "T_max": args.max_train_passes})
    print(f"[synthetic-smoke] done, saved {ckpt}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    ap.add_argument("--train-data", default=None, help="Supervised JSONL or Parquet dataset")
    ap.add_argument("--ret-data", default=None, help="Optional retention JSONL or Parquet dataset")
    ap.add_argument(
        "--resume", default=None, help="Adapter .safetensors checkpoint to resume/warm-start"
    )
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--core-end", type=int, default=18)
    ap.add_argument("--coda-lora-layers", type=int, default=6)
    ap.add_argument(
        "--mode",
        default="gated_workspace",
        choices=["gated_workspace", "anchor_reset", "residual_refine"],
    )
    ap.add_argument(
        "--lora-targets", default="routing_and_out", choices=["routing_and_out", "out_only"]
    )
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=768)
    ap.add_argument("--max-train-passes", type=int, default=4)
    ap.add_argument("--force-passes", type=int, default=0)
    ap.add_argument("--t2-prob", type=float, default=0.45)
    ap.add_argument("--multi-coda-ds", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--mixer-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--router-lora-rank", type=int, default=16)
    ap.add_argument("--coda-lora-rank", type=int, default=16)
    ap.add_argument("--no-router-lora", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-lr", type=float, default=3e-5)
    ap.add_argument("--lam-kl", type=float, default=0.1)
    ap.add_argument("--lam-stop", type=float, default=0.05)
    ap.add_argument("--kl-window", type=int, default=128)
    ap.add_argument("--kl-topk", type=int, default=64)
    ap.add_argument("--kl-on-direct", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--kl-on-all", action="store_true")
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--thinking-mix", type=float, default=0.65)
    ap.add_argument("--respect-item-thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--drop-truncated", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--memory-limit-gb", type=float, default=48.0)
    ap.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", default="runs/pilot_gemma4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args()

    if args.synthetic_smoke:
        _run_synthetic_smoke(args)
        return

    if not args.train_data:
        raise SystemExit("--train-data is required unless --synthetic-smoke is set")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    from mlx_lm import load

    base, tok = load(args.model)
    cfg = LoopGemma4Config(
        core_start=args.core_start,
        core_end=args.core_end,
        num_passes=args.max_train_passes,
        mode=args.mode,
        mixer_rank=args.mixer_rank,
        entry_rank=args.mixer_rank,
        lora_rank=args.lora_rank,
        lora_targets=args.lora_targets,
        lora_moe_router=not args.no_router_lora,
        router_lora_rank=args.router_lora_rank,
        coda_lora_rank=args.coda_lora_rank,
        coda_lora_layers=args.coda_lora_layers,
        deep_supervision=True,
        grad_checkpoint=True,
        max_passes=max(8, args.max_train_passes),
    )
    model = LoopedGemma4(base, cfg)
    if args.resume:
        model.load_adapters(args.resume, strict=False)
        print(f"resumed adapters from {args.resume}", flush=True)

    model.train()
    print(
        f"LoopedGemma4 initialized: {model.num_trainable_parameters():,} trainable params",
        flush=True,
    )

    train_items = load_jsonl_or_parquet(args.train_data)
    ret_items = load_jsonl_or_parquet(args.ret_data) if args.ret_data else train_items
    if not train_items:
        raise ValueError("Training dataset is empty")

    opt_groups = build_optimizer_groups(model, lr=args.lr, lora_lr=args.lora_lr)
    stop_token_id = _detect_thinking_stop_token_id(tok) if args.lam_stop > 0.0 else None
    loss_fn = build_step_loss(
        model,
        lam_kl=args.lam_kl,
        stop_token_id=stop_token_id,
        lam_stop=args.lam_stop,
    )
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    mx.set_cache_limit(2 * 1024**3)
    if args.memory_limit_gb > 0 and hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(args.memory_limit_gb * (1024**3)))
    mx.clear_cache()
    mx.reset_peak_memory()

    log_path = out / "train.jsonl"
    resume_st_path = out / "_resume_state.safetensors"
    resume_meta_path = out / "_resume_meta.pkl"
    start_step = 0

    if args.auto_resume and resume_st_path.exists() and resume_meta_path.exists():
        meta_blob = pickle.loads(resume_meta_path.read_bytes())
        start_step = int(meta_blob["next_step"])
        rng.setstate(meta_blob["rng_state"])
        saved_arrays = dict(mx.load(str(resume_st_path)))
        model.load_weights(
            [(k[6:], v) for k, v in saved_arrays.items() if k.startswith("model.")], strict=False
        )
        for gname, keys, opt, _ in opt_groups:
            if not keys:
                continue
            pfx = f"opt.{gname}."
            sub = [(k[len(pfx) :], v) for k, v in saved_arrays.items() if k.startswith(pfx)]
            if sub:
                restore_flat_adamw_state(opt, sub)
        mx.eval(
            model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys]
        )
        print(f"[auto-resume] restored state at step {start_step}/{args.steps}", flush=True)

    with log_path.open("a") as logf:
        for step in range(start_step, args.steps):
            t0 = time.time()
            accum_grads = {k: mx.zeros_like(v) for k, v in model.trainable_state().items()}
            step_losses: list[float] = []
            step_kls: list[float] = []
            sampled_Ts: list[int] = []
            micro_target = 1 if args.dry_run else max(1, args.grad_accum)

            for _ in range(micro_target):
                T = (
                    args.force_passes
                    if args.force_passes > 0
                    else sample_depth(rng, args.max_train_passes, args.t2_prob)
                )
                sampled_Ts.append(T)
                weights = pass_weights(T, final_only=not args.multi_coda_ds)
                use_think = rng.random() < args.thinking_mix
                is_ret = rng.random() < args.ret_frac and bool(ret_items)

                if is_ret:
                    ids = None
                    for _try in range(8):
                        item = rng.choice(ret_items)
                        cand_ids = encode_retention(
                            tok, item, args.seq_len, enable_thinking=use_think
                        )
                        if int(cand_ids.shape[1]) >= 2:
                            ids = cand_ids
                            break
                    if ids is None:
                        ids = mx.array([[0, 1]], dtype=mx.int32)
                    prompt_len = 0
                    chosen_think = use_think
                else:
                    encoded = None
                    chosen_think = use_think
                    for _try in range(16):
                        cand = rng.choice(train_items)
                        cand_think = (
                            bool(cand.get("reasoning")) if args.respect_item_thinking else use_think
                        )
                        encoded = encode_supervised(
                            tok,
                            cand,
                            args.seq_len,
                            enable_thinking=cand_think,
                            drop_truncated=args.drop_truncated,
                        )
                        if encoded is not None:
                            chosen_think = cand_think
                            break
                    if encoded is None:
                        chosen_think = False
                        encoded = encode_supervised(
                            tok, rng.choice(train_items), args.seq_len, enable_thinking=False
                        )
                    assert encoded is not None
                    ids, prompt_len = encoded

                anchor, s0 = model.compute_stem(ids)
                mx.eval(anchor, s0)

                ref_idx = ref_top_lp = ref_stop_lp = None
                L = int(ids.shape[1])
                want_sup_kl = (
                    (not is_ret)
                    and args.lam_kl > 0.0
                    and (args.kl_on_all or ((not chosen_think) and args.kl_on_direct))
                )
                if is_ret:
                    l_slice = slice(max(0, L - args.kl_window), L)
                    ref_idx, ref_top_lp, ref_stop_lp = _compute_teacher_from_s0(
                        model, s0, l_slice, kl_topk=args.kl_topk, stop_token_id=stop_token_id
                    )
                elif want_sup_kl:
                    ce_len = max(0, (L - 1) - (prompt_len - 1))
                    if ce_len > 0:
                        w = min(ce_len, args.kl_window)
                        l_slice = slice((L - 1) - w, L - 1)
                        ref_idx, ref_top_lp, ref_stop_lp = _compute_teacher_from_s0(
                            model,
                            s0,
                            l_slice,
                            kl_topk=args.kl_topk,
                            stop_token_id=stop_token_id if chosen_think else None,
                        )

                (loss, (_, kl_v)), grads = loss_and_grad(
                    ids,
                    anchor,
                    s0,
                    prompt_len,
                    weights,
                    is_ret,
                    want_sup_kl and (ref_idx is not None),
                    ref_idx,
                    ref_top_lp,
                    ref_stop_lp,
                )
                flat_g = dict(tree_flatten(grads))
                mx.eval(loss, kl_v, *flat_g.values())
                inv_acc = 1.0 / float(micro_target)
                for k, acc_g in accum_grads.items():
                    if k in flat_g:
                        accum_grads[k] = acc_g + flat_g[k] * inv_acc
                mx.eval(*accum_grads.values())
                mx.synchronize()
                step_losses.append(float(loss.item()))
                step_kls.append(float(kl_v.item()))
                del anchor, s0, grads, flat_g, ref_idx, ref_top_lp, ref_stop_lp
                mx.clear_cache()

            sq_sum = sum(
                mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in accum_grads.values()
            )
            gnorm = mx.sqrt(sq_sum)
            mx.eval(gnorm)
            gnorm_val = float(gnorm.item())
            loss_mean = sum(step_losses) / len(step_losses)
            if not math.isfinite(gnorm_val) or not math.isfinite(loss_mean):
                raise RuntimeError(
                    f"Non-finite training state at step {step}: loss={loss_mean}, gnorm={gnorm_val}"
                )

            clip_scale = mx.minimum(1.0, 1.0 / (gnorm + 1e-6))
            clipped = {k: g * clip_scale for k, g in accum_grads.items()}
            scale = lr_at(step, args.steps)
            cur_params = model.trainable_state()
            upd: dict[str, mx.array] = {}
            for _, keys, opt, base_lr in opt_groups:
                if not keys:
                    continue
                opt.learning_rate = base_lr * scale
                upd.update(
                    opt.apply_gradients(
                        {k: clipped[k] for k in keys},
                        {k: cur_params[k] for k in keys},
                    )
                )
            model.load_weights(list(upd.items()), strict=False)
            mx.eval(
                model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys]
            )
            mx.clear_cache()

            rec = {
                "step": step,
                "Ts": sampled_Ts,
                "loss": loss_mean,
                "kl": sum(step_kls) / len(step_kls),
                "grad_norm": gnorm_val,
                "lr_scale": scale,
                "sec": time.time() - t0,
                "active_gb": mx.get_active_memory() / 1e9,
                "peak_gb": mx.get_peak_memory() / 1e9,
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(
                f"step {step:4d} Ts={sampled_Ts} loss={rec['loss']:.4f} "
                f"kl={rec['kl']:.4f} gnorm={rec['grad_norm']:.3f} "
                f"{rec['sec']:.1f}s active={rec['active_gb']:.2f}GB peak={rec['peak_gb']:.2f}GB",
                flush=True,
            )
            if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
                p = out / f"ckpt_{step + 1}.safetensors"
                model.save_adapters(
                    str(p), extra={"step": step + 1, "T_max": args.max_train_passes}
                )
                print(f"  saved {p}", flush=True)
            if args.auto_resume and not args.dry_run and ((step + 1) % 10 == 0):
                bundle: dict[str, mx.array] = {
                    f"model.{k}": v for k, v in model.trainable_state().items()
                }
                for gname, keys, opt, _ in opt_groups:
                    if not keys:
                        continue
                    for ok, ov in tree_flatten(opt.state):
                        if isinstance(ov, mx.array):
                            bundle[f"opt.{gname}.{ok}"] = ov
                tmp_st = out / "_resume_state.tmp.safetensors"
                tmp_meta = out / "_resume_meta.tmp.pkl"
                mx.save_safetensors(str(tmp_st), bundle)
                tmp_meta.write_bytes(
                    pickle.dumps({"next_step": step + 1, "rng_state": rng.getstate()})
                )
                os.replace(tmp_st, resume_st_path)
                os.replace(tmp_meta, resume_meta_path)
            if args.dry_run and step >= 1:
                break

    if resume_st_path.exists():
        resume_st_path.unlink()
    if resume_meta_path.exists():
        resume_meta_path.unlink()
    print("done")


if __name__ == "__main__":
    main()
