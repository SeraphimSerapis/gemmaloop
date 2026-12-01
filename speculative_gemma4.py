"""Lossless speculative decoding for ``LoopedGemma4`` + ``Gemma4AssistantModel``."""

from __future__ import annotations

import time
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import RotatingKVCache

from gemma4_assistant import Gemma4AssistantModel
from looped_gemma4 import LoopedGemma4


def _trim_shared_kv(
    shared_kv: dict[str, tuple[mx.array, mx.array]],
    *,
    n_reject: int,
    sliding_window: int,
) -> dict[str, tuple[mx.array, mx.array]]:
    trimmed: dict[str, tuple[mx.array, mx.array]] = {}
    for ltype, (k, v) in shared_kv.items():
        end = int(k.shape[2]) - n_reject
        if ltype == "sliding_attention":
            start = max(0, end - int(sliding_window))
            trimmed[ltype] = (k[:, :, start:end, :], v[:, :, start:end, :])
        else:
            trimmed[ltype] = (k[:, :, :end, :], v[:, :, :end, :])
    return trimmed


def rollback_loop_cache(cache: list[Any], n_reject: int) -> None:
    """Roll back ``n_reject`` tokens across ``KVCache`` and ``RotatingKVCache`` slots."""
    if n_reject <= 0:
        return
    for c in cache:
        if isinstance(c, RotatingKVCache):
            if c.is_trimmable():
                c.trim(n_reject)
            else:
                # After _update_concat during verify (S > 1), c.keys is in temporal order.
                end = int(c.keys.shape[2]) - n_reject
                start = max(0, end - int(c.max_size))
                c.keys = c.keys[..., start:end, :]
                c.values = c.values[..., start:end, :]
                c.offset -= n_reject
                c._idx = int(c.keys.shape[2])
        else:
            c.trim(n_reject)


def draft_tokens(
    backbone: LoopedGemma4,
    assistant: Gemma4AssistantModel,
    last_token_id: mx.array,
    last_hidden: mx.array,
    shared_kv: dict[str, tuple[mx.array, mx.array]],
    *,
    pos_offset: int,
    num_draft: int,
) -> list[int]:
    """Autoregressively propose ``num_draft`` greedy tokens with the 4-layer assistant."""
    drafts: list[int] = []
    cur_tok = last_token_id
    cur_hid = last_hidden
    for _ in range(num_draft):
        tok_emb = backbone.embed_tokens(cur_tok) * backbone.embed_scale
        inputs_embeds = mx.concatenate([tok_emb, cur_hid.astype(tok_emb.dtype)], axis=-1)
        cur_hid, logits = assistant(inputs_embeds, shared_kv, offset=pos_offset)
        cur_tok = mx.argmax(logits[:, -1:], axis=-1)
        mx.eval(cur_tok, cur_hid)
        drafts.append(int(cur_tok.item()))
    return drafts


def speculative_generate(
    backbone: LoopedGemma4,
    assistant: Gemma4AssistantModel,
    prompt_ids: list[int],
    *,
    num_passes: int = 3,
    omega: float = 0.15,
    max_tokens: int = 256,
    eos_ids: set[int] | None = None,
    num_draft: int = 4,
) -> tuple[list[int], dict[str, Any]]:
    """Run lossless greedy speculative decoding using ``Gemma4AssistantModel``."""
    eos_set = eos_ids or set()
    backbone.cfg.num_passes = int(num_passes)
    backbone.cfg.loop_cd_omega = float(omega)

    cache = backbone.make_loop_cache(num_passes=num_passes)
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    logits, hidden, shared_kv = backbone(
        p_arr,
        cache=cache,
        num_passes=num_passes,
        deep_supervision=False,
        return_hidden=True,
        return_shared_kv=True,
    )
    mx.eval(logits, hidden, *[x for kv in shared_kv.values() for x in kv])

    cur_tok = mx.argmax(logits[:, -1:], axis=-1)
    cur_hid = hidden[:, -1:]
    shared_kv = _trim_shared_kv(shared_kv, n_reject=0, sliding_window=backbone.window_size)
    cur_pos = len(prompt_ids)

    generated: list[int] = []
    first_tid = int(cur_tok.item())
    if first_tid in eos_set or max_tokens <= 0:
        wall_s = time.perf_counter() - t0
        return [], {
            "total_tokens": 0,
            "target_steps": 1,
            "accepted_drafts": 0,
            "proposed_drafts": 0,
            "mean_accepted_per_step": 0.0,
            "per_pos_accept": [0.0] * num_draft,
            "tok_per_s": 0.0,
            "wall_s": wall_s,
            "finish": "stop" if first_tid in eos_set else "length",
        }
    generated.append(first_tid)

    t_dec0 = time.perf_counter()
    target_steps = 0
    proposed_drafts = 0
    accepted_drafts = 0
    pos_hits = [0] * num_draft
    pos_trials = [0] * num_draft
    finish = "length"

    while len(generated) < max_tokens:
        rem = max_tokens - len(generated)
        k_draft = min(num_draft, max(1, rem - 1)) if rem > 1 else 0
        if k_draft == 0:
            # Exactly 1 token left: run 1 target step without drafting.
            v_logits = backbone(
                cur_tok, cache=cache, num_passes=num_passes, deep_supervision=False
            )
            nxt = int(mx.argmax(v_logits[:, -1:], axis=-1).item())
            target_steps += 1
            if nxt in eos_set:
                finish = "stop"
            else:
                generated.append(nxt)
            break

        drafts = draft_tokens(
            backbone,
            assistant,
            cur_tok,
            cur_hid,
            shared_kv,
            pos_offset=cur_pos,
            num_draft=k_draft,
        )
        proposed_drafts += k_draft

        verify_ids = mx.array([[int(cur_tok.item()), *drafts]], dtype=mx.int32)
        v_logits, v_hid, v_skv = backbone(
            verify_ids,
            cache=cache,
            num_passes=num_passes,
            deep_supervision=False,
            return_hidden=True,
            return_shared_kv=True,
        )
        v_pred = mx.argmax(v_logits[0], axis=-1)
        mx.eval(v_pred, v_hid, *[x for kv in v_skv.values() for x in kv])
        target_steps += 1

        preds = [int(x) for x in v_pred.tolist()]
        n_acc = 0
        for j in range(k_draft):
            pos_trials[j] += 1
            if preds[j] == drafts[j]:
                pos_hits[j] += 1
                n_acc += 1
            else:
                break
        accepted_drafts += n_acc

        # Emit accepted drafts + 1 bonus/correction token from target.
        stopped = False
        for tok_id in [*drafts[:n_acc], preds[n_acc]]:
            if tok_id in eos_set:
                finish = "stop"
                stopped = True
                break
            generated.append(tok_id)
            if len(generated) >= max_tokens:
                stopped = True
                break
        if stopped:
            break

        n_reject = k_draft - n_acc
        rollback_loop_cache(cache, n_reject)
        shared_kv = _trim_shared_kv(
            v_skv, n_reject=n_reject, sliding_window=backbone.window_size
        )
        cur_hid = v_hid[:, n_acc : n_acc + 1, :]
        cur_tok = mx.array([[preds[n_acc]]], dtype=mx.int32)
        cur_pos += 1 + n_acc

    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    wall_s = time.perf_counter() - t0
    del cache
    mx.clear_cache()

    return generated, {
        "total_tokens": len(generated),
        "target_steps": target_steps,
        "accepted_drafts": accepted_drafts,
        "proposed_drafts": proposed_drafts,
        "mean_accepted_per_step": round(accepted_drafts / max(1, target_steps), 3),
        "accept_rate": round(accepted_drafts / max(1, proposed_drafts), 4),
        "per_pos_accept": [
            round(pos_hits[j] / max(1, pos_trials[j]), 4) for j in range(num_draft)
        ],
        "tok_per_s": round(len(generated) / dec_s, 2),
        "wall_s": round(wall_s, 3),
        "finish": finish,
    }
