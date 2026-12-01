"""Zero-shot oracle verification of ``Gemma4AssistantModel`` against Stock T=1 and Looped T=3."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from mlx_lm import load

from gemma4_assistant import load_gemma4_assistant
from looped_gemma4 import LoopedGemma4, LoopGemma4Config
from speculative_gemma4 import speculative_generate
from train_loop_gemma4 import _unwrap_template_ids


def _check_m_gt_1_consistent(
    backbone: LoopedGemma4,
    prompt_ids: list[int],
    generated: list[int],
    *,
    T: int,
    omega: float,
) -> bool:
    """Verify speculative tokens match an uncached M>1 forward pass over the full sequence."""
    if not generated:
        return True
    backbone.cfg.num_passes = T
    backbone.cfg.loop_cd_omega = omega
    full = mx.array([prompt_ids + generated[:-1]], dtype=mx.int32)
    lg_full = backbone(full, num_passes=T, deep_supervision=False)
    preds = [int(x) for x in mx.argmax(lg_full[0, len(prompt_ids) - 1 :], axis=-1).tolist()]
    return preds == generated


def _greedy_ref(backbone: LoopedGemma4, prompt_ids: list[int], *, T: int, omega: float, n_tok: int, eos_ids: set[int]) -> tuple[list[int], float]:
    backbone.cfg.num_passes = T
    backbone.cfg.loop_cd_omega = omega
    cache = backbone.make_loop_cache(num_passes=T)
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    lg = backbone(p_arr, cache=cache, num_passes=T, deep_supervision=False)
    nxt = mx.argmax(lg[:, -1:], axis=-1)
    mx.eval(nxt)
    out = [int(nxt.item())]
    if out[0] in eos_ids:
        return [], 0.0
    t0 = time.perf_counter()
    for _ in range(n_tok - 1):
        lg = backbone(nxt, cache=cache, num_passes=T, deep_supervision=False)
        nxt = mx.argmax(lg[:, -1:], axis=-1)
        mx.eval(nxt)
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        out.append(tid)
    dt = max(1e-6, time.perf_counter() - t0)
    del cache
    mx.clear_cache()
    return out, len(out) / dt


def main() -> None:
    ckpt = Path("runs/pilot_gemma4_v1/ckpt_400.safetensors")
    meta = json.loads(ckpt.with_suffix(".json").read_text())
    cfg = LoopGemma4Config.from_metadata(meta, num_passes=3, loop_cd_omega=0.0)

    assistant, _ = load_gemma4_assistant("google/gemma-4-26B-A4B-it-assistant")
    print("Loaded google/gemma-4-26B-A4B-it-assistant strictly.")

    base, tok = load("mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    base.eval()
    backbone = LoopedGemma4(base, cfg)
    backbone.load_adapters(ckpt, strict=True)
    backbone.eval()

    eos_ids = set(tok.eos_token_ids or [tok.eos_token_id])
    prompts = [
        "Solve: A store sells notebooks for $3 each and pens for $1.50 each. If Maya buys 4 notebooks and 6 pens, how much does she spend in total?",
        "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters.",
    ]
    prompt_id_lists = [
        _unwrap_template_ids(
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=True,
            )
        )
        for p in prompts
    ]

    # 1. Check parallel step-1 top-1 draft agreement on Stock T=1 generated response tokens
    #    with key_shift=0, offset=1 (matching HuggingFace Gemma4AssistantCandidateGenerator).
    p0 = prompt_id_lists[0]
    ref0_64, _ = _greedy_ref(backbone, p0, T=1, omega=0.0, n_tok=64, eos_ids=eos_ids)
    seq_ids = mx.array([p0 + ref0_64], dtype=mx.int32)
    t_logits, t_hid, skv = backbone(
        seq_ids, num_passes=1, deep_supervision=False, return_hidden=True, return_shared_kv=True
    )
    mx.eval(t_logits, t_hid, *[x for kv in skv.values() for x in kv])
    L = int(seq_ids.shape[1])
    emb_next = backbone.embed_tokens(seq_ids[:, 1:-1]) * backbone.embed_scale
    inp = mx.concatenate([emb_next, t_hid[:, :-2, :]], axis=-1)
    q_len = int(inp.shape[1])
    target_tok = mx.argmax(t_logits[:, 1:-1, :], axis=-1)  # predicts t_{r+2}
    p_len = len(p0)
    masks = assistant.make_parallel_masks(
        q_len,
        int(skv["full_attention"][0].shape[2]),
        int(skv["sliding_attention"][0].shape[2]),
        backbone.window_size,
        key_shift=0,
    )
    _, a_lg = assistant(inp, skv, offset=1, masks=masks)
    a_pred = mx.argmax(a_lg, axis=-1)
    mx.eval(a_pred, target_tok)
    all_agree = float((a_pred == target_tok).astype(mx.float32).mean().item())
    resp_agree = float(
        (a_pred[:, p_len - 1 :] == target_tok[:, p_len - 1 :]).astype(mx.float32).mean().item()
    )
    print(
        f"Zero-shot T=1 parallel top-1 agreement (key_shift=0, offset=1): "
        f"all={all_agree:.3f} resp={resp_agree:.3f} (q_len={q_len}, L={L})"
    )
    assert resp_agree >= 0.80, f"Expected Stock T=1 response agreement >= 0.80, got {resp_agree:.3f}"

    # 2. Speculative generation oracle on Stock T=1 and Looped T=3 + LoopCD
    for label, T, omega in [("Stock T=1", 1, 0.0), ("Looped T=3+CD (zero-shot)", 3, 0.15)]:
        for idx, p_ids in enumerate(prompt_id_lists):
            ref, ref_tps = _greedy_ref(backbone, p_ids, T=T, omega=omega, n_tok=64, eos_ids=eos_ids)
            spec, stats = speculative_generate(
                backbone,
                assistant,
                p_ids,
                num_passes=T,
                omega=omega,
                max_tokens=64,
                eos_ids=eos_ids,
                num_draft=4,
            )
            m_gt_1_consistent = _check_m_gt_1_consistent(
                backbone, p_ids, spec, T=T, omega=omega
            )
            m1_exact = spec == ref
            print(
                f"[{label}] prompt#{idx}: m_gt_1_consistent={m_gt_1_consistent} m1_exact={m1_exact} "
                f"len={len(spec)} mean_acc={stats['mean_accepted_per_step']:.3f} "
                f"per_pos={stats['per_pos_accept']} ref={ref_tps:.1f} tok/s -> spec={stats['tok_per_s']:.1f} tok/s"
            )
            assert m_gt_1_consistent, f"M>1 consistency mismatch on {label} prompt#{idx}!"


if __name__ == "__main__":
    main()
