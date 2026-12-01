"""Real-weights Gate A + inference speed + worst-case training RAM smoke test."""

from __future__ import annotations

import gc
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm import load

from looped_gemma4 import LoopedGemma4, LoopGemma4Config
from train_loop_gemma4 import (
    _detect_thinking_stop_token_id,
    build_optimizer_groups,
    build_step_loss,
    encode_supervised,
    extract_topk_teacher,
    lr_at,
)


def _swap_usage() -> str:
    return subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()


def main() -> None:
    model_id = "mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit"
    t0 = time.time()
    base, tok = load(model_id)
    base.eval()
    print(f"Loaded {model_id} in {time.time() - t0:.1f}s", flush=True)
    print("eos_token_id:", tok.eos_token_id, "eos_token_ids:", tok.eos_token_ids)
    stop_tid = _detect_thinking_stop_token_id(tok)
    print("thinking stop token id (<channel|>):", stop_tid)

    sample = {
        "prompt": "What is 17 * 24?",
        "reasoning": "17 * 20 = 340 and 17 * 4 = 68, sum is 408.",
        "answer": "#### 408",
    }
    for think in (True, False):
        enc = encode_supervised(tok, sample, seq_len=512, enable_thinking=think)
        assert enc is not None, f"encode_supervised returned None for think={think}"
        ids, plen = enc
        print(f"--- encode_supervised(think={think}) len={ids.shape[1]} prompt_len={plen} ---")
        print(tok.decode(ids[0].tolist()))

    cfg = LoopGemma4Config(
        core_start=12,
        core_end=18,
        num_passes=3,
        mixer_rank=128,
        entry_rank=128,
        lora_rank=16,
        router_lora_rank=16,
        coda_lora_rank=16,
        coda_lora_layers=6,
    )
    model = LoopedGemma4(base, cfg)
    model.eval()
    tstate = model.trainable_state()
    n_params = model.num_trainable_parameters()
    print(f"trainable_params={n_params:,} (expected 14,030,624)")
    assert n_params == 14_030_624
    assert not any("experts.switch_glu" in k for k in tstate)

    # 1. Real-weights Gate A: T=1,2,3 bit-identity
    probe = mx.array([tok.encode("Explain why sky is blue in one sentence.")], dtype=mx.int32)
    ref = base(probe)
    mx.eval(ref)
    for T in (1, 2, 3):
        out = model(probe, num_passes=T, deep_supervision=False)
        mx.eval(out)
        diff = float((out - ref).abs().max().item())
        print(f"Real Gate A T={T}: max|dlogit|={diff:.3e}")
        assert diff == 0.0, f"Real Gate A failed at T={T}: {diff}"
    del ref, out
    mx.clear_cache()

    # 2. Single-stream 64-token inference speed at T=1 and T=3
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Solve 19 * 23 step by step."}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=True,
    )
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids.input_ids
    p_arr = mx.array([list(prompt_ids)], dtype=mx.int32)
    for T in (1, 3):
        cache = model.make_loop_cache(num_passes=T)
        t_pref = time.perf_counter()
        lg = model(p_arr, cache=cache, num_passes=T, deep_supervision=False)
        mx.eval(lg)
        pref_s = time.perf_counter() - t_pref
        nxt = mx.argmax(lg[:, -1:], axis=-1)
        t_dec = time.perf_counter()
        n_gen = 64
        for _ in range(n_gen):
            lg = model(nxt, cache=cache, num_passes=T, deep_supervision=False)
            nxt = mx.argmax(lg[:, -1:], axis=-1)
            mx.eval(nxt)
        dec_s = time.perf_counter() - t_dec
        print(
            f"Infer T={T}: prefill({p_arr.shape[1]} tok)={pref_s:.2f}s, "
            f"decode {n_gen} tok in {dec_s:.2f}s -> {n_gen / dec_s:.1f} tok/s"
        )
        del cache
        mx.clear_cache()

    # 3. Worst-case training memory & step-time check: seq_len=768, T=4, grad_accum=2
    model.train()
    mx.set_cache_limit(2 * 1024**3)
    mx.set_memory_limit(48 * 1024**3)
    mx.clear_cache()
    mx.reset_peak_memory()

    opt_groups = build_optimizer_groups(model, lr=1e-4, lora_lr=3e-5)
    loss_fn = build_step_loss(model, lam_kl=0.1, stop_token_id=stop_tid, lam_stop=0.05)
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    mx.random.seed(0)
    fake_ids = mx.random.randint(10, 50000, (1, 768), dtype=mx.int32)
    prompt_len = 128
    weights = [0.0, 0.0, 0.0, 1.0]

    for step in range(2):
        t_s = time.time()
        accum_grads = {k: mx.zeros_like(v) for k, v in model.trainable_state().items()}
        for _ in range(2):
            anchor, s0 = model.compute_stem(fake_ids)
            mx.eval(anchor, s0)
            ref_logits = model.head_from_core(
                s0, ablate_coda_lora=True, ckpt=False, logit_slice=slice(767 - 128, 767)
            )
            ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=64)
            ref_stop_lp = None
            if stop_tid is not None:
                rl_f32 = ref_logits.astype(mx.float32)
                ref_stop_lp = mx.stop_gradient(
                    rl_f32[..., stop_tid] - mx.logsumexp(rl_f32, axis=-1)
                )
            del ref_logits
            mx.eval(ref_idx, ref_top_lp, *([ref_stop_lp] if ref_stop_lp is not None else []))

            (loss, (_, kl_v)), grads = loss_and_grad(
                fake_ids, anchor, s0, prompt_len, weights, False, True, ref_idx, ref_top_lp, ref_stop_lp
            )
            flat_g = dict(tree_flatten(grads))
            mx.eval(loss, kl_v, *flat_g.values())
            for k, acc_g in accum_grads.items():
                if k in flat_g:
                    accum_grads[k] = acc_g + flat_g[k] * 0.5
            mx.eval(*accum_grads.values())
            mx.synchronize()
            del anchor, s0, grads, flat_g, ref_idx, ref_top_lp, ref_stop_lp
            mx.clear_cache()

        sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in accum_grads.values())
        gnorm = mx.sqrt(sq_sum)
        mx.eval(gnorm)
        gnorm_v = float(gnorm.item())
        loss_v = float(loss.item())
        scale = lr_at(step, 400)
        cur_p = model.trainable_state()
        upd = {}
        for _, keys, opt, base_lr in opt_groups:
            if not keys:
                continue
            opt.learning_rate = base_lr * scale
            upd.update(opt.apply_gradients({k: accum_grads[k] for k in keys}, {k: cur_p[k] for k in keys}))
        model.load_weights(list(upd.items()), strict=False)
        mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])
        mx.clear_cache()
        gc.collect()
        print(
            f"Train smoke step {step}: loss={loss_v:.4f} gnorm={gnorm_v:.3f} "
            f"sec={time.time() - t_s:.2f}s active={mx.get_active_memory() / 1e9:.2f}GB "
            f"peak={mx.get_peak_memory() / 1e9:.2f}GB swap=({_swap_usage()})",
            flush=True,
        )


if __name__ == "__main__":
    main()
