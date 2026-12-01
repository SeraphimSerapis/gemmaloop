"""Offline synthetic Gate A / B / C test suite for LoopedGemma4 (< 50 MB RAM, 0 downloads).

Gates:
  * Structural & Guards: macro-block alignment, k_eq_v full_attention (no v_proj),
    100% frozen routed experts, unwrap_lora() restoration.
  * Gate A: bit-identity against unmodified base at T=1 and step-0 T=2,3,4 on both
    float and mixed-precision (4-bit experts / 8-bit router+attn+mlp) synthetic models,
    plus bf16(-0.0) sign-bit preservation.
  * Gate B: autoregressive cached decode at T=3 past sliding_window=8 matches full
    uncached forwards (max |delta logit| < 1e-3, 100% argmax match) with active
    perturbed adapters and LoopCD-Hidden (omega=0.0 and omega=0.15).
  * Gate C: detached-stem (cache_prelude=True vs False) loss & gradient equivalence,
    zero non-finite / zero-grad trainable tensors (verifying router.proj receives
    gradients through 4-bit SwitchGLU + stop_gradient top-k), adapter save/load
    round-trip, and 10-step monotonic AdamW loss descent.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from looped_gemma4 import (
    CrossPassMixer,
    LoopedGemma4,
    LoopGemma4Config,
    WorkspaceEntry,
)
from train_loop_gemma4 import (
    build_optimizer_groups,
    build_step_loss,
    extract_topk_teacher,
    lr_at,
    make_synthetic_gemma4,
)


def _perturb_adapters(model: LoopedGemma4, scale: float = 0.05, seed: int = 19) -> None:
    mx.random.seed(seed)
    updates = []
    for k, v in model.trainable_state().items():
        if any(
            part in k
            for part in (
                "gamma",
                "mix_b",
                "entry_b",
                "lora_b",
                "delta_kappa",
                "dkappa_",
                "g_state",
                "g_mix",
                "pass_delta",
                "rem_delta",
                "residual_gates",
            )
        ):
            updates.append((k, (mx.random.normal(v.shape) * scale).astype(v.dtype)))
    model._mark_adapters_dirty()
    model.load_weights(updates, strict=False)
    mx.eval(model.trainable_parameters())


def test_structural_guards_and_unwrap():
    base = make_synthetic_gemma4(num_layers=18, quantize_mixed=True, seed=1)

    # Misaligned core_start / core_end (not aligned to 6-layer macro-block) must fail.
    with pytest.raises(ValueError, match="macro-block"):
        LoopedGemma4(base, LoopGemma4Config(core_start=5, core_end=11))
    with pytest.raises(ValueError, match="macro-block"):
        LoopedGemma4(base, LoopGemma4Config(core_start=6, core_end=11))

    cfg = LoopGemma4Config(
        core_start=6,
        core_end=12,
        num_passes=3,
        mixer_rank=32,
        entry_rank=32,
        lora_rank=8,
        router_lora_rank=8,
        coda_lora_rank=8,
        coda_lora_layers=3,
    )
    model = LoopedGemma4(base, cfg)
    tstate = model.trainable_state()

    # 1. All 8 routed experts remain 100% frozen.
    assert not any("experts.switch_glu" in k for k in tstate)
    # 2. Router proj LoRA is present in core layers.
    for i in range(6):
        assert f"core_steps.{i}.layer.router.proj.lora_a" in tstate
        assert f"core_steps.{i}.layer.router.proj.lora_b" in tstate
    # 3. Full-attention layer (core_steps.5 == layer 11) has k_eq_v=True (no v_proj).
    assert not hasattr(model.core_steps[5].layer.self_attn, "v_proj")
    assert "core_steps.5.layer.self_attn.v_proj.lora_a" not in tstate
    assert "core_steps.5.layer.self_attn.q_proj.lora_a" in tstate
    assert "core_steps.5.layer.self_attn.k_proj.lora_a" in tstate
    assert "core_steps.5.layer.self_attn.o_proj.lora_a" in tstate
    # Sliding layer (core_steps.0 == layer 6) has v_proj LoRA.
    assert "core_steps.0.layer.self_attn.v_proj.lora_a" in tstate

    # 4. unwrap_lora restores unmodified base attributes cleanly.
    model.unwrap_lora()
    for layer in base.layers:
        assert not hasattr(layer.self_attn.q_proj, "lora_a")
        assert not hasattr(layer.mlp.gate_proj, "lora_a")
        assert not hasattr(layer.router.proj, "lora_a")


@pytest.mark.parametrize("quantize_mixed", [False, True])
def test_gate_a_step0_bit_identity(quantize_mixed: bool):
    mx.reset_peak_memory()
    dtype = mx.bfloat16 if not quantize_mixed else mx.float32
    base = make_synthetic_gemma4(num_layers=18, quantize_mixed=quantize_mixed, dtype=dtype, seed=3)
    mx.random.seed(11)
    ids = mx.random.randint(0, 128, (1, 16), dtype=mx.int32)
    ref = base(ids)
    mx.eval(ref)

    for T in (1, 2, 3, 4):
        cfg = LoopGemma4Config(
            core_start=6,
            core_end=12,
            num_passes=T,
            mixer_rank=32,
            entry_rank=32,
            lora_rank=8,
            router_lora_rank=8,
            coda_lora_rank=8,
            coda_lora_layers=3,
        )
        model = LoopedGemma4(base, cfg)
        model.eval()
        out = model(ids, deep_supervision=False)
        mx.eval(out)
        diff = float((out - ref).abs().max().item())
        assert diff == 0.0, f"Gate A failed at T={T} (quant={quantize_mixed}): max|d|={diff}"

        if T == 3:
            # Perturbing adapters must still leave T=1 bit-identical to stock base.
            _perturb_adapters(model, scale=0.05)
            out_t1 = model(ids, num_passes=1, deep_supervision=False)
            mx.eval(out_t1)
            assert float((out_t1 - ref).abs().max().item()) == 0.0

        model.unwrap_lora()

    # Verify pristine WorkspaceEntry & CrossPassMixer preserve IEEE-754 bf16(-0.0) bits.
    entry = WorkspaceEntry(hidden=32, rank=8, max_extra_passes=3)
    mixer = CrossPassMixer(hidden=32, rank=8, max_extra_passes=3)
    entry.eval()
    mixer.eval()
    neg_zero = mx.array([[[-0.0] * 32]], dtype=mx.bfloat16)
    other = mx.ones((1, 1, 32), dtype=mx.bfloat16)
    e_out = entry(neg_zero, other, p_idx=0, rem_idx=1)
    m_out = mixer(neg_zero, other, p_idx=0, rem_idx=1)
    mx.eval(e_out, m_out)
    assert np.array_equal(np.array(e_out.view(mx.uint16)), np.array(neg_zero.view(mx.uint16)))
    assert np.array_equal(np.array(m_out.view(mx.uint16)), np.array(neg_zero.view(mx.uint16)))
    assert mx.get_peak_memory() < 50 * 1024 * 1024


@pytest.mark.parametrize("quantize_mixed,omega", [(False, 0.0), (True, 0.0), (True, 0.15)])
def test_gate_b_autoregressive_cache_parity_past_sliding_window(quantize_mixed: bool, omega: float):
    mx.reset_peak_memory()
    base = make_synthetic_gemma4(
        num_layers=18, sliding_window=8, quantize_mixed=quantize_mixed, dtype=mx.float32, seed=5
    )
    cfg = LoopGemma4Config(
        core_start=6,
        core_end=12,
        num_passes=3,
        mixer_rank=32,
        entry_rank=32,
        lora_rank=8,
        router_lora_rank=8,
        coda_lora_rank=8,
        coda_lora_layers=3,
        loop_cd_omega=omega,
    )
    model = LoopedGemma4(base, cfg)
    model.eval()
    _perturb_adapters(model, scale=0.05, seed=29)

    mx.random.seed(42)
    prompt = mx.random.randint(0, 128, (1, 6), dtype=mx.int32)

    def _run_parity(stream):
        cache = model.make_loop_cache(num_passes=3)
        assert len(cache) == 6 + 3 * 6 + 6
        with mx.stream(stream):
            logits = model(prompt, cache=cache)
            ref = model(prompt)
            mx.eval(logits, ref)

            diffs = [float((logits[:, -1] - ref[:, -1]).abs().max().item())]
            matches = [int(mx.argmax(logits[:, -1], -1).item() == mx.argmax(ref[:, -1], -1).item())]

            toks = [prompt]
            cur = logits[:, -1:]
            # Decode 12 more tokens -> total seq len 18 (> sliding_window=8)
            for _ in range(12):
                nxt = mx.argmax(cur, axis=-1)
                toks.append(nxt)
                prefix = mx.concatenate(toks, axis=1)
                logits = model(nxt, cache=cache)
                ref = model(prefix)
                mx.eval(logits, ref)
                diffs.append(float((logits[:, -1] - ref[:, -1]).abs().max().item()))
                matches.append(
                    int(mx.argmax(logits[:, -1], -1).item() == mx.argmax(ref[:, -1], -1).item())
                )
                cur = logits[:, -1:]
        return diffs, matches

    # CPU stream avoids M5 Metal reduced-precision GEMM vs FP32 GEMV drift (~5e-4/matmul)
    # and isolates exact cache/mask/RoPE/LoopCD parity.
    cpu_diffs, cpu_matches = _run_parity(mx.cpu)
    assert max(cpu_diffs) < 1e-4, f"Gate B CPU max|dlogit|={max(cpu_diffs):.3e} >= 1e-4"
    assert sum(cpu_matches) == len(cpu_matches), (
        f"CPU argmax mismatch: {sum(cpu_matches)}/{len(cpu_matches)}"
    )

    # Verify Metal GPU cached decode executes cleanly and stays within M5 GEMM-vs-GEMV tolerance.
    gpu_diffs, _ = _run_parity(mx.gpu)
    assert max(gpu_diffs) < 0.15, f"Gate B GPU max|dlogit|={max(gpu_diffs):.3e}"

    model.unwrap_lora()
    assert mx.get_peak_memory() < 50 * 1024 * 1024


@pytest.mark.parametrize("quantize_mixed", [False, True])
def test_gate_c_stem_equiv_router_grads_and_descent(quantize_mixed: bool, tmp_path):
    mx.reset_peak_memory()
    base = make_synthetic_gemma4(
        num_layers=18, sliding_window=8, quantize_mixed=quantize_mixed, dtype=mx.float32, seed=9
    )
    cfg = LoopGemma4Config(
        core_start=6,
        core_end=12,
        num_passes=3,
        mixer_rank=32,
        entry_rank=32,
        lora_rank=8,
        router_lora_rank=8,
        coda_lora_rank=8,
        coda_lora_layers=3,
        deep_supervision=True,
        grad_checkpoint=True,
    )
    model = LoopedGemma4(base, cfg)
    model.train()

    mx.random.seed(17)
    ids = mx.random.randint(0, 128, (1, 16), dtype=mx.int32)
    targets = mx.random.randint(0, 128, (1, 16), dtype=mx.int32)
    weights = [0.0, 0.25, 0.75]

    # 1. Detached stem equivalence: cache_prelude=False vs cache_prelude=True
    def _simple_ce_loss(m: LoopedGemma4, cache_prelude: bool):
        h_list = m.forward(
            ids,
            deep_supervision=True,
            cache_prelude=cache_prelude,
            decode_passes=[1, 2],
            skip_lm_head=True,
            cut_frozen=True,
        )
        total = mx.array(0.0, dtype=mx.float32)
        for p, hp in enumerate(h_list):
            if hp is None or weights[p] == 0.0:
                continue
            total = total + weights[p] * m.chunked_lm_ce_loss(hp, targets, chunk_size=16)
        return total

    vag = nn.value_and_grad(model, _simple_ce_loss)
    l_full, g_full = vag(model, False)
    l_stem, g_stem = vag(model, True)
    mx.eval(l_full, g_full, l_stem, g_stem)

    train_keys = set(model.trainable_state())
    gf = dict(tree_flatten(g_full))
    gs = dict(tree_flatten(g_stem))
    loss_diff = abs(float(l_full.item()) - float(l_stem.item()))
    grad_diff = max(float((gf[k] - gs[k]).abs().max().item()) for k in train_keys)
    assert loss_diff < 1e-5, f"Stem loss diff too large: {loss_diff}"
    assert grad_diff < 1e-4, f"Stem grad diff too large: {grad_diff}"

    # Verify step-0 non-zero gradients on WorkspaceEntry gates, CrossPassMixer gates, and router lora_b.
    assert float(gs["workspace_entry.g_state_base"].abs().max().item()) > 0.0
    assert float(gs["workspace_entry.g_mix_base"].abs().max().item()) > 0.0
    assert float(gs["core_steps.0.mixer.gamma"].abs().max().item()) > 0.0
    assert float(gs["core_steps.0.layer.router.proj.lora_b"].abs().max().item()) > 0.0

    # 2. Perturbed active path check with build_step_loss (CE + pass-0 KL retention):
    #    zero non-finite grads, zero dead trainable tensors, non-zero router grads.
    _perturb_adapters(model, scale=0.05, seed=31)
    anchor, s0 = model.compute_stem(ids)
    mx.eval(anchor, s0)
    ref_logits = model.head_from_core(
        s0, ablate_coda_lora=True, ckpt=False, logit_slice=slice(7, 15)
    )
    ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=32)
    mx.eval(ref_idx, ref_top_lp)

    loss_fn = build_step_loss(model, lam_kl=0.1, ce_chunk_size=16)
    step_vag = nn.value_and_grad(model, loss_fn)
    (l_step, _), grads = step_vag(
        ids, anchor, s0, 8, weights, False, True, ref_idx, ref_top_lp, None
    )
    flat_g = dict(tree_flatten(grads))
    mx.eval(l_step, *flat_g.values())

    zero_grads = []
    nonfinite = []
    for k in train_keys:
        g = flat_g[k]
        if not bool(mx.isfinite(g).all().item()):
            nonfinite.append(k)
        if float(g.abs().max().item()) == 0.0:
            zero_grads.append(k)
    assert not nonfinite, f"Non-finite grads: {nonfinite[:8]}"
    assert not zero_grads, f"Zero-grad trainable tensors: {zero_grads[:8]}"
    for i in range(6):
        assert float(flat_g[f"core_steps.{i}.layer.router.proj.lora_a"].abs().max().item()) > 0.0
        assert float(flat_g[f"core_steps.{i}.layer.router.proj.lora_b"].abs().max().item()) > 0.0

    # 3. save_adapters / load_adapters round-trip parity.
    ckpt_path = tmp_path / "adapter.safetensors"
    model.save_adapters(ckpt_path, extra={"step": 1, "T_max": 4})
    model.eval()
    logits_before = model(ids, num_passes=3, deep_supervision=False)
    mx.eval(logits_before)
    _perturb_adapters(model, scale=0.2, seed=99)
    model.load_adapters(ckpt_path, strict=True)
    logits_after = model(ids, num_passes=3, deep_supervision=False)
    mx.eval(logits_after)
    assert float((logits_before - logits_after).abs().max().item()) == 0.0

    # 4. 10-step AdamW monotonic loss descent.
    model.train()
    opt_groups = build_optimizer_groups(model, lr=1e-3, lora_lr=5e-4, weight_decay=0.01)
    losses = []
    for step in range(10):
        (loss, _), grads = step_vag(
            ids, anchor, s0, 8, weights, False, True, ref_idx, ref_top_lp, None
        )
        fg = dict(tree_flatten(grads))
        mx.eval(loss, *fg.values())
        losses.append(float(loss.item()))

        scale = lr_at(step, 10)
        cur_p = model.trainable_state()
        upd = {}
        for _, keys, opt, base_lr in opt_groups:
            if not keys:
                continue
            opt.learning_rate = base_lr * scale
            upd.update(
                opt.apply_gradients(
                    {k: fg[k] for k in keys},
                    {k: cur_p[k] for k in keys},
                )
            )
        model.load_weights(list(upd.items()), strict=False)
        mx.eval(
            model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys]
        )

    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Loss not strictly decreasing at step {i}: {losses}"
    assert losses[-1] < losses[0] * 0.85

    model.unwrap_lora()
    assert mx.get_peak_memory() < 50 * 1024 * 1024
