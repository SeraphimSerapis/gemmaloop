"""Offline synthetic unit tests for Gemma4AssistantModel & lossless speculative decoding."""

from __future__ import annotations

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten

from gemma4_assistant import (
    AssistantModelArgs,
    Gemma4AssistantModel,
    attach_assistant_calibration_adapters,
    export_merged_assistant,
    load_gemma4_assistant,
)
from looped_gemma4 import LoopedGemma4, LoopGemma4Config
from speculative_gemma4 import speculative_generate
from train_loop_gemma4 import lr_at, make_synthetic_gemma4


def _make_tiny_assistant(
    *,
    backbone_hidden: int = 64,
    hidden_size: int = 32,
    vocab_size: int = 128,
    sliding_window: int = 8,
    seed: int = 11,
) -> Gemma4AssistantModel:
    tc = {
        "model_type": "gemma4_text",
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 4,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 2,
        "head_dim": 16,
        "global_head_dim": 32,
        "sliding_window": sliding_window,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 2048,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "vocab_size": vocab_size,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    }
    args = AssistantModelArgs(
        backbone_hidden_size=backbone_hidden,
        use_ordered_embeddings=False,
        vocab_size=vocab_size,
        text_config=tc,
    )
    mx.random.seed(seed)
    m = Gemma4AssistantModel(args)
    updates = []
    for k, v in tree_flatten(m.parameters()):
        if "norm" in k and k.endswith(".weight"):
            updates.append((k, (1.0 + mx.random.normal(v.shape) * 0.05).astype(mx.float32)))
        elif k.endswith("layer_scalar"):
            updates.append((k, mx.ones(v.shape, dtype=mx.float32)))
        else:
            updates.append((k, (mx.random.normal(v.shape) * 0.05).astype(mx.float32)))
    m.load_weights(updates, strict=False)
    mx.eval(m.parameters())
    m.eval()
    return m


def test_assistant_parallel_vs_single_step_parity():
    mx.reset_peak_memory()
    base = make_synthetic_gemma4(
        num_layers=18, hidden_size=64, sliding_window=8, quantize_mixed=True, seed=7
    )
    backbone = LoopedGemma4(
        base,
        LoopGemma4Config(core_start=6, core_end=12, num_passes=3, mixer_rank=32, entry_rank=32, lora_rank=8, router_lora_rank=8, coda_lora_rank=8, coda_lora_layers=3),
    )
    backbone.eval()
    assistant = _make_tiny_assistant(backbone_hidden=64, hidden_size=32, vocab_size=128, sliding_window=8)

    mx.random.seed(3)
    ids = mx.random.randint(0, 128, (1, 14), dtype=mx.int32)
    _, hid, skv = backbone(ids, num_passes=3, deep_supervision=False, return_hidden=True, return_shared_kv=True)
    mx.eval(hid, *[x for kv in skv.values() for x in kv])

    emb_in = backbone.embed_tokens(ids[:, 1:-1]) * backbone.embed_scale
    inp = mx.concatenate([emb_in, hid[:, :-2, :]], axis=-1)
    q_len = int(inp.shape[1])
    masks = assistant.make_parallel_masks(
        q_len,
        int(skv["full_attention"][0].shape[2]),
        int(skv["sliding_attention"][0].shape[2]),
        sliding_window=8,
        key_shift=1,
    )
    #Wait: row r corresponds to ids[:, r+1] (position r+1), so key_shift=1!
    with mx.stream(mx.cpu):
        _, par_logits = assistant(inp, skv, offset=1, masks=masks)
        # Single-step at r = q_len - 1 (position pos = 1 + r)
        r = q_len - 1
        pos = 1 + r
        skv_r = {
            "full_attention": (skv["full_attention"][0][:, :, : pos + 1, :], skv["full_attention"][1][:, :, : pos + 1, :]),
            "sliding_attention": (
                skv["sliding_attention"][0][:, :, max(0, pos + 1 - 8) : pos + 1, :],
                skv["sliding_attention"][1][:, :, max(0, pos + 1 - 8) : pos + 1, :],
            ),
        }
        _, step_logits = assistant(inp[:, r : r + 1, :], skv_r, offset=pos, masks=None)
        mx.eval(par_logits, step_logits)
    diff = float((par_logits[:, -1, :] - step_logits[:, 0, :]).abs().max().item())
    assert diff < 1e-4, f"Parallel vs single-step assistant parity diff={diff}"
    backbone.unwrap_lora()
    assert mx.get_peak_memory() < 50 * 1024 * 1024


def test_speculative_lossless_greedy_past_sliding_window():
    mx.reset_peak_memory()
    base = make_synthetic_gemma4(
        num_layers=18, hidden_size=64, sliding_window=8, quantize_mixed=True, seed=13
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
        loop_cd_omega=0.15,
    )
    backbone = LoopedGemma4(base, cfg)
    backbone.eval()
    assistant = _make_tiny_assistant(backbone_hidden=64, hidden_size=32, vocab_size=128, sliding_window=8)

    prompt = [5, 17, 42, 88, 9, 101]
    # Run on CPU stream to isolate exact cache/rollback parity from M5 Metal
    # reduced-precision M>1 GEMM vs M=1 GEMV drift on tiny random Gaussian logits.
    with mx.stream(mx.cpu):
        # Non-speculative greedy baseline (22 tokens -> total seq 28 > sliding_window=8)
        cache = backbone.make_loop_cache(num_passes=3)
        lg = backbone(
            mx.array([prompt], dtype=mx.int32), cache=cache, num_passes=3, deep_supervision=False
        )
        nxt = mx.argmax(lg[:, -1:], axis=-1)
        mx.eval(nxt)
        ref_tokens = [int(nxt.item())]
        for _ in range(21):
            lg = backbone(nxt, cache=cache, num_passes=3, deep_supervision=False)
            nxt = mx.argmax(lg[:, -1:], axis=-1)
            mx.eval(nxt)
            ref_tokens.append(int(nxt.item()))

        spec_tokens, stats = speculative_generate(
            backbone,
            assistant,
            prompt,
            num_passes=3,
            omega=0.15,
            max_tokens=22,
            eos_ids={1},
            num_draft=4,
        )
    assert spec_tokens == ref_tokens, f"Lossless mismatch: {spec_tokens} != {ref_tokens}"
    assert stats["total_tokens"] == 22
    backbone.unwrap_lora()
    assert mx.get_peak_memory() < 50 * 1024 * 1024


def test_assistant_calibration_descent_and_export(tmp_path):
    mx.reset_peak_memory()
    base = make_synthetic_gemma4(
        num_layers=18, hidden_size=64, sliding_window=8, quantize_mixed=True, seed=21
    )
    backbone = LoopedGemma4(
        base,
        LoopGemma4Config(core_start=6, core_end=12, num_passes=3, mixer_rank=32, entry_rank=32, lora_rank=8, router_lora_rank=8, coda_lora_rank=8, coda_lora_layers=3, loop_cd_omega=0.15),
    )
    backbone.eval()
    assistant = _make_tiny_assistant(backbone_hidden=64, hidden_size=32, vocab_size=128, sliding_window=8)

    n_train = attach_assistant_calibration_adapters(assistant, rank=4, alpha=8.0)
    assert n_train > 0
    assert "model.embed_tokens.weight" not in dict(tree_flatten(assistant.trainable_parameters()))
    assistant.train()

    mx.random.seed(99)
    ids = mx.random.randint(0, 128, (1, 16), dtype=mx.int32)
    t_logits, t_hid, skv = backbone(
        ids, num_passes=3, deep_supervision=False, return_hidden=True, return_shared_kv=True
    )
    t_hid = mx.stop_gradient(t_hid)
    skv = {k: (mx.stop_gradient(v[0]), mx.stop_gradient(v[1])) for k, v in skv.items()}
    tgt1 = mx.stop_gradient(ids[:, 2:])
    tgt2 = mx.stop_gradient(ids[:, 3:])
    mx.eval(t_logits, t_hid, *[x for kv in skv.values() for x in kv])

    emb1 = mx.stop_gradient(backbone.embed_tokens(ids[:, 1:-1]) * backbone.embed_scale)
    emb2 = mx.stop_gradient(backbone.embed_tokens(ids[:, 2:-1]) * backbone.embed_scale)
    q1 = int(tgt1.shape[1])
    q2 = int(tgt2.shape[1])
    masks1 = assistant.make_parallel_masks(q1, 16, 16, 8, key_shift=1)
    masks2 = assistant.make_parallel_masks(q2, 16, 16, 8, key_shift=1)

    def _calib_loss(m: Gemma4AssistantModel):
        inp1 = mx.concatenate([emb1, t_hid[:, :-2, :]], axis=-1)
        h_d1, norm1 = m(inp1, skv, offset=1, masks=masks1, return_normed=True)
        lg1 = m.project_logits(norm1)
        ce1 = nn.losses.cross_entropy(lg1.reshape(-1, lg1.shape[-1]), tgt1.reshape(-1)).mean()

        inp2 = mx.concatenate([emb2, h_d1[:, :-1, :]], axis=-1)
        _, norm2 = m(inp2, skv, offset=2, masks=masks2, return_normed=True)
        lg2 = m.project_logits(norm2)
        ce2 = nn.losses.cross_entropy(lg2.reshape(-1, lg2.shape[-1]), tgt2.reshape(-1)).mean()
        return ce1 + 0.35 * ce2

    vag = nn.value_and_grad(assistant, _calib_loss)
    opt = optim.AdamW(learning_rate=2e-3, weight_decay=0.0)
    opt.init(assistant.trainable_parameters())
    losses = []
    for step in range(5):
        loss, grads = vag(assistant)
        fg = dict(tree_flatten(grads))
        mx.eval(loss, *fg.values())
        if step == 0:
            # Both pre_projection and post_projection (via 2-step loss) must get non-zero grads!
            assert float(fg["pre_projection.weight"].abs().max().item()) > 0.0
            assert float(fg["post_projection.weight"].abs().max().item()) > 0.0
            assert float(fg["model.layers.0.self_attn.q_proj.lora_b"].abs().max().item()) > 0.0
        losses.append(float(loss.item()))
        opt.learning_rate = 2e-3 * lr_at(step, 5)
        opt.update(assistant, grads)
        mx.eval(assistant.trainable_parameters(), opt.state)

    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Assistant calibration loss did not decrease: {losses}"

    # Verify export_merged_assistant round-trip
    assistant.eval()
    inp_test = mx.concatenate([emb1, t_hid[:, :-2, :]], axis=-1)
    h_pre, lg_pre = assistant(inp_test, skv, offset=1, masks=masks1)
    mx.eval(h_pre, lg_pre)

    exp_dir = tmp_path / "merged_assistant"
    export_merged_assistant(assistant, exp_dir)
    reloaded, _ = load_gemma4_assistant(exp_dir)
    h_post, lg_post = reloaded(inp_test, skv, offset=1, masks=masks1)
    mx.eval(h_post, lg_post)
    assert float((lg_pre - lg_post).abs().max().item()) < 5e-2  # BF16 cast tolerance
    backbone.unwrap_lora()
    assert mx.get_peak_memory() < 50 * 1024 * 1024
