"""Frozen-trunk recurrent-depth adapter wrapper for Gemma 4 MoE (``gemma4`` / ``gemma4_text``).

Ports Jason Titus's ``gated_workspace`` recurrent-depth architecture from
``loopedqwen`` to ``google/gemma-4-26B-A4B-it`` (30 layers arranged as 5 macro-blocks
of ``5x sliding_attention + 1x full_attention``):

    prelude  layers  0..11   (2 macro-blocks, run once, frozen)
    core     layers 12..17   (1 macro-block, run T times; or 12..23 for 2 macro-blocks)
    coda     layers 18..29   (2 macro-blocks, run once, frozen + optional LoRA)

Trainable surface (all 128 routed experts in ``experts.switch_glu`` remain 100% frozen):
  1. Zero-initialized, RMS-matched ``WorkspaceEntry`` + per-layer ``CrossPassMixer``
     conditioned on ``(pass_idx, remaining_passes)``.
  2. Pass-conditioned ``LoRALinear`` inside core on ``self_attn.{q,k,v,o}_proj``
     (skipping absent ``v_proj`` on ``attention_k_eq_v`` full-attention layers),
     shared expert ``mlp.{gate,up,down}_proj``, and MoE router ``router.proj``.
  3. Optional unconditioned ``LoRALinear`` on early coda layers.
"""

from __future__ import annotations

import inspect
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx.nn.utils import checkpoint as checkpoint_module
from mlx.utils import tree_flatten
from mlx_lm.models import gemma4_text
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache, RotatingKVCache


def _linear_dims(mod: nn.Module) -> tuple[int, int]:
    """Infer ``(in_dims, out_dims)`` from ``nn.Linear`` or ``nn.QuantizedLinear``."""
    out_dims = int(mod.weight.shape[0])
    bits = getattr(mod, "bits", None)
    if bits is not None:
        in_dims = (int(mod.weight.shape[1]) * 32) // int(bits)
    else:
        in_dims = int(mod.weight.shape[1])
    return in_dims, out_dims


def _rms_match(src: mx.array, ref: mx.array, eps: float = 1e-6) -> mx.array:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    src_rms = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + eps)
    return src * (ref_rms / src_rms)


def _ensure_router_stop_gradient(layers: Sequence[nn.Module]) -> None:
    """Ensure every MoE router wraps ``top_k_indices`` in ``mx.stop_gradient``.

    In older MLX/mlx-lm builds, ``ArgPartition::vjp`` produces zeros rather than
    cutting the tape, causing ``GatherQMM::vjp`` to raise on non-differentiable
    indices. ``mlx-lm>=0.32`` already applies ``mx.stop_gradient``; this guard
    verifies it and installs a safe subclass wrapper if absent.
    """
    patched_types: dict[type, type] = {}
    for layer in layers:
        router = getattr(layer, "router", None)
        if router is None:
            continue
        r_cls = type(router)
        if r_cls in patched_types:
            router.__class__ = patched_types[r_cls]
            continue
        try:
            src = inspect.getsource(r_cls.__call__)
        except (OSError, TypeError):
            src = ""
        if "stop_gradient" in src:
            continue

        class _SafeRouter(r_cls):  # type: ignore[valid-type, misc]
            def __call__(self, x: mx.array):
                x_norm = mx.fast.rms_norm(x, self.scale * self._root_size, self.eps)
                expert_scores = self.proj(x_norm)
                top_k_indices = mx.argpartition(
                    expert_scores, kth=-self.config.top_k_experts, axis=-1
                )
                top_k_indices = mx.stop_gradient(top_k_indices[..., -self.config.top_k_experts :])
                top_k_weights = mx.take_along_axis(expert_scores, top_k_indices, axis=-1)
                top_k_weights = mx.softmax(top_k_weights, axis=-1)
                top_k_weights = top_k_weights * self.per_expert_scale[top_k_indices]
                return top_k_indices, top_k_weights

        patched_types[r_cls] = _SafeRouter
        router.__class__ = _SafeRouter


def _macro_block_size(layer_types: Sequence[str]) -> int:
    """Infer macro-block stride from ``layer_types`` (6 for Gemma 4's 5 sliding + 1 full)."""
    full_indices = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    if not full_indices:
        return 1
    first = full_indices[0] + 1
    if len(full_indices) > 1:
        diffs = {b - a for a, b in itertools.pairwise(full_indices)}
        if len(diffs) == 1 and first == next(iter(diffs)):
            return first
    return first


@dataclass
class LoopGemma4Config:
    core_start: int = 12
    core_end: int = 18
    num_passes: int = 2
    mode: str = "gated_workspace"  # "gated_workspace" | "anchor_reset" | "residual_refine"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"  # "routing_and_out" | "out_only"
    lora_moe_router: bool = True
    router_lora_rank: int = 16
    coda_lora_rank: int = 16
    coda_lora_layers: int = 6
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    deep_supervision: bool = True
    grad_checkpoint: bool = True
    max_passes: int = 8
    t_max: int | None = None
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"  # "prev" (m_{T-2}) | "first" (m_0)
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True

    def __post_init__(self):
        if self.core_start <= 0 or self.core_start >= self.core_end:
            raise ValueError("require 0 < core_start < core_end")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if self.mode not in ("gated_workspace", "anchor_reset", "residual_refine"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.lora_targets not in ("routing_and_out", "out_only"):
            raise ValueError(f"unknown lora_targets {self.lora_targets!r}")
        if self.loop_cd_ref not in ("prev", "first"):
            raise ValueError(f"unknown loop_cd_ref {self.loop_cd_ref!r}")
        if self.num_passes > self.max_passes:
            raise ValueError("num_passes exceeds max_passes")
        if self.max_passes < 2:
            raise ValueError("max_passes must be >= 2")

    @property
    def max_trained_slot(self) -> int | None:
        if self.t_max is not None and int(self.t_max) >= 2:
            return max(0, int(self.t_max) - 2)
        return None

    @classmethod
    def from_metadata(cls, meta: dict, **overrides) -> LoopGemma4Config:
        raw_lc = meta.get("loop_config")
        lc = dict(raw_lc) if isinstance(raw_lc, dict) else dict(meta)
        raw_tmax = lc.pop("T_max", None)
        if raw_tmax is None and "T_max" in meta:
            raw_tmax = meta["T_max"]
        if raw_tmax is not None and lc.get("t_max") is None:
            lc["t_max"] = int(raw_tmax)
        lc.update(overrides)
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in lc.items() if k in valid_fields}
        return cls(**filtered)


class LoRALinear(nn.Module):
    """Frozen (possibly quantized) linear + rank-r delta with ``B = 0`` init.

    Supports pure-tensor ``(p_idx, rem_idx)`` rank modulation so deeper passes
    can specialize under ``mlx.nn.utils.checkpoint`` recomputation.
    """

    def __init__(
        self,
        base: nn.Module,
        in_dims: int,
        out_dims: int,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        fp32_eval: bool = False,
    ):
        super().__init__()
        self.base = base
        eff_rank = min(rank, in_dims, out_dims) if rank > 0 else 0
        self.rank = eff_rank
        self.scale = (
            (alpha / float(eff_rank))
            if (eff_rank > 0 and alpha > 0.0)
            else (1.0 if eff_rank > 0 else 0.0)
        )
        self.fp32_eval = bool(fp32_eval)
        self.lora_a = (mx.random.normal((eff_rank, in_dims)) * (1.0 / math.sqrt(in_dims))).astype(
            mx.float32
        )
        self.lora_b = mx.zeros((out_dims, eff_rank), dtype=mx.float32)
        self.has_pass_gates = bool(max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
            self.rem_delta = mx.zeros((max_extra_passes, eff_rank), dtype=mx.float32)
        self._active = True
        self._p_idx: int | None = None
        self._rem_idx: int | None = None
        self._max_slot: int | None = None

    def set_active(self, active: bool) -> None:
        self._active = active

    def _clamp_slot(self, idx: int) -> int:
        cap = int(self.pass_delta.shape[0]) - 1
        if self._max_slot is not None:
            cap = min(cap, max(0, int(self._max_slot)))
        return max(0, min(int(idx), cap))

    def set_pass_context(
        self,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> None:
        self._p_idx = int(p_idx) if p_idx is not None else None
        self._rem_idx = int(rem_idx) if rem_idx is not None else None
        self._max_slot = int(max_slot) if max_slot is not None else None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if not self._active or self.rank <= 0:
            return y

        if self.training or self.fp32_eval:
            h = x.astype(mx.float32) @ self.lora_a.T
            if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
                pi = self._clamp_slot(self._p_idx)
                ri = self._clamp_slot(self._rem_idx)
                gate = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
                h = h * gate
            delta = h @ self.lora_b.T
            if self.scale != 1.0:
                delta = delta * self.scale
            return y + delta.astype(y.dtype)

        dt = x.dtype
        h = x @ self.lora_a.astype(dt).T
        if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
            pi = self._clamp_slot(self._p_idx)
            ri = self._clamp_slot(self._rem_idx)
            gate = (1.0 + self.pass_delta[pi] + self.rem_delta[ri]).astype(dt)
            h = h * gate
        delta = h @ (self.lora_b * self.scale).astype(dt).T
        return y + delta


class WorkspaceEntry(nn.Module):
    """Zero-init RMS-matched anchor-grounded recurrent entry gate for pass ``p >= 1``.

    At init, ``g_state = 0`` and ``g_mix = 0``, so ``x_0^(p) == anchor`` bit-identically
    (including IEEE-754 ``bf16(-0.0)`` via the pristine eval fast path), while
    ``s_hat - anchor != 0`` and ``entry_b != 0`` give non-zero step-0 gradients.
    """

    def __init__(self, hidden: int, rank: int, max_extra_passes: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.norm_s = nn.RMSNorm(hidden, eps=self.eps)
        self.norm_a = nn.RMSNorm(hidden, eps=self.eps)
        eff_rank = min(rank, hidden)
        self.entry_a = (
            mx.random.normal((eff_rank, hidden * 2)) * (1.0 / math.sqrt(hidden * 2))
        ).astype(mx.float32)
        self.entry_b = (mx.random.normal((hidden, eff_rank)) * 1e-3).astype(mx.float32)

        self.g_state_base = mx.zeros((hidden,), dtype=mx.float32)
        self.g_mix_base = mx.zeros((hidden,), dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.g_state_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.g_mix_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.g_mix_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
        object.__setattr__(self, "_pristine_zero_init", True)

    def mark_dirty(self) -> None:
        object.__setattr__(self, "_pristine_zero_init", False)

    def update(self, parameters: dict, strict: bool = True):
        self.mark_dirty()
        return super().update(parameters, strict=strict)

    def __call__(
        self,
        anchor: mx.array,
        s_prev: mx.array,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> mx.array:
        if not self.training and self._pristine_zero_init:
            return anchor
        af = anchor.astype(mx.float32)
        sf = s_prev.astype(mx.float32)
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = _rms_match(ns, af, eps=self.eps)

        cat = mx.concatenate([ns, na], axis=-1)
        delta = (cat @ self.entry_a.T) @ self.entry_b.T

        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.g_state_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]

        gs_eff = mx.tanh(gs)
        out = af + gs_eff * (s_hat - af) + gm * delta
        return out.astype(anchor.dtype)


class CrossPassMixer(nn.Module):
    """Zero-initialized FP32 low-rank cross-pass message from pass ``p - 1``."""

    def __init__(self, hidden: int, rank: int, max_extra_passes: int = 0, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.RMSNorm(hidden, eps=float(eps))
        eff_rank = min(rank, hidden)
        self.mix_a = (mx.random.normal((eff_rank, hidden)) * (1.0 / math.sqrt(hidden))).astype(
            mx.float32
        )
        self.mix_b = (mx.random.normal((hidden, eff_rank)) * 1e-3).astype(mx.float32)
        self.gamma = mx.zeros((hidden,), dtype=mx.float32)
        self.delta_kappa = mx.zeros((hidden,), dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.gamma_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.gamma_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.dkappa_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.dkappa_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
        object.__setattr__(self, "_pristine_zero_init", True)

    def mark_dirty(self) -> None:
        object.__setattr__(self, "_pristine_zero_init", False)

    def update(self, parameters: dict, strict: bool = True):
        self.mark_dirty()
        return super().update(parameters, strict=strict)

    def __call__(
        self,
        x: mx.array,
        m_prev: mx.array,
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
    ) -> mx.array:
        if not self.training and self._pristine_zero_init:
            return x
        u = self.norm(m_prev.astype(mx.float32))
        delta = (u @ self.mix_a.T) @ self.mix_b.T
        xf = x.astype(mx.float32)
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.gamma_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        out = xf + dk * xf + g * delta
        return out.astype(x.dtype)


class Gemma4CoreStep(nn.Module):
    """One Gemma 4 core layer for pass ``p >= 1`` (checkpoint-recompute safe)."""

    def __init__(self, layer: nn.Module, mixer: CrossPassMixer, loras: list[LoRALinear]):
        super().__init__()
        self.layer = layer
        self.mixer = mixer
        # Leading underscore keeps LoRA refs out of child parameter walk (owned on layer).
        object.__setattr__(self, "_loras", list(loras))

    def bind_pass_context(
        self, p_idx: int | None, rem_idx: int | None, max_slot: int | None = None
    ) -> None:
        for lora in self._loras:
            lora.set_pass_context(p_idx, rem_idx, max_slot=max_slot)

    def __call__(
        self,
        x: mx.array,
        m_prev: mx.array,
        p_idx: int,
        rem_idx: int,
        sliding_mask: Any | None = None,
        full_mask: Any | None = None,
        cache: Any | None = None,
        max_slot: int | None = None,
    ) -> mx.array:
        self.bind_pass_context(p_idx, rem_idx, max_slot=max_slot)
        mask = sliding_mask if self.layer.layer_type == "sliding_attention" else full_mask
        mixed = self.mixer(x, m_prev, p_idx, rem_idx, max_slot=max_slot)
        h, _, _ = self.layer(mixed, mask=mask, cache=cache)
        return h


class LoopedGemma4(nn.Module):
    """Recurrent-depth adapter wrapper around ``mlx_lm.models.gemma4`` / ``gemma4_text``."""

    def __init__(self, base: nn.Module, cfg: LoopGemma4Config):
        super().__init__()
        base.freeze()
        self.cfg = cfg
        object.__setattr__(self, "_base_ref", base)

        lm = base.language_model if hasattr(base, "language_model") else base
        text = lm.model
        self.args = lm.args
        self.embed_tokens = text.embed_tokens
        self.embed_scale = float(text.embed_scale)
        self.norm = text.norm
        self.lm_head = getattr(lm, "lm_head", None)
        self.tie_word_embeddings = bool(lm.tie_word_embeddings)
        self.final_logit_softcapping = lm.final_logit_softcapping
        self.window_size = int(text.window_size)
        self.mtp_hidden_state_mode: str = "post_norm"

        if getattr(self.args, "num_kv_shared_layers", 0) != 0:
            raise ValueError(
                f"LoopedGemma4 requires num_kv_shared_layers=0 (got {self.args.num_kv_shared_layers})"
            )
        if getattr(self.args, "hidden_size_per_layer_input", 0) != 0:
            raise ValueError(
                "LoopedGemma4 requires hidden_size_per_layer_input=0 "
                f"(got {self.args.hidden_size_per_layer_input})"
            )

        n_total = len(text.layers)
        layer_types = list(self.args.layer_types)
        block_stride = _macro_block_size(layer_types)
        if not (0 < cfg.core_start < cfg.core_end < n_total):
            raise ValueError(
                f"require 0 < core_start < core_end < {n_total} (got {cfg.core_start}..{cfg.core_end})"
            )
        if (
            cfg.core_start % block_stride != 0
            or cfg.core_end % block_stride != 0
            or layer_types[cfg.core_start - 1] != "full_attention"
            or layer_types[cfg.core_end - 1] != "full_attention"
        ):
            raise ValueError(
                f"core_start={cfg.core_start}..core_end={cfg.core_end} must align to "
                f"{block_stride}-layer macro-blocks ending in full_attention"
            )

        _ensure_router_stop_gradient(text.layers)

        hidden = int(self.args.hidden_size)
        eps = float(getattr(self.args, "rms_norm_eps", 1e-6))
        max_extra = (cfg.max_passes - 1) if cfg.per_pass_conditioning else 0

        self.prelude = list(text.layers[: cfg.core_start])
        raw_core = list(text.layers[cfg.core_start : cfg.core_end])
        self.coda = list(text.layers[cfg.core_end :])

        self.ablate_adapters = False
        object.__setattr__(self, "_core_loras", [])
        object.__setattr__(self, "_coda_loras", [])
        object.__setattr__(self, "_restore_actions", [])

        self.workspace_entry = (
            WorkspaceEntry(hidden, cfg.entry_rank, max_extra, eps=eps)
            if cfg.mode == "gated_workspace"
            else None
        )

        steps: list[Gemma4CoreStep] = []
        for layer in raw_core:
            layer_loras = self._wrap_layer_lora(
                layer,
                cfg.lora_rank,
                cfg.lora_alpha,
                cfg.lora_targets,
                max_extra,
                include_router=cfg.lora_moe_router,
                router_rank=cfg.router_lora_rank,
            )
            self._core_loras.extend(layer_loras)
            steps.append(
                Gemma4CoreStep(
                    layer,
                    CrossPassMixer(hidden, cfg.mixer_rank, max_extra, eps=eps),
                    layer_loras,
                )
            )
        self.core_steps = steps

        self._coda_lora_count = min(cfg.coda_lora_layers, len(self.coda))
        for layer in self.coda[: self._coda_lora_count]:
            coda_loras = self._wrap_layer_lora(
                layer,
                cfg.coda_lora_rank,
                cfg.lora_alpha,
                cfg.lora_targets,
                max_extra_passes=0,
                include_router=cfg.lora_moe_router,
                router_rank=cfg.router_lora_rank,
            )
            self._coda_loras.extend(coda_loras)

        self.residual_gates = (
            [mx.zeros((hidden,), dtype=mx.float32) for _ in range(cfg.max_passes - 1)]
            if cfg.mode == "residual_refine"
            else []
        )

    # -------------------------------------------------------------- dirty flag
    def _mark_adapters_dirty(self) -> None:
        if self.workspace_entry is not None:
            self.workspace_entry.mark_dirty()
        for step in self.core_steps:
            step.mixer.mark_dirty()

    def train(self, mode: bool = True):
        if mode:
            self._mark_adapters_dirty()
        return super().train(mode)

    def update(self, parameters: dict, strict: bool = True):
        self._mark_adapters_dirty()
        return super().update(parameters, strict=strict)

    # -------------------------------------------------------------- LoRA setup
    def _wrap_proj(
        self,
        owner: nn.Module,
        attr: str,
        rank: int,
        alpha: float,
        max_extra_passes: int,
    ) -> LoRALinear | None:
        proj = getattr(owner, attr, None)
        if proj is None or rank <= 0:
            return None
        if isinstance(proj, LoRALinear):
            proj = proj.base
        in_dims, out_dims = _linear_dims(proj)
        wrapped = LoRALinear(
            proj,
            in_dims=in_dims,
            out_dims=out_dims,
            rank=rank,
            alpha=alpha,
            max_extra_passes=max_extra_passes,
            fp32_eval=self.cfg.fp32_lora_eval,
        )
        setattr(owner, attr, wrapped)
        self._restore_actions.append((owner, attr, proj))
        return wrapped

    def _wrap_layer_lora(
        self,
        layer: nn.Module,
        rank: int,
        alpha: float,
        targets: str,
        max_extra_passes: int,
        *,
        include_router: bool,
        router_rank: int,
    ) -> list[LoRALinear]:
        created: list[LoRALinear] = []
        if rank <= 0:
            return created

        # Attention: full_attention with k_eq_v has no v_proj; _wrap_proj skips None cleanly.
        sa = layer.self_attn
        attn_names = (
            ("q_proj", "k_proj", "v_proj", "o_proj")
            if targets == "routing_and_out"
            else ("o_proj",)
        )
        for name in attn_names:
            mod = self._wrap_proj(sa, name, rank, alpha, max_extra_passes)
            if mod is not None:
                created.append(mod)

        # Shared expert dense MLP (128 routed experts in layer.experts.switch_glu stay frozen).
        mlp_names = (
            ("gate_proj", "up_proj", "down_proj")
            if targets == "routing_and_out"
            else ("down_proj",)
        )
        for name in mlp_names:
            mod = self._wrap_proj(layer.mlp, name, rank, alpha, max_extra_passes)
            if mod is not None:
                created.append(mod)

        # MoE router projection: layer.router.proj
        router = getattr(layer, "router", None)
        if (
            include_router
            and targets == "routing_and_out"
            and router_rank > 0
            and router is not None
        ):
            rmod = self._wrap_proj(router, "proj", router_rank, alpha, max_extra_passes)
            if rmod is not None:
                created.append(rmod)

        return created

    def unwrap_lora(self) -> None:
        """Restore the original frozen projections on the wrapped base model."""
        for owner, attr, orig in reversed(self._restore_actions):
            setattr(owner, attr, orig)
        self._restore_actions.clear()
        self._core_loras.clear()
        self._coda_loras.clear()

    @classmethod
    def from_pretrained(cls, model_path: str, cfg: LoopGemma4Config):
        from mlx_lm import load

        base, tokenizer = load(model_path)
        base.freeze()
        return cls(base, cfg), tokenizer

    # ------------------------------------------------------------------ caches
    def _new_cache_for(self, layers: Sequence[nn.Module]) -> list[Any]:
        caches: list[Any] = []
        for layer in layers:
            if layer.layer_type == "full_attention":
                caches.append(KVCache())
            else:
                caches.append(RotatingKVCache(max_size=self.window_size, keep=0))
        return caches

    def make_loop_cache(self, num_passes: int | None = None) -> list[Any]:
        T = self.cfg.num_passes if num_passes is None else int(num_passes)
        cache = self._new_cache_for(self.prelude)
        for _ in range(T):
            cache.extend(self._new_cache_for(self.core_layers))
        cache.extend(self._new_cache_for(self.coda))
        return cache

    def make_cache(self) -> list[Any]:
        return self.make_loop_cache()

    @property
    def core_layers(self) -> list[nn.Module]:
        return [step.layer for step in self.core_steps]

    @property
    def layers(self) -> list[nn.Module]:
        return self.prelude + self.core_layers + self.coda

    def cache_slots(self, num_passes: int | None = None) -> int:
        T = self.cfg.num_passes if num_passes is None else int(num_passes)
        return len(self.prelude) + T * len(self.core_layers) + len(self.coda)

    def _split_cache(self, cache: Sequence[Any], T: int):
        n_pre = len(self.prelude)
        n_core = len(self.core_layers)
        n_coda = len(self.coda)
        expected = n_pre + T * n_core + n_coda
        if len(cache) != expected:
            raise ValueError(
                f"cache has {len(cache)} slots, expected {expected} "
                f"(prelude {n_pre} + {T} x core {n_core} + coda {n_coda})"
            )
        pre = list(cache[:n_pre])
        core = [list(cache[n_pre + p * n_core : n_pre + (p + 1) * n_core]) for p in range(T)]
        coda = list(cache[n_pre + T * n_core :])
        return pre, core, coda

    # ----------------------------------------------------------------- forward
    def _masks(
        self, h: mx.array, layers: Sequence[nn.Module], caches: Sequence[Any]
    ) -> tuple[Any | None, Any | None]:
        sliding_cache = None
        full_cache = None
        has_sliding = False
        has_full = False
        for layer, cache in zip(layers, caches):
            if layer.layer_type == "sliding_attention":
                if not has_sliding:
                    has_sliding = True
                    sliding_cache = cache
            elif not has_full:
                has_full = True
                full_cache = cache
        sliding_mask = (
            create_attention_mask(h, sliding_cache, window_size=self.window_size)
            if has_sliding
            else None
        )
        full_mask = create_attention_mask(h, full_cache) if has_full else None
        return sliding_mask, full_mask

    def _run_group(
        self,
        h: mx.array,
        layers: Sequence[nn.Module],
        caches: Sequence[Any],
        ckpt: bool = False,
        shared_kv_out: dict[str, tuple[mx.array, mx.array]] | None = None,
    ) -> mx.array:
        sliding_mask, full_mask = self._masks(h, layers, caches)
        for layer, cache in zip(layers, caches):
            mask = sliding_mask if layer.layer_type == "sliding_attention" else full_mask
            if ckpt and cache is None:
                h = checkpoint_module(
                    layer,
                    lambda x_in, m_in, _l=layer: _l(x_in, mask=m_in, cache=None)[0],
                )(h, mask)
            else:
                h, kvs, _ = layer(h, mask=mask, cache=cache)
                if shared_kv_out is not None and kvs is not None:
                    shared_kv_out[layer.layer_type] = kvs
        return h

    def _set_core_lora_active(self, active: bool) -> None:
        for lora in self._core_loras:
            lora.set_active(active)
            if not active:
                lora.set_pass_context(None, None)

    def _set_coda_lora_active(self, active: bool) -> None:
        for lora in self._coda_loras:
            lora.set_active(active)

    def _embed(
        self,
        tokens: mx.array | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        if input_embeddings is None:
            if tokens is None:
                raise ValueError("Either tokens or input_embeddings must be provided.")
            input_embeddings = self.embed_tokens(tokens)
        return input_embeddings * self.embed_scale

    def _project_logits(self, normed: mx.array) -> mx.array:
        if self.tie_word_embeddings or self.lm_head is None:
            out = self.embed_tokens.as_linear(normed)
        else:
            out = self.lm_head(normed)
        if self.final_logit_softcapping is not None:
            out = gemma4_text.logit_softcap(self.final_logit_softcapping, out)
        return out

    def chunked_lm_ce_loss(
        self,
        normed_h: mx.array,
        targets: mx.array,
        chunk_size: int = 64,
    ) -> mx.array:
        """Compute cross-entropy over ``self._project_logits(normed_h)`` in checkpointed slices."""
        L = int(normed_h.shape[1])
        if L <= 0:
            return mx.array(0.0, dtype=mx.float32)

        def _slice_ce(h_c: mx.array, t_c: mx.array) -> mx.array:
            lg_c = self._project_logits(h_c)
            return nn.losses.cross_entropy(
                lg_c.reshape(-1, lg_c.shape[-1]),
                mx.stop_gradient(t_c).reshape(-1),
            ).sum()

        ckpt_ce = mx.checkpoint(_slice_ce)
        total = mx.array(0.0, dtype=mx.float32)
        pos = 0
        cs = max(16, int(chunk_size))
        while pos < L:
            end = min(pos + cs, L)
            total = total + ckpt_ce(normed_h[:, pos:end, :], targets[:, pos:end])
            pos = end
        return total / float(L * int(normed_h.shape[0]))

    def compute_stem(
        self,
        tokens: mx.array | None = None,
        input_embeddings: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Run the frozen stem (embed + prelude + pass-0 core) outside autograd."""
        was_training = self.training
        if was_training:
            super().train(False)
        try:
            h = self._embed(tokens=tokens, input_embeddings=input_embeddings)
            h = self._run_group(h, self.prelude, [None] * len(self.prelude), ckpt=False)
            anchor = mx.stop_gradient(h)
            self._set_core_lora_active(False)
            s0 = self._run_group(
                anchor, self.core_layers, [None] * len(self.core_layers), ckpt=False
            )
            s0 = mx.stop_gradient(s0)
            return anchor, s0
        finally:
            if was_training:
                super().train(True)

    def head_from_core(
        self,
        core_out: mx.array,
        *,
        ablate_coda_lora: bool = False,
        ckpt: bool = False,
        logit_slice: slice | None = None,
        skip_lm_head: bool = False,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
    ):
        """Run coda + final norm + lm_head on a given core state (e.g. ``s0`` for T=1 KL)."""
        was_training = self.training
        use_fast_eval = bool(was_training and ablate_coda_lora and not ckpt)
        if use_fast_eval:
            super().train(False)
        try:
            self._set_coda_lora_active(not ablate_coda_lora)
            logits, hidden_out, shared_kv = self._head(
                core_out,
                coda_caches=None,
                ckpt=ckpt,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                return_shared_kv=return_shared_kv,
            )
        finally:
            if use_fast_eval:
                super().train(True)
        return self._pack_outputs(
            logits,
            hidden_out=hidden_out if return_hidden else None,
            shared_kv=shared_kv if return_shared_kv else None,
        )

    def _run_core_pass(
        self,
        *,
        anchor: mx.array,
        m_prev: mx.array,
        p: int,
        p_idx: int,
        rem_idx: int,
        pass_caches: Sequence[Any],
        ckpt: bool,
        ablate: bool,
    ) -> mx.array:
        cfg = self.cfg
        max_slot = cfg.max_trained_slot
        if cfg.mode == "gated_workspace":
            if ablate:
                x = anchor
            elif ckpt and self.workspace_entry is not None:
                x = checkpoint_module(self.workspace_entry)(
                    anchor, m_prev, p_idx, rem_idx, max_slot
                )
            else:
                x = self.workspace_entry(anchor, m_prev, p_idx, rem_idx, max_slot=max_slot)
        elif cfg.mode == "anchor_reset":
            x = anchor
        else:  # residual_refine
            x = m_prev

        sliding_mask, full_mask = self._masks(x, self.core_layers, pass_caches)
        out = x
        for step, step_cache in zip(self.core_steps, pass_caches):
            if ablate:
                mask = sliding_mask if step.layer.layer_type == "sliding_attention" else full_mask
                out, _, _ = step.layer(out, mask=mask, cache=step_cache)
            elif ckpt and step_cache is None:
                out = checkpoint_module(step)(
                    out, m_prev, p_idx, rem_idx, sliding_mask, full_mask, None, max_slot
                )
            else:
                out = step(
                    out,
                    m_prev,
                    p_idx,
                    rem_idx,
                    sliding_mask,
                    full_mask,
                    step_cache,
                    max_slot=max_slot,
                )

        if cfg.mode == "residual_refine" and not ablate:
            rg_idx = p - 1
            if max_slot is not None:
                rg_idx = min(rg_idx, max(0, int(max_slot)))
            rg_idx = max(0, min(rg_idx, len(self.residual_gates) - 1))
            g = self.residual_gates[rg_idx]
            xf = m_prev.astype(mx.float32)
            out = (xf + g * (out.astype(mx.float32) - xf)).astype(out.dtype)
        return out

    def forward_from_stem(
        self,
        anchor: mx.array,
        s0: mx.array,
        *,
        num_passes: int | None = None,
        deep_supervision: bool | None = None,
        decode_passes: Sequence[int] | None = None,
        logit_slice: slice | None = None,
        skip_lm_head: bool = False,
        return_core: bool = False,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        ablate_adapters: bool | None = None,
    ):
        """Execute core passes ``p = 1..T-1`` + coda starting from ``(anchor, s0)``."""
        cfg = self.cfg
        ablate = self.ablate_adapters if ablate_adapters is None else ablate_adapters
        T = cfg.num_passes if num_passes is None else int(num_passes)
        if T > cfg.max_passes:
            raise ValueError(f"T={T} > max_passes={cfg.max_passes}")
        ds = cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and T > 1)
        ckpt = bool(self.training and cfg.grad_checkpoint)

        core_outs: list[mx.array] = [s0]
        m_prev = s0
        if T > 1:
            self._set_core_lora_active(not ablate)
            for p in range(1, T):
                out = self._run_core_pass(
                    anchor=anchor,
                    m_prev=m_prev,
                    p=p,
                    p_idx=p - 1,
                    rem_idx=T - 1 - p,
                    pass_caches=[None] * len(self.core_layers),
                    ckpt=ckpt,
                    ablate=ablate,
                )
                core_outs.append(out)
                m_prev = out

        self._set_coda_lora_active(T > 1 and not ablate)
        shared_kv_out = None
        if ds:
            keep = None if decode_passes is None else set(decode_passes)
            logits: Any = []
            last_hidden = None
            for p, o in enumerate(core_outs):
                if keep is not None and p not in keep:
                    logits.append(None)
                    continue
                is_final = p == T - 1
                lg, hid, skv = self._head(
                    o,
                    coda_caches=None,
                    ckpt=ckpt,
                    logit_slice=logit_slice,
                    skip_lm_head=skip_lm_head,
                    return_hidden=return_hidden and is_final,
                    return_shared_kv=return_shared_kv and is_final,
                )
                logits.append(lg)
                if is_final:
                    last_hidden = hid
                    shared_kv_out = skv
            hidden_out = last_hidden
        else:
            logits, hidden_out, shared_kv_out = self._head(
                self._apply_loop_cd(core_outs),
                coda_caches=None,
                ckpt=ckpt,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                return_shared_kv=return_shared_kv,
            )

        return self._pack_outputs(
            logits,
            core_outs=core_outs if return_core else None,
            hidden_out=hidden_out if return_hidden else None,
            shared_kv=shared_kv_out if return_shared_kv else None,
        )

    def forward(
        self,
        tokens: mx.array | None = None,
        cache: list[Any] | None = None,
        num_passes: int | None = None,
        input_embeddings: mx.array | None = None,
        deep_supervision: bool | None = None,
        return_core: bool = False,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        logit_slice: slice | None = None,
        skip_lm_head: bool = False,
        cache_prelude: bool = False,
        decode_passes: Sequence[int] | None = None,
        cut_frozen: bool = True,
        ablate_adapters: bool | None = None,
    ):
        cfg = self.cfg
        ablate = self.ablate_adapters if ablate_adapters is None else ablate_adapters
        T = cfg.num_passes if num_passes is None else int(num_passes)
        if T > cfg.max_passes:
            raise ValueError(f"T={T} > max_passes={cfg.max_passes}")

        if cache_prelude and cache is None:
            anchor, s0 = self.compute_stem(tokens=tokens, input_embeddings=input_embeddings)
            return self.forward_from_stem(
                anchor,
                s0,
                num_passes=T,
                deep_supervision=deep_supervision,
                decode_passes=decode_passes,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_core=return_core,
                return_hidden=return_hidden,
                return_shared_kv=return_shared_kv,
                ablate_adapters=ablate,
            )

        ds = cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and T > 1 and cache is None)
        if cache is not None:
            pre_c, core_c, coda_c = self._split_cache(cache, T)
        else:
            pre_c = core_c = coda_c = None

        h = self._embed(tokens=tokens, input_embeddings=input_embeddings)
        ckpt = bool(self.training and cfg.grad_checkpoint and cache is None)

        h = self._run_group(
            h,
            self.prelude,
            pre_c or [None] * len(self.prelude),
            ckpt=False,
        )
        if self.training and cut_frozen:
            h = mx.stop_gradient(h)
        anchor = h

        core_outs: list[mx.array] = []
        m_prev: mx.array | None = None
        for p in range(T):
            pass_caches = core_c[p] if core_c is not None else [None] * len(self.core_layers)
            if p == 0:
                self._set_core_lora_active(False)
                out = self._run_group(anchor, self.core_layers, pass_caches, ckpt=False)
                if self.training and cut_frozen:
                    out = mx.stop_gradient(out)
            else:
                assert m_prev is not None
                self._set_core_lora_active(not ablate)
                out = self._run_core_pass(
                    anchor=anchor,
                    m_prev=m_prev,
                    p=p,
                    p_idx=p - 1,
                    rem_idx=T - 1 - p,
                    pass_caches=pass_caches,
                    ckpt=ckpt,
                    ablate=ablate,
                )
            core_outs.append(out)
            m_prev = out

        self._set_coda_lora_active(T > 1 and not ablate)
        shared_kv_out = None
        if ds:
            keep = None if decode_passes is None else set(decode_passes)
            logits: Any = []
            last_hidden = None
            for p, o in enumerate(core_outs):
                if keep is not None and p not in keep:
                    logits.append(None)
                    continue
                is_final = p == T - 1
                lg, hid, skv = self._head(
                    o,
                    coda_caches=coda_c,
                    ckpt=ckpt,
                    logit_slice=logit_slice,
                    skip_lm_head=skip_lm_head,
                    return_hidden=return_hidden and is_final,
                    return_shared_kv=return_shared_kv and is_final,
                )
                logits.append(lg)
                if is_final:
                    last_hidden = hid
                    shared_kv_out = skv
            hidden_out = last_hidden
        else:
            logits, hidden_out, shared_kv_out = self._head(
                self._apply_loop_cd(core_outs),
                coda_caches=coda_c,
                ckpt=ckpt,
                logit_slice=logit_slice,
                skip_lm_head=skip_lm_head,
                return_hidden=return_hidden,
                return_shared_kv=return_shared_kv,
            )

        return self._pack_outputs(
            logits,
            core_outs=core_outs if return_core else None,
            hidden_out=hidden_out if return_hidden else None,
            shared_kv=shared_kv_out if return_shared_kv else None,
        )

    def _apply_loop_cd(
        self, core_outs: list[mx.array], *, thinking: bool | None = None
    ) -> mx.array:
        """Optional inference-time LoopCD-Hidden extrapolation before Coda."""
        final = core_outs[-1]
        is_thinking = self.cfg.loop_cd_thinking if thinking is None else bool(thinking)
        if self.training or not is_thinking or len(core_outs) < 2 or self.cfg.loop_cd_omega == 0.0:
            return final
        ref = core_outs[0] if self.cfg.loop_cd_ref == "first" else core_outs[-2]
        mf = final.astype(mx.float32)
        rf = ref.astype(mx.float32)
        h_cd = mf + float(self.cfg.loop_cd_omega) * (mf - rf)
        if self.cfg.loop_cd_rms_match:
            h_cd = _rms_match(h_cd, mf)
        return h_cd.astype(final.dtype)

    @staticmethod
    def _pack_outputs(logits, *, core_outs=None, hidden_out=None, shared_kv=None):
        extras = []
        if core_outs is not None:
            extras.append(core_outs)
        if hidden_out is not None:
            extras.append(hidden_out)
        if shared_kv is not None:
            extras.append(shared_kv)
        if not extras:
            return logits
        return (logits, *extras)

    def _head(
        self,
        h: mx.array,
        coda_caches: Sequence[Any] | None,
        ckpt: bool,
        *,
        logit_slice: slice | None = None,
        skip_lm_head: bool = False,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
    ) -> tuple[mx.array, mx.array | None, dict[str, tuple[mx.array, mx.array]] | None]:
        caches = coda_caches if coda_caches is not None else [None] * len(self.coda)
        shared_kv: dict[str, tuple[mx.array, mx.array]] | None = {} if return_shared_kv else None
        h = self._run_group(h, self.coda, caches, ckpt=ckpt, shared_kv_out=shared_kv)
        h_sliced = h if logit_slice is None else h[:, logit_slice, :]
        if ckpt and coda_caches is None:
            normed = checkpoint_module(self.norm)(h_sliced)
        else:
            normed = self.norm(h_sliced)
        out = normed if skip_lm_head else self._project_logits(normed)
        if not return_hidden:
            return out, None, shared_kv
        full_normed = normed if logit_slice is None else self.norm(h)
        hid = h if self.mtp_hidden_state_mode == "pre_norm" else full_normed
        return out, hid, shared_kv

    def __call__(
        self,
        tokens=None,
        cache=None,
        input_embeddings=None,
        deep_supervision: bool = False,
        num_passes=None,
        return_core: bool = False,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        logit_slice=None,
        skip_lm_head: bool = False,
        cache_prelude: bool = False,
        decode_passes=None,
        cut_frozen: bool = True,
        ablate_adapters=None,
    ):
        return self.forward(
            tokens=tokens,
            cache=cache,
            num_passes=num_passes,
            input_embeddings=input_embeddings,
            deep_supervision=deep_supervision,
            return_core=return_core,
            return_hidden=return_hidden,
            return_shared_kv=return_shared_kv,
            logit_slice=logit_slice,
            skip_lm_head=skip_lm_head,
            cache_prelude=cache_prelude,
            decode_passes=decode_passes,
            cut_frozen=cut_frozen,
            ablate_adapters=ablate_adapters,
        )

    # -------------------------------------------------------------- adapters
    def trainable_state(self) -> dict[str, mx.array]:
        return dict(tree_flatten(self.trainable_parameters()))

    def num_trainable_parameters(self) -> int:
        return sum(int(v.size) for v in self.trainable_state().values())

    @staticmethod
    def is_no_weight_decay_key(key: str) -> bool:
        """1D norms, gates, and pass-scale offsets must never receive AdamW decay."""
        no_wd_parts = (
            "norm",
            "gamma",
            "delta_kappa",
            "dkappa_",
            "g_state",
            "g_mix",
            "pass_delta",
            "rem_delta",
            "residual_gates",
        )
        return any(part in key for part in no_wd_parts)

    def save_adapters(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(path), self.trainable_state())
        meta: dict[str, Any] = {
            "version": 1,
            "arch": "gemma4",
            "loop_config": asdict(self.cfg),
        }
        if extra:
            meta.update(extra)
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load_adapters(self, path: str | Path, strict: bool = True) -> None:
        raw_weights = dict(mx.load(str(path)))
        current = self.trainable_state()
        if strict:
            missing = set(current) - set(raw_weights)
            unexpected = set(raw_weights) - set(current)
            if missing or unexpected:
                raise ValueError(
                    f"adapter mismatch: missing={sorted(missing)[:5]} "
                    f"unexpected={sorted(unexpected)[:5]}"
                )
            for k, v in raw_weights.items():
                if k in current and v.shape != current[k].shape:
                    raise ValueError(
                        f"adapter shape mismatch for {k!r}: "
                        f"ckpt={tuple(v.shape)} model={tuple(current[k].shape)}"
                    )
        filtered = [
            (k, v.astype(current[k].dtype))
            for k, v in raw_weights.items()
            if k in current and v.shape == current[k].shape
        ]
        self._mark_adapters_dirty()
        self.load_weights(filtered, strict=False)
        mx.eval(self.trainable_parameters())
