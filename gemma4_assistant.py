"""MLX port of Google's ``Gemma4AssistantForCausalLM`` (4-layer MTP drafter).

Faithfully matches ``transformers.models.gemma4_assistant.modeling_gemma4_assistant``:
  * ``AssistantAttention`` uses ``scale = 1.0``, ``num_global_key_value_heads`` (2)
    for ``full_attention`` (``global_head_dim=512``) and ``num_key_value_heads`` (8)
    for ``sliding_attention`` (``head_dim=256``), Q-only projections cross-attending
    to the target model's ``shared_kv_states``.
  * ``Gemma4AssistantModel`` supports both single-token speculative drafting (``L == 1``)
    and masked parallel sequence calibration (``L > 1``), plus LoRA calibration
    adapters and BF16 weight merging/export.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.rope_utils import initialize_rope

from looped_gemma4 import LoRALinear, _linear_dims


@dataclass
class AssistantModelArgs:
    model_type: str = "gemma4_assistant"
    backbone_hidden_size: int = 2816
    num_centroids: int = 2048
    centroid_intermediate_top_k: int = 32
    use_ordered_embeddings: bool = False
    tie_word_embeddings: bool = True
    text_config: dict[str, Any] = field(default_factory=dict)
    vocab_size: int = 262144

    def __post_init__(self) -> None:
        tc = dict(self.text_config)
        tc.setdefault("vocab_size", self.vocab_size)
        tc.setdefault("hidden_size", 1024)
        tc.setdefault("intermediate_size", 8192)
        tc.setdefault("num_hidden_layers", 4)
        tc.setdefault("num_attention_heads", 16)
        tc.setdefault("num_key_value_heads", 8)
        tc.setdefault("num_global_key_value_heads", 2)
        tc.setdefault("head_dim", 256)
        tc.setdefault("global_head_dim", 512)
        tc.setdefault("sliding_window", 1024)
        tc.setdefault("rms_norm_eps", 1e-6)
        tc.setdefault("max_position_embeddings", 262144)
        tc.setdefault(
            "layer_types",
            ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        )
        tc.setdefault(
            "rope_parameters",
            {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
        )
        self.text_config = tc
        self.vocab_size = int(tc["vocab_size"])

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> AssistantModelArgs:
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in params.items() if k in valid})


class AssistantAttention(nn.Module):
    """Q-only cross-attention over the target model's ``shared_kv_states``."""

    def __init__(self, config: AssistantModelArgs, layer_type: str):
        super().__init__()
        tc = config.text_config
        self.layer_type = layer_type
        self.hidden_size = int(tc["hidden_size"])
        self.n_heads = int(tc["num_attention_heads"])
        is_full = layer_type == "full_attention"
        global_hd = int(tc.get("global_head_dim") or 0)
        self.head_dim = global_hd if (is_full and global_hd > 0) else int(tc["head_dim"])
        global_kvh = tc.get("num_global_key_value_heads")
        self.n_kv_heads = (
            int(global_kvh)
            if (is_full and global_kvh is not None)
            else int(tc["num_key_value_heads"])
        )
        # Gemma 4 attention uses scaling=1.0 because q_norm/k_norm normalize head vectors.
        self.scale = 1.0

        self.q_proj = nn.Linear(self.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=float(tc.get("rms_norm_eps", 1e-6)))
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.hidden_size, bias=False)

        rope_params = tc.get("rope_parameters", {}).get(layer_type, {})
        self.rope = initialize_rope(
            dims=self.head_dim,
            traditional=False,
            base=float(rope_params.get("rope_theta", 10000.0)),
            scaling_config=rope_params,
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
        )

    def __call__(
        self,
        x: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        offset: int | mx.array = 0,
        mask: mx.array | None = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset)

        attn_out = scaled_dot_product_attention(
            q, keys, values, cache=None, scale=self.scale, mask=mask
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(attn_out)


class AssistantMLP(nn.Module):
    def __init__(self, config: AssistantModelArgs):
        super().__init__()
        tc = config.text_config
        hidden = int(tc["hidden_size"])
        inter = int(tc["intermediate_size"])
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


class AssistantDecoderLayer(nn.Module):
    def __init__(self, config: AssistantModelArgs, layer_type: str):
        super().__init__()
        tc = config.text_config
        hidden = int(tc["hidden_size"])
        eps = float(tc.get("rms_norm_eps", 1e-6))
        self.layer_type = layer_type
        self.self_attn = AssistantAttention(config, layer_type)
        self.mlp = AssistantMLP(config)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_feedforward_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.layer_scalar = mx.ones((1,))

    def __call__(
        self,
        x: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        offset: int | mx.array = 0,
        mask: mx.array | None = None,
    ) -> mx.array:
        residual = x
        h = self.input_layernorm(x)
        h = self.self_attn(h, keys, values, offset=offset, mask=mask)
        h = self.post_attention_layernorm(h)
        h = residual + h

        residual = h
        h = self.pre_feedforward_layernorm(h)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h)
        h = residual + h

        return h * self.layer_scalar


class AssistantTextModel(nn.Module):
    def __init__(self, args: AssistantModelArgs):
        super().__init__()
        tc = args.text_config
        self.args = args
        self.vocab_size = int(tc["vocab_size"])
        self.num_hidden_layers = int(tc["num_hidden_layers"])
        layer_types = list(tc["layer_types"])
        if len(layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length {len(layer_types)} != num_hidden_layers {self.num_hidden_layers}"
            )
        self.embed_tokens = nn.Embedding(self.vocab_size, int(tc["hidden_size"]))
        self.layers = [AssistantDecoderLayer(args, lt) for lt in layer_types]
        self.norm = nn.RMSNorm(int(tc["hidden_size"]), eps=float(tc.get("rms_norm_eps", 1e-6)))

    def __call__(
        self,
        inputs_embeds: mx.array,
        shared_kv_states: dict[str, tuple[mx.array, mx.array]],
        *,
        offset: int | mx.array = 0,
        masks: dict[str, mx.array | None] | None = None,
    ) -> mx.array:
        h = inputs_embeds
        for layer in self.layers:
            k, v = shared_kv_states[layer.layer_type]
            m = masks.get(layer.layer_type) if masks is not None else None
            h = layer(h, k, v, offset=offset, mask=m)
        return self.norm(h)


class MaskedEmbedder(nn.Module):
    """Centroid-clustered output head (used only when ``use_ordered_embeddings=True``)."""

    def __init__(self, config: AssistantModelArgs):
        super().__init__()
        tc = config.text_config
        self.hidden_size = int(tc["hidden_size"])
        self.vocab_size = int(tc["vocab_size"])
        self.num_centroids = int(config.num_centroids)
        self.top_k = int(config.centroid_intermediate_top_k)
        self.vocab_size_per_centroid = self.vocab_size // self.num_centroids
        self.centroids = nn.Linear(self.hidden_size, self.num_centroids, bias=False)
        self._token_ordering = mx.zeros((self.vocab_size,), dtype=mx.int32)

    def __call__(self, hidden_states: mx.array, lm_head_weight: mx.array) -> mx.array:
        B, L = hidden_states.shape[:2]
        centroid_logits = self.centroids(hidden_states)
        top_k_indices = mx.argpartition(-centroid_logits, kth=self.top_k - 1, axis=-1)[
            ..., : self.top_k
        ]
        canonical = self._token_ordering.reshape(self.num_centroids, self.vocab_size_per_centroid)
        selected_canonical = canonical[top_k_indices]
        selected_emb = lm_head_weight[selected_canonical.reshape(-1)].reshape(
            B, L, self.top_k * self.vocab_size_per_centroid, self.hidden_size
        )
        selected_logits = (mx.expand_dims(hidden_states, -2) @ selected_emb.swapaxes(-1, -2)).squeeze(
            -2
        )
        mask_value = (mx.min(selected_logits) - 1.0).astype(hidden_states.dtype)
        output = mask_value + mx.zeros((B, L, self.vocab_size), dtype=hidden_states.dtype)
        return mx.put_along_axis(output, selected_canonical.reshape(B, L, -1), selected_logits, axis=-1)


class Gemma4AssistantModel(nn.Module):
    """Top-level Gemma 4 MTP drafter compatible with ``google/gemma-4-26B-A4B-it-assistant``."""

    def __init__(self, args: AssistantModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        tc = args.text_config
        self.sliding_window = int(tc.get("sliding_window", 1024))
        self.pre_projection = nn.Linear(
            2 * int(args.backbone_hidden_size), int(tc["hidden_size"]), bias=False
        )
        self.model = AssistantTextModel(args)
        self.post_projection = nn.Linear(
            int(tc["hidden_size"]), int(args.backbone_hidden_size), bias=False
        )
        self.masked_embedding = MaskedEmbedder(args) if args.use_ordered_embeddings else None
        object.__setattr__(self, "_lora_records", [])

    def __call__(
        self,
        inputs_embeds: mx.array,
        shared_kv_states: dict[str, tuple[mx.array, mx.array]],
        *,
        offset: int | mx.array = 0,
        masks: dict[str, mx.array | None] | None = None,
        return_normed: bool = False,
    ) -> tuple[mx.array, mx.array]:
        h = self.pre_projection(inputs_embeds)
        h = self.model(h, shared_kv_states, offset=offset, masks=masks)
        last_hidden = self.post_projection(h)
        if return_normed:
            return last_hidden, h
        if self.masked_embedding is not None:
            logits = self.masked_embedding(h, self.model.embed_tokens.weight)
        else:
            logits = self.model.embed_tokens.as_linear(h)
        return last_hidden, logits

    def project_logits(self, normed_h: mx.array) -> mx.array:
        if self.masked_embedding is not None:
            return self.masked_embedding(normed_h, self.model.embed_tokens.weight)
        return self.model.embed_tokens.as_linear(normed_h)

    @staticmethod
    def make_parallel_masks(
        q_len: int,
        kv_len_full: int,
        kv_len_swa: int,
        sliding_window: int,
        *,
        key_shift: int = 0,
    ) -> dict[str, mx.array]:
        """Build causal + sliding-window cross-attention masks for parallel sequence training."""
        q_idx = mx.arange(q_len)[:, None] + int(key_shift)
        k_full = mx.arange(kv_len_full)[None, :]
        k_swa = mx.arange(kv_len_swa)[None, :]
        full_mask = q_idx >= k_full
        swa_mask = (q_idx >= k_swa) & (q_idx < k_swa + int(sliding_window))
        return {"full_attention": full_mask, "sliding_attention": swa_mask}

    @property
    def layers(self) -> list[AssistantDecoderLayer]:
        return self.model.layers

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k == "masked_embedding.token_ordering":
                if self.masked_embedding is not None:
                    self.masked_embedding._token_ordering = v.astype(mx.int32)
                continue
            if k == "lm_head.weight":
                continue
            out[k] = v
        return out

    def make_cache(self):
        raise NotImplementedError(
            "Gemma 4 assistant owns no KV cache; pass target `shared_kv_states` to `__call__`."
        )


def load_gemma4_assistant(model_id_or_path: str | Path) -> tuple[Gemma4AssistantModel, dict[str, Any]]:
    """Load ``Gemma4AssistantModel`` from a local path or HuggingFace repo ID."""
    p = Path(model_id_or_path)
    if not p.is_dir():
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(str(model_id_or_path)))

    raw_cfg = json.loads((p / "config.json").read_text())
    args = AssistantModelArgs.from_dict(raw_cfg)
    model = Gemma4AssistantModel(args)

    weights: dict[str, mx.array] = {}
    for sf in sorted(p.glob("*.safetensors")):
        weights.update(dict(mx.load(str(sf))))
    sanitized = model.sanitize(weights)
    model.load_weights(list(sanitized.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    return model, raw_cfg


def attach_assistant_calibration_adapters(
    assistant: Gemma4AssistantModel,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    lora_only: bool = False,
) -> int:
    """Attach calibration adapters; either LoRA-only trust-region or full projections."""
    assistant.freeze()
    records: list[tuple[Any, str, Any]] = getattr(assistant, "_lora_records", [])

    def _wrap_attr(owner: Any, attr: str) -> None:
        proj = getattr(owner, attr)
        if isinstance(proj, LoRALinear):
            proj.unfreeze(keys=["lora_a", "lora_b"])
            return
        in_d, out_d = _linear_dims(proj)
        wrapped = LoRALinear(
            proj,
            in_dims=in_d,
            out_dims=out_d,
            rank=rank,
            alpha=alpha,
            max_extra_passes=0,
            fp32_eval=False,
        )
        wrapped.base.freeze()
        setattr(owner, attr, wrapped)
        records.append((owner, attr, proj))

    if lora_only:
        _wrap_attr(assistant, "pre_projection")
        _wrap_attr(assistant, "post_projection")
    else:
        assistant.pre_projection.unfreeze()
        assistant.post_projection.unfreeze()
        assistant.model.norm.unfreeze()

    for layer in assistant.layers:
        if not lora_only:
            layer.input_layernorm.unfreeze()
            layer.post_attention_layernorm.unfreeze()
            layer.pre_feedforward_layernorm.unfreeze()
            layer.post_feedforward_layernorm.unfreeze()
            layer.self_attn.q_norm.unfreeze()
            layer.unfreeze(keys=["layer_scalar"])

        for owner, attrs in (
            (layer.self_attn, ("q_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for attr in attrs:
                _wrap_attr(owner, attr)
    object.__setattr__(assistant, "_lora_records", records)
    return sum(int(v.size) for _, v in tree_flatten(assistant.trainable_parameters()))


def export_merged_assistant(
    assistant: Gemma4AssistantModel,
    out_dir: str | Path,
    raw_cfg: dict[str, Any] | None = None,
) -> Path:
    """Fold ``LoRALinear`` deltas into BF16 weights and save standard 48-tensor checkpoint."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    def _merged_weight(mod: Any) -> mx.array:
        if isinstance(mod, LoRALinear):
            base_w = _merged_weight(mod.base).astype(mx.float32)
            if mod.rank > 0:
                base_w = base_w + (mod.lora_b @ mod.lora_a) * mod.scale
            return base_w.astype(mx.bfloat16)
        return mod.weight.astype(mx.bfloat16)

    state: dict[str, mx.array] = {
        "pre_projection.weight": _merged_weight(assistant.pre_projection),
        "post_projection.weight": _merged_weight(assistant.post_projection),
        "model.embed_tokens.weight": assistant.model.embed_tokens.weight.astype(mx.bfloat16),
        "model.norm.weight": assistant.model.norm.weight.astype(mx.bfloat16),
    }
    for i, layer in enumerate(assistant.layers):
        pfx = f"model.layers.{i}"
        state[f"{pfx}.input_layernorm.weight"] = layer.input_layernorm.weight.astype(mx.bfloat16)
        state[f"{pfx}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.astype(
            mx.bfloat16
        )
        state[f"{pfx}.pre_feedforward_layernorm.weight"] = layer.pre_feedforward_layernorm.weight.astype(
            mx.bfloat16
        )
        state[f"{pfx}.post_feedforward_layernorm.weight"] = layer.post_feedforward_layernorm.weight.astype(
            mx.bfloat16
        )
        state[f"{pfx}.layer_scalar"] = layer.layer_scalar.astype(mx.bfloat16)
        state[f"{pfx}.self_attn.q_norm.weight"] = layer.self_attn.q_norm.weight.astype(mx.bfloat16)
        state[f"{pfx}.self_attn.q_proj.weight"] = _merged_weight(layer.self_attn.q_proj)
        state[f"{pfx}.self_attn.o_proj.weight"] = _merged_weight(layer.self_attn.o_proj)
        state[f"{pfx}.mlp.gate_proj.weight"] = _merged_weight(layer.mlp.gate_proj)
        state[f"{pfx}.mlp.up_proj.weight"] = _merged_weight(layer.mlp.up_proj)
        state[f"{pfx}.mlp.down_proj.weight"] = _merged_weight(layer.mlp.down_proj)

    if assistant.masked_embedding is not None:
        state["masked_embedding.centroids.weight"] = assistant.masked_embedding.centroids.weight.astype(
            mx.bfloat16
        )
        state["masked_embedding.token_ordering"] = assistant.masked_embedding._token_ordering.astype(
            mx.int64
        )

    mx.eval(*state.values())
    mx.save_safetensors(str(dst / "model.safetensors"), state)
    cfg_out = dict(raw_cfg) if raw_cfg is not None else asdict(assistant.args)
    (dst / "config.json").write_text(json.dumps(cfg_out, indent=2))
    return dst / "model.safetensors"


__all__ = [
    "AssistantAttention",
    "AssistantDecoderLayer",
    "AssistantMLP",
    "AssistantModelArgs",
    "AssistantTextModel",
    "Gemma4AssistantModel",
    "attach_assistant_calibration_adapters",
    "export_merged_assistant",
    "load_gemma4_assistant",
]
