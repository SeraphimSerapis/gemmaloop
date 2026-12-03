"""Intel Arc / OpenVINO GPU backend for SeraphimSerapis/gemmaloop (frozen-trunk recurrent depth).

Applies a ``LoopedGemma4`` safetensors adapter (e.g. ``seraphimserapis/Looped-Gemma-4-26B-A4B-it``
``ckpt_400.safetensors``) in-memory onto the BITCOS Mixed-Ternary OpenVINO GPU IR
(``TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770``) with zero changes to the
on-disk ``.xml``/``.bin`` weights, BITCOS/INT4 MoE kernels, or Official 4-layer MTP Assistant:

- Pure-stdlib F32 safetensors loader (no PyTorch, MLX, or pickle dependency).
- 4 minimal additive OpenCL kernel variants (+delta before Q/K-norm+RoPE, before GeGLU, and inside
  the MoE router) derived in-memory from the release ops package (0 GPU Reorders, bfyx everywhere).
- Unrolls core macro-block L12..L17 for passes ``1..T-1`` inside ONE compiled OpenVINO GPU graph,
  sharing Pass 0's trunk Constant weight buffers (0 MB duplicated trunk weights) while allocating
  isolated per-pass KV Variables (full 262,144-token context fits on a single 16 GB Arc A770 at
  14.32 GiB peak VRAM, 0.000 GB shared spill).
- Exposes a dynamic scalar Parameter ``loop_omega`` ([1], f32) so ``T3_loop`` (omega=0.0) and
  ``T3_loopcd`` (omega=0.15) execute inside the same compiled GPU model without recompilation.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _sub(src: str, old: str, new: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Expected 1 occurrence of {old[:70]!r}, found {cnt}"
    return src.replace(old, new)


def load_safetensors_f32(path: str | Path) -> dict[str, np.ndarray]:
    """Pure-stdlib safetensors loader for F32 adapter checkpoints (zero pickle/torch)."""
    p = Path(path)
    sz = p.stat().st_size
    tensors: dict[str, np.ndarray] = {}
    with open(p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if not (0 < hdr_len < 64_000_000) or (8 + hdr_len) > sz:
            raise ValueError(f"Invalid safetensors header length: {hdr_len} (file size {sz})")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        hdr.pop("__metadata__", None)
        base = 8 + hdr_len
        payload_sz = sz - base
        for k, meta in hdr.items():
            if meta["dtype"] != "F32":
                raise ValueError(f"Expected F32 tensor for {k}, got {meta['dtype']}")
            lo, hi = meta["data_offsets"]
            if not (0 <= lo <= hi <= payload_sz):
                raise ValueError(f"Out-of-bounds offset [{lo}, {hi}] for tensor {k}")
            f.seek(base + lo)
            arr = np.frombuffer(f.read(hi - lo), dtype=np.float32).reshape(meta["shape"]).copy()
            tensors[k] = arr
    return tensors


def fold_lora_ab_eff(
    weights: dict[str, np.ndarray],
    key_prefix: str,
    lora_alpha: float,
    p_idx: int | None,
    rem_idx: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lora_a [r, in], lora_b_eff [out, r])`` with alpha/rank and (p_idx, rem_idx) gate pre-folded."""
    la = weights[f"{key_prefix}.lora_a"]
    lb = weights[f"{key_prefix}.lora_b"]
    r = la.shape[0]
    scale = (lora_alpha / float(r)) if (r > 0 and lora_alpha > 0.0) else 1.0
    if p_idx is not None and rem_idx is not None and f"{key_prefix}.pass_delta" in weights:
        pd = weights[f"{key_prefix}.pass_delta"]
        rd = weights[f"{key_prefix}.rem_delta"]
        cap = pd.shape[0] - 1
        pi = max(0, min(int(p_idx), cap))
        ri = max(0, min(int(rem_idx), cap))
        gate = 1.0 + pd[pi] + rd[ri]
        lb_eff = lb * (scale * gate[None, :])
    else:
        lb_eff = lb * scale
    return la.astype(np.float32), lb_eff.astype(np.float32)


def _import_release_ops(ops_dir: str | Path):
    ops_path = str(Path(ops_dir).resolve())
    if ops_path not in sys.path:
        sys.path.insert(0, ops_path)
    import gemma4_moe_ops_p1 as p1
    import gemma4_moe_ops_s9 as s9
    import gemma4_moe_ops_sprint3 as s3

    return s3, p1, s9


def _build_add_op_types(s3, p1):
    """Build the 4 additive OpenCL kernel sources and OpenVINO op subclasses."""
    cl_qkv_sl_add = _sub(
        _sub(
            _sub(
                p1.CL_QKV_SL_R,
                "gemma4_rms_i8_qkv_nr_sliding_osv32_r",
                "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add",
            ),
            "    const __global INPUT8_TYPE* pos_ids,\n    __global OUTPUT0_TYPE* qkv_p",
            "    const __global INPUT8_TYPE* pos_ids,\n    const __global INPUT9_TYPE* qkv_delta,\n    __global OUTPUT0_TYPE* qkv_p",
        ),
        "        const float v = (float)(half)(sum4 * (float)w_s[h * 256 + tid]);",
        "        const float v = (float)(half)(sum4 * (float)w_s[h * 256 + tid] + (float)qkv_delta[(size_t)m * 8192 + h * 256 + tid]);",
    )

    cl_qkv_gl_add = _sub(
        _sub(
            _sub(
                p1.CL_QKV_GL_R,
                "gemma4_rms_i8_qkv_nr_global_osv32_r",
                "gemma4_rms_i8_qkv_nr_global_osv32_r_add",
            ),
            "    const __global INPUT8_TYPE* pos_ids,\n    __global OUTPUT0_TYPE* qkv_p",
            "    const __global INPUT8_TYPE* pos_ids,\n    const __global INPUT9_TYPE* qkv_delta,\n    __global OUTPUT0_TYPE* qkv_p",
        ),
        "    const float v_me = (float)(half)((part_k[0][tid] + part_k[1][tid]) * (float)w_s[h * 512 + tid]);",
        "    const float v_me = (float)(half)((part_k[0][tid] + part_k[1][tid]) * (float)w_s[h * 512 + tid] + (float)qkv_delta[(size_t)m * 9216 + h * 512 + tid]);",
    )

    cl_mgu_add = _sub(
        _sub(
            _sub(
                p1.CL_MGU_R,
                "gemma4_mgu_geglu_osv32_f32_r",
                "gemma4_mgu_geglu_osv32_f32_r_add",
            ),
            "    const __global INPUT3_TYPE* zp_osv32,\n    __global OUTPUT0_TYPE* y",
            "    const __global INPUT3_TYPE* zp_osv32,\n    const __global INPUT4_TYPE* gu_delta,\n    __global OUTPUT0_TYPE* y",
        ),
        "    if (lane == 0) {\n        y[(size_t)m * FF + nb * 16 + thr_id] = (OUTPUT0_TYPE)geglu_exact(gv, uv);\n    }",
        "    if (lane == 0) {\n        const int col = nb * 16 + thr_id;\n        const float dg = (float)gu_delta[(size_t)m * (2 * FF) + col];\n        const float du = (float)gu_delta[(size_t)m * (2 * FF) + FF + col];\n        y[(size_t)m * FF + col] = (OUTPUT0_TYPE)geglu_exact(gv + dg, uv + du);\n    }",
    )

    cl_router_add = _sub(
        _sub(
            _sub(
                _sub(
                    s3.CL_ROUTER_MV_F16_P3,
                    "gemma4_router_mv_f16_p3",
                    "gemma4_router_mv_f16_p3_add",
                ),
                "    const __global INPUT2_TYPE* r_scale,\n    __global OUTPUT0_TYPE* logits",
                "    const __global INPUT2_TYPE* r_scale,\n    const __global INPUT3_TYPE* lora_a,\n    const __global INPUT4_TYPE* lora_b_eff,\n    __global OUTPUT0_TYPE* logits",
            ),
            "    __local float part_sq[8];",
            "    __local float part_sq[8];\n    __local float lora_h[16];",
        ),
        "    acc = sub_group_reduce_add(acc);\n    if (lane == 0) {\n        logits[(size_t)m * 128 + e] = (OUTPUT0_TYPE)acc;\n    }",
        """    acc = sub_group_reduce_add(acc);
    for (int rr = 0; rr < 2; ++rr) {
        const int r = sg + rr * 8;
        const __global INPUT3_TYPE* la = lora_a + (size_t)r * 2816;
        float ha = 0.0f;
        for (int k = lane; k < 704; k += 16) {
            const float4 xv = vload4(k, x_norm);
            const float4 av = convert_float4(vload4(k, la));
            ha += dot(xv, av);
        }
        ha = sub_group_reduce_add(ha);
        if (lane == 0) lora_h[r] = ha;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float ld = sub_group_reduce_add(lora_h[lane] * (float)lora_b_eff[(size_t)e * 16 + lane]);
    if (lane == 0) {
        logits[(size_t)m * 128 + e] = (OUTPUT0_TYPE)(acc + ld);
    }""",
    )

    cls_qkv_sl = p1._variant(s3.Gemma4RMSInt8QKVNRSlidingOSV32, "Gemma4RMSInt8QKVNRSlidingOSV32RAdd")
    cls_qkv_gl = p1._variant(s3.Gemma4RMSInt8QKVNRGlobalOSV32, "Gemma4RMSInt8QKVNRGlobalOSV32RAdd")
    cls_mgu = p1._variant(s3.Gemma4MGUGeGLUOSV32F32, "Gemma4MGUGeGLUOSV32F32RAdd")
    cls_router = p1._variant(s3.Gemma4RouterMatVecF16P3, "Gemma4RouterMatVecF16P3Add")

    return {
        "sources": {
            "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add.cl": cl_qkv_sl_add,
            "gemma4_rms_i8_qkv_nr_global_osv32_r_add.cl": cl_qkv_gl_add,
            "gemma4_mgu_geglu_osv32_f32_r_add.cl": cl_mgu_add,
            "gemma4_router_mv_f16_p3_add.cl": cl_router_add,
        },
        "classes": {
            "qkv_sl": cls_qkv_sl,
            "qkv_gl": cls_qkv_gl,
            "mgu": cls_mgu,
            "router": cls_router,
        },
    }


class OpenVINOLoopBackend:
    """Registers OpenVINO Sprint 9 + LoopedGemma4 ops and performs in-memory T-pass graph rewriting."""

    # Pre-square scale 1/8 prevents FP16 overflow up to |x|=2000 (measured L11/L17 absmax ~101)
    # while keeping scaled eps well within FP16 precision (<0.01% RMSNorm error).
    RMS_PRESCALE = 1.0 / 8.0
    RMS_EPS_SCALED = 1e-6  # in (x/8)^2 space ~= 6.4e-5 in x^2 space -> <0.005% shift at rms=1.1

    def __init__(self, ops_dir: str | Path):
        self.ops_dir = Path(ops_dir).resolve()
        self.s3, self.p1, self.s9 = _import_release_ops(self.ops_dir)
        self._bundle = _build_add_op_types(self.s3, self.p1)

    def register(self, core: Any, *, gpu: bool = True, out_dir: str | Path | None = None):
        out_dir = str(out_dir) if out_dir is not None else os.path.join(os.environ.get("TEMP", "."), "gemma4_loop_ops")
        os.makedirs(out_dir, exist_ok=True)
        self.s9.register(core, gpu=gpu, out_dir=out_dir)
        for cls in self._bundle["classes"].values():
            core.add_extension(cls)
        if gpu:
            for fn, src in self._bundle["sources"].items():
                with open(os.path.join(out_dir, fn), "w", encoding="utf-8") as f:
                    f.write(src)
            cfg = os.path.join(out_dir, "gemma4_moe_ops.xml")
            xml = open(cfg, "r", encoding="utf-8").read()
            xml += (
                self.s3._layer_xml("Gemma4RMSInt8QKVNRSlidingOSV32RAdd", "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add", 10, "F*1024", 32, "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add.cl")
                + self.s3._layer_xml("Gemma4RMSInt8QKVNRGlobalOSV32RAdd", "gemma4_rms_i8_qkv_nr_global_osv32_r_add", 10, "F*576", 32, "gemma4_rms_i8_qkv_nr_global_osv32_r_add.cl")
                + self.s3._layer_xml("Gemma4MGUGeGLUOSV32F32RAdd", "gemma4_mgu_geglu_osv32_f32_r_add", 5, "F*Y", 16, "gemma4_mgu_geglu_osv32_f32_r_add.cl")
                + self.s3._layer_xml("Gemma4RouterMatVecF16P3Add", "gemma4_router_mv_f16_p3_add", 5, "F*128", 8, "gemma4_router_mv_f16_p3_add.cl")
            )
            open(cfg, "w", encoding="utf-8").write(xml)
            core.set_property("GPU", {"CONFIG_FILE": cfg})
        return core

    @staticmethod
    def _const_f16(ov, arr: np.ndarray, name: str):
        c = ov.opset13.constant(np.ascontiguousarray(arr, dtype=np.float16), ov.Type.f16)
        c.set_friendly_name(name)
        return c.output(0)

    @staticmethod
    def _to_f16(ov, out):
        return out if out.get_element_type() == ov.Type.f16 else ov.opset13.convert(out, ov.Type.f16).output(0)

    def _rms_norm_f16(self, ov, x, w_f16, name: str):
        x = self._to_f16(ov, x)
        inv_s = self._const_f16(ov, np.array([self.RMS_PRESCALE], dtype=np.float16), f"{name}.inv_s")
        xs = ov.opset13.multiply(x, inv_s)
        sq = ov.opset13.multiply(xs, xs)
        ax = ov.opset13.constant(np.array([-1], dtype=np.int64))
        mean_sq = ov.opset13.reduce_mean(sq, ax, keep_dims=True)
        eps_c = self._const_f16(ov, np.array([self.RMS_EPS_SCALED], dtype=np.float16), f"{name}.eps")
        rms = ov.opset13.sqrt(ov.opset13.add(mean_sq, eps_c))
        out = ov.opset13.multiply(ov.opset13.divide(xs, rms), w_f16)
        out.set_friendly_name(name)
        return out.output(0)

    def _rms_match_f16(self, ov, src, ref, name: str):
        src = self._to_f16(ov, src)
        ref = self._to_f16(ov, ref)
        inv_s = self._const_f16(ov, np.array([self.RMS_PRESCALE], dtype=np.float16), f"{name}.inv_s")
        ax = ov.opset13.constant(np.array([-1], dtype=np.int64))
        eps_c = self._const_f16(ov, np.array([self.RMS_EPS_SCALED], dtype=np.float16), f"{name}.eps")
        ss = ov.opset13.multiply(src, inv_s)
        rs = ov.opset13.multiply(ref, inv_s)
        s_rms = ov.opset13.sqrt(ov.opset13.add(ov.opset13.reduce_mean(ov.opset13.multiply(ss, ss), ax, keep_dims=True), eps_c))
        r_rms = ov.opset13.sqrt(ov.opset13.add(ov.opset13.reduce_mean(ov.opset13.multiply(rs, rs), ax, keep_dims=True), eps_c))
        out = ov.opset13.multiply(src, ov.opset13.divide(r_rms, s_rms))
        out.set_friendly_name(name)
        return out.output(0)

    def _build_workspace_entry(self, ov, anchor, s_prev, weights: dict[str, np.ndarray], p_idx: int, rem_idx: int, tag: str):
        af = self._to_f16(ov, anchor)
        sf = self._to_f16(ov, s_prev)
        ns = self._rms_norm_f16(ov, sf, self._const_f16(ov, weights["workspace_entry.norm_s.weight"].reshape(1, 1, -1), f"{tag}.ns_w"), f"{tag}.ns")
        na = self._rms_norm_f16(ov, af, self._const_f16(ov, weights["workspace_entry.norm_a.weight"].reshape(1, 1, -1), f"{tag}.na_w"), f"{tag}.na")
        s_hat = self._rms_match_f16(ov, ns, af, f"{tag}.s_hat")

        cat = ov.opset13.concat([ns, na], axis=-1)
        cap = weights["workspace_entry.g_state_pass"].shape[0] - 1
        pi, ri = max(0, min(p_idx, cap)), max(0, min(rem_idx, cap))
        gs = weights["workspace_entry.g_state_base"] + weights["workspace_entry.g_state_pass"][pi] + weights["workspace_entry.g_state_rem"][ri]
        gm = weights["workspace_entry.g_mix_base"] + weights["workspace_entry.g_mix_pass"][pi] + weights["workspace_entry.g_mix_rem"][ri]

        ea = self._const_f16(ov, weights["workspace_entry.entry_a"], f"{tag}.entry_a")
        eb = self._const_f16(ov, weights["workspace_entry.entry_b"] * gm[:, None], f"{tag}.entry_b_eff")
        delta = ov.opset13.matmul(ov.opset13.matmul(cat, ea, False, True), eb, False, True)
        term1 = ov.opset13.multiply(self._const_f16(ov, np.tanh(gs).reshape(1, 1, -1), f"{tag}.gs_eff"), ov.opset13.subtract(s_hat, af))
        out = ov.opset13.add(ov.opset13.add(af, term1), delta)
        out.set_friendly_name(f"{tag}.out")
        return out.output(0)

    def _build_cross_pass_mixer(self, ov, x, m_prev, weights: dict[str, np.ndarray], step_i: int, p_idx: int, rem_idx: int, tag: str):
        xf = self._to_f16(ov, x)
        mp = self._to_f16(ov, m_prev)
        pref = f"core_steps.{step_i}.mixer."
        cap = weights[pref + "gamma_pass"].shape[0] - 1
        pi, ri = max(0, min(p_idx, cap)), max(0, min(rem_idx, cap))
        g = weights[pref + "gamma"] + weights[pref + "gamma_pass"][pi] + weights[pref + "gamma_rem"][ri]
        dk = weights[pref + "delta_kappa"] + weights[pref + "dkappa_pass"][pi] + weights[pref + "dkappa_rem"][ri]

        u = self._rms_norm_f16(ov, mp, self._const_f16(ov, weights[pref + "norm.weight"].reshape(1, 1, -1), f"{tag}.nw"), f"{tag}.u")
        ma = self._const_f16(ov, weights[pref + "mix_a"], f"{tag}.mix_a")
        mb = self._const_f16(ov, weights[pref + "mix_b"] * g[:, None], f"{tag}.mix_b_eff")
        delta = ov.opset13.matmul(ov.opset13.matmul(u, ma, False, True), mb, False, True)
        out = ov.opset13.add(ov.opset13.multiply(xf, self._const_f16(ov, (1.0 + dk).reshape(1, 1, -1), f"{tag}.one_plus_dk")), delta)
        out.set_friendly_name(f"{tag}.out")
        return out.output(0)

    def _build_lora_f16(self, ov, x_f16, la: np.ndarray, lb_eff: np.ndarray, tag: str):
        h = ov.opset13.matmul(x_f16, self._const_f16(ov, la, f"{tag}.A"), False, True)
        out = ov.opset13.matmul(h, self._const_f16(ov, lb_eff, f"{tag}.B"), False, True)
        out.set_friendly_name(f"{tag}.delta")
        return out.output(0)

    def _build_qkv_delta_f16(self, ov, h_in, ln_w_out, weights, layer_prefix, is_global, lora_alpha, p_idx, rem_idx, tag):
        ln_w_3d = ov.opset13.reshape(self._to_f16(ov, ln_w_out), ov.opset13.constant(np.array([1, 1, 2816], dtype=np.int64)), False)
        x_f16 = self._rms_norm_f16(ov, h_in, ln_w_3d.output(0), f"{tag}.x_norm")
        dq = self._build_lora_f16(ov, x_f16, *fold_lora_ab_eff(weights, f"{layer_prefix}.self_attn.q_proj", lora_alpha, p_idx, rem_idx), f"{tag}.q")
        dk = self._build_lora_f16(ov, x_f16, *fold_lora_ab_eff(weights, f"{layer_prefix}.self_attn.k_proj", lora_alpha, p_idx, rem_idx), f"{tag}.k")
        if is_global:
            cat = ov.opset13.concat([dq, dk], axis=-1)
        else:
            dv = self._build_lora_f16(ov, x_f16, *fold_lora_ab_eff(weights, f"{layer_prefix}.self_attn.v_proj", lora_alpha, p_idx, rem_idx), f"{tag}.v")
            cat = ov.opset13.concat([dq, dk, dv], axis=-1)
        cat.set_friendly_name(f"{tag}.qkv_delta")
        return cat.output(0)

    def _build_gu_delta_f16(self, ov, packed_out, weights, layer_prefix, lora_alpha, p_idx, rem_idx, tag):
        x_mlp = ov.opset13.slice(
            packed_out,
            ov.opset13.constant(np.array([5632], dtype=np.int64)),
            ov.opset13.constant(np.array([8448], dtype=np.int64)),
            ov.opset13.constant(np.array([1], dtype=np.int64)),
            ov.opset13.constant(np.array([2], dtype=np.int64)),
        ).output(0)
        dg = self._build_lora_f16(ov, x_mlp, *fold_lora_ab_eff(weights, f"{layer_prefix}.mlp.gate_proj", lora_alpha, p_idx, rem_idx), f"{tag}.gate")
        du = self._build_lora_f16(ov, x_mlp, *fold_lora_ab_eff(weights, f"{layer_prefix}.mlp.up_proj", lora_alpha, p_idx, rem_idx), f"{tag}.up")
        cat = ov.opset13.concat([dg, du], axis=-1)
        cat.set_friendly_name(f"{tag}.gu_delta")
        return cat.output(0)

    @staticmethod
    def _copy_rt_precise(src_op, dst_op) -> None:
        srt = src_op.get_rt_info()
        drt = dst_op.get_rt_info()
        if "DisablePrecisionConversion_0" in drt:
            del drt["DisablePrecisionConversion_0"]
        for k in ("precise", "precise_0"):
            if k in srt:
                drt[k] = True

    @staticmethod
    def _make_kv_pair(ov, model, ref_rv_op, new_vid: str):
        vi = ov.op.util.VariableInfo()
        vi.data_shape = ref_rv_op.get_output_partial_shape(0)
        vi.data_type = ref_rv_op.get_output_element_type(0)
        vi.variable_id = new_vid
        var = ov.op.util.Variable(vi)
        rv = ov.opset13.read_value(var)
        rv.set_friendly_name(f"ReadValue_{new_vid}")
        asn = ov.opset13.assign(rv, var)
        asn.set_friendly_name(f"Assign_{new_vid}")
        model.add_variables([var])
        model.add_sinks([asn])
        return rv.output(0)

    def _clone_core_layer(self, ov, model, by_name, li, h_in, weights, step_i, p, p_idx, rem_idx, lora_alpha):
        tag = f"L{li}_p{p}"
        lp = f"core_steps.{step_i}.layer"
        cls_map = self._bundle["classes"]

        op_qkv = by_name[f"L{li}.rms_qkv_nr_osv32"]
        is_global = "Global" in op_qkv.get_type_name()
        qkv_ins = [op_qkv.input_value(i) for i in range(9)]
        qkv_delta = self._build_qkv_delta_f16(ov, h_in, qkv_ins[1], weights, lp, is_global, lora_alpha, p_idx, rem_idx, tag)
        new_qkv = (cls_map["qkv_gl"] if is_global else cls_map["qkv_sl"])([h_in] + qkv_ins[1:] + [qkv_delta])
        new_qkv.set_friendly_name(f"{tag}.rms_qkv_add")
        self._copy_rt_precise(op_qkv, new_qkv)

        if is_global:
            op_sk = by_name[f"L{li}.gqa8_splitk_ukv"]
            op_red = by_name[f"L{li}.gqa8_reduce"]
            rv_k = self._make_kv_pair(ov, model, op_sk.input_value(2).get_node(), f"kv_k_{li}_p{p}")
            rv_v = self._make_kv_pair(ov, model, op_sk.input_value(3).get_node(), f"kv_v_{li}_p{p}")
            new_sk = op_sk.clone_with_new_inputs([new_qkv.output(0), op_sk.input_value(1), rv_k, rv_v, op_sk.input_value(4)])
            new_sk.set_friendly_name(f"{tag}.gqa8_splitk")
            self._copy_rt_precise(op_sk, new_sk)
            new_attn = op_red.clone_with_new_inputs([new_sk.output(0)])
            new_attn.set_friendly_name(f"{tag}.gqa8_reduce")
            self._copy_rt_precise(op_red, new_attn)
        else:
            op_att = by_name[f"L{li}.attn_v2_ip"]
            rv_k = self._make_kv_pair(ov, model, op_att.input_value(2).get_node(), f"kv_k_{li}_p{p}")
            rv_v = self._make_kv_pair(ov, model, op_att.input_value(3).get_node(), f"kv_v_{li}_p{p}")
            new_attn = op_att.clone_with_new_inputs([new_qkv.output(0), op_att.input_value(1), rv_k, rv_v])
            new_attn.set_friendly_name(f"{tag}.attn_v2_ip")
            self._copy_rt_precise(op_att, new_attn)

        op_o = by_name[f"L{li}.o_i8_osv32"]
        new_o_base = op_o.clone_with_new_inputs([new_attn.output(0), op_o.input_value(1), op_o.input_value(2)])
        new_o_base.set_friendly_name(f"{tag}.o_base")
        self._copy_rt_precise(op_o, new_o_base)
        new_o = ov.opset13.add(new_o_base.output(0), self._build_lora_f16(ov, new_attn.output(0), *fold_lora_ab_eff(weights, f"{lp}.self_attn.o_proj", lora_alpha, p_idx, rem_idx), f"{tag}.o_lora"))
        new_o.set_friendly_name(f"{tag}.o_add")

        op_p3 = by_name[f"L{li}.post_attn_pack3"]
        new_p3 = op_p3.clone_with_new_inputs([new_o.output(0), h_in, op_p3.input_value(2), op_p3.input_value(3), op_p3.input_value(4)])
        new_p3.set_friendly_name(f"{tag}.post_attn_pack3")
        self._copy_rt_precise(op_p3, new_p3)

        op_mgu = by_name[f"L{li}.mgu_geglu"]
        gu_delta = self._build_gu_delta_f16(ov, new_p3.output(0), weights, lp, lora_alpha, p_idx, rem_idx, tag)
        new_mgu = cls_map["mgu"]([new_p3.output(0), op_mgu.input_value(1), op_mgu.input_value(2), op_mgu.input_value(3), gu_delta])
        new_mgu.set_friendly_name(f"{tag}.mgu_geglu_add")
        self._copy_rt_precise(op_mgu, new_mgu)

        op_pf = by_name[f"L{li}.post_ffn"]
        op_md = op_pf.input_value(0).get_node()
        new_md_base = op_md.clone_with_new_inputs([new_mgu.output(0)] + [op_md.input_value(i) for i in range(1, op_md.get_input_size())])
        new_md_base.set_friendly_name(f"{tag}.md_base")
        self._copy_rt_precise(op_md, new_md_base)
        new_md = ov.opset13.add(new_md_base.output(0), self._build_lora_f16(ov, new_mgu.output(0), *fold_lora_ab_eff(weights, f"{lp}.mlp.down_proj", lora_alpha, p_idx, rem_idx), f"{tag}.md_lora"))
        new_md.set_friendly_name(f"{tag}.md_add")

        op_rmv = by_name[f"L{li}.router_mv"]
        r_la, r_lb = fold_lora_ab_eff(weights, f"{lp}.router.proj", lora_alpha, p_idx, rem_idx)
        new_rmv = cls_map["router"]([new_p3.output(0), op_rmv.input_value(1), op_rmv.input_value(2), self._const_f16(ov, r_la, f"{tag}.router_la"), self._const_f16(ov, r_lb, f"{tag}.router_lb")])
        new_rmv.set_friendly_name(f"{tag}.router_mv_add")
        self._copy_rt_precise(op_rmv, new_rmv)

        op_top8 = by_name[f"L{li}.router_top8"]
        new_top8 = op_top8.clone_with_new_inputs([new_rmv.output(0), op_top8.input_value(1)])
        new_top8.set_friendly_name(f"{tag}.router_top8")
        self._copy_rt_precise(op_top8, new_top8)

        op_moe_down = op_pf.input_value(1).get_node()
        op_moe_gu = op_moe_down.input_value(0).get_node()
        op_tb = op_moe_gu.input_value(op_moe_gu.get_input_size() - 1).get_node()
        new_tb = op_tb.clone_with_new_inputs([new_top8.output(0)])
        new_tb.set_friendly_name(f"{tag}.moe_tilebuild")
        self._copy_rt_precise(op_tb, new_tb)

        gu_ins = [new_p3.output(0), new_top8.output(0)] + [op_moe_gu.input_value(i) for i in range(2, op_moe_gu.get_input_size() - 1)] + [new_tb.output(0)]
        new_moe_gu = op_moe_gu.clone_with_new_inputs(gu_ins)
        new_moe_gu.set_friendly_name(f"{tag}.moe_gu")
        self._copy_rt_precise(op_moe_gu, new_moe_gu)

        mdown_ins = [new_moe_gu.output(0), new_top8.output(0)] + [op_moe_down.input_value(i) for i in range(2, op_moe_down.get_input_size())]
        new_moe_down = op_moe_down.clone_with_new_inputs(mdown_ins)
        new_moe_down.set_friendly_name(f"{tag}.moe_down")
        self._copy_rt_precise(op_moe_down, new_moe_down)

        pf_ins = [new_md.output(0), new_moe_down.output(0), new_p3.output(0)] + [op_pf.input_value(i) for i in range(3, op_pf.get_input_size())]
        new_pf = op_pf.clone_with_new_inputs(pf_ins)
        new_pf.set_friendly_name(f"{tag}.post_ffn")
        self._copy_rt_precise(op_pf, new_pf)
        return new_pf.output(0)

    def _attach_coda_lora(self, ov, by_name, li, weights, coda_i, lora_alpha) -> None:
        tag = f"L{li}_coda"
        lp = f"coda.{coda_i}"
        cls_map = self._bundle["classes"]

        op_qkv = by_name[f"L{li}.rms_qkv_nr_osv32"]
        is_global = "Global" in op_qkv.get_type_name()
        qkv_ins = [op_qkv.input_value(i) for i in range(9)]
        qkv_delta = self._build_qkv_delta_f16(ov, qkv_ins[0], qkv_ins[1], weights, lp, is_global, lora_alpha, None, None, tag)
        new_qkv = (cls_map["qkv_gl"] if is_global else cls_map["qkv_sl"])(qkv_ins + [qkv_delta])
        new_qkv.set_friendly_name(f"{tag}.rms_qkv_add")
        self._copy_rt_precise(op_qkv, new_qkv)
        op_qkv.output(0).replace(new_qkv.output(0))

        op_o = by_name[f"L{li}.o_i8_osv32"]
        o_targets = list(op_o.output(0).get_target_inputs())
        new_o = ov.opset13.add(op_o.output(0), self._build_lora_f16(ov, op_o.input_value(0), *fold_lora_ab_eff(weights, f"{lp}.self_attn.o_proj", lora_alpha, None, None), f"{tag}.o_lora"))
        new_o.set_friendly_name(f"{tag}.o_add")
        for ti in o_targets:
            ti.replace_source_output(new_o.output(0))

        op_mgu = by_name[f"L{li}.mgu_geglu"]
        gu_delta = self._build_gu_delta_f16(ov, op_mgu.input_value(0), weights, lp, lora_alpha, None, None, tag)
        new_mgu = cls_map["mgu"]([op_mgu.input_value(0), op_mgu.input_value(1), op_mgu.input_value(2), op_mgu.input_value(3), gu_delta])
        new_mgu.set_friendly_name(f"{tag}.mgu_geglu_add")
        self._copy_rt_precise(op_mgu, new_mgu)
        op_mgu.output(0).replace(new_mgu.output(0))

        op_pf = by_name[f"L{li}.post_ffn"]
        op_md = op_pf.input_value(0).get_node()
        md_targets = list(op_md.output(0).get_target_inputs())
        new_md = ov.opset13.add(op_md.output(0), self._build_lora_f16(ov, op_md.input_value(0), *fold_lora_ab_eff(weights, f"{lp}.mlp.down_proj", lora_alpha, None, None), f"{tag}.md_lora"))
        new_md.set_friendly_name(f"{tag}.md_add")
        for ti in md_targets:
            ti.replace_source_output(new_md.output(0))

        op_rmv = by_name[f"L{li}.router_mv"]
        r_la, r_lb = fold_lora_ab_eff(weights, f"{lp}.router.proj", lora_alpha, None, None)
        new_rmv = cls_map["router"]([op_rmv.input_value(0), op_rmv.input_value(1), op_rmv.input_value(2), self._const_f16(ov, r_la, f"{tag}.router_la"), self._const_f16(ov, r_lb, f"{tag}.router_lb")])
        new_rmv.set_friendly_name(f"{tag}.router_mv_add")
        self._copy_rt_precise(op_rmv, new_rmv)
        op_rmv.output(0).replace(new_rmv.output(0))

    def apply(
        self,
        model: Any,
        ckpt_path: str | Path,
        *,
        num_passes: int = 3,
        core_start: int = 12,
        core_end: int = 18,
        lora_alpha: float = 32.0,
        coda_lora_layers: int = 6,
        zero_ablate: bool = False,
    ):
        """Rewrite an OpenVINO ``ov.Model`` in-memory (call AFTER ``s9.pin_f32_ops``)."""
        import openvino as ov

        if num_passes < 2:
            raise ValueError("num_passes must be >= 2 (use stock model directly for T=1)")

        weights = load_safetensors_f32(ckpt_path)
        if zero_ablate:
            weights = {k: (np.ones_like(v) if k.endswith(".weight") else np.zeros_like(v)) for k, v in weights.items()}

        by_name = {op.get_friendly_name(): op for op in model.get_ordered_ops()}
        anchor = by_name[f"L{core_start - 1}.post_ffn"].output(0)
        s0 = by_name[f"L{core_end - 1}.post_ffn"].output(0)
        coda_entry_targets = list(s0.get_target_inputs())

        core_outs = [s0]
        m_prev = s0
        for p in range(1, num_passes):
            p_idx = p - 1
            rem_idx = num_passes - 1 - p
            x = self._build_workspace_entry(ov, anchor, m_prev, weights, p_idx, rem_idx, tag=f"ws_p{p}")
            for step_i, li in enumerate(range(core_start, core_end)):
                mixed = self._build_cross_pass_mixer(ov, x, m_prev, weights, step_i, p_idx, rem_idx, tag=f"mix_L{li}_p{p}")
                x = self._clone_core_layer(ov, model, by_name, li, mixed, weights, step_i, p, p_idx, rem_idx, lora_alpha)
            core_outs.append(x)
            m_prev = x

        p_omega = ov.opset13.parameter(ov.PartialShape([1]), ov.Type.f32, name="loop_omega")
        p_omega.output(0).set_names({"loop_omega"})
        model.add_parameters([p_omega])

        mf = self._to_f16(ov, core_outs[-1])
        rf = self._to_f16(ov, core_outs[-2])
        omega_3d = ov.opset13.reshape(self._to_f16(ov, p_omega.output(0)), ov.opset13.constant(np.array([1, 1, 1], dtype=np.int64)), False)
        extrap = ov.opset13.add(mf, ov.opset13.multiply(omega_3d.output(0), ov.opset13.subtract(mf, rf)))
        h_cd = self._rms_match_f16(ov, extrap.output(0), mf, "loop_cd.rms_match")

        for ti in coda_entry_targets:
            ti.replace_source_output(h_cd)

        coda_start = 30 - coda_lora_layers
        for ci, li in enumerate(range(coda_start, 30)):
            self._attach_coda_lora(ov, by_name, li, weights, ci, lora_alpha)

        model.validate_nodes_and_infer_types()
        print(
            f"[gemmaloop-ov] applied T={num_passes} (core L{core_start}..L{core_end - 1}, coda L{coda_start}..L29, "
            f"zero_ablate={zero_ablate}, kv_vars={len(model.get_variables())}, total_ops={len(model.get_ordered_ops())})",
            flush=True,
        )
        return model
