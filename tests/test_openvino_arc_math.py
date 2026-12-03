"""Hardware-free unit tests for the Intel Arc / OpenVINO backend math & safetensors loader."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backends" / "openvino_arc"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from gemma4_loop_ov import OpenVINOLoopBackend, fold_lora_ab_eff, load_safetensors_f32  # noqa: E402


def _write_test_safetensors(path: Path, arrays: dict[str, np.ndarray]) -> None:
    header = {}
    payload = bytearray()
    for name, arr in arrays.items():
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        lo = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [lo, len(payload)]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def test_load_safetensors_f32_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    expected = {
        "a": rng.standard_normal((16, 64)).astype(np.float32),
        "b": rng.standard_normal((128,)).astype(np.float32),
    }
    p = tmp_path / "tiny.safetensors"
    _write_test_safetensors(p, expected)
    loaded = load_safetensors_f32(p)
    assert set(loaded.keys()) == {"a", "b"}
    for k, arr in expected.items():
        np.testing.assert_array_equal(loaded[k], arr)


def test_fold_lora_ab_eff_matches_explicit_gate() -> None:
    rng = np.random.default_rng(1)
    r, d_in, d_out = 16, 64, 96
    weights = {
        "p.lora_a": rng.standard_normal((r, d_in)).astype(np.float32),
        "p.lora_b": rng.standard_normal((d_out, r)).astype(np.float32),
        "p.pass_delta": rng.standard_normal((7, r)).astype(np.float32) * 0.1,
        "p.rem_delta": rng.standard_normal((7, r)).astype(np.float32) * 0.1,
    }
    x = rng.standard_normal((2, 5, d_in)).astype(np.float32)
    la, lb_eff = fold_lora_ab_eff(weights, "p", lora_alpha=32.0, p_idx=1, rem_idx=0)
    y_folded = (x @ la.T) @ lb_eff.T

    gate = 1.0 + weights["p.pass_delta"][1] + weights["p.rem_delta"][0]
    y_ref = ((x @ weights["p.lora_a"].T) * gate) @ weights["p.lora_b"].T * (32.0 / r)
    np.testing.assert_allclose(y_folded, y_ref, rtol=1e-5, atol=1e-5)


def test_fp16_prescaled_rmsnorm_no_overflow_and_accurate() -> None:
    rng = np.random.default_rng(2)
    s = np.float16(OpenVINOLoopBackend.RMS_PRESCALE)
    eps = np.float16(OpenVINOLoopBackend.RMS_EPS_SCALED)
    for scale in (1.0, 3.0, 50.0, 500.0):
        x = (rng.standard_normal((1, 4, 2816)) * scale).astype(np.float32)
        w = np.ones((1, 1, 2816), dtype=np.float32)
        ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w

        xh = x.astype(np.float16)
        xs = xh * s
        rms = np.sqrt(np.mean(xs * xs, axis=-1, keepdims=True) + eps)
        got = (xs / rms) * w.astype(np.float16)
        assert not np.isnan(got).any() and not np.isinf(got).any()
        assert float(np.max(np.abs(got.astype(np.float32) - ref))) < 1e-2
