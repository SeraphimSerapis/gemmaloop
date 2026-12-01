"""Generate publication-ready infographics and animated GIFs for the Looped Gemma 4 write-up.

Reads verified Phase 2, Phase 3, and Phase 4 artifacts directly from disk and outputs:
  1. docs/assets/01_architecture_loop.gif  (1280x720, 15fps)
  2. docs/assets/02_outcomes_infographic.png (1600x1000)
  3. docs/assets/03_loop_depth_vs_think.gif (1280x720, 15fps)
  4. docs/assets/04_speculative_speedup.png (1600x960)
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"

HN_TTC = "/System/Library/Fonts/HelveticaNeue.ttc"
MENLO_TTC = "/System/Library/Fonts/Menlo.ttc"

# Editorial light palette
BG = "#FAF9F6"
CARD = "#FFFFFF"
CARD_ALT = "#F3F1EC"
BORDER = "#DCD7CC"
GRID = "#EAE6DC"
INK = "#16161A"
MUTED = "#5C5C66"

SLATE = "#6B7280"
BLUE = "#2563EB"
TEAL = "#0D9488"
CORAL = "#EA580C"
INDIGO = "#4F46E5"
GREEN = "#16A34A"
RED = "#DC2626"
AMBER = "#D97706"


def _font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = MENLO_TTC if mono else HN_TTC
    return ImageFont.truetype(path, size, index=(1 if bold else 0))


def _mix_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, float(t)))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = round(r1 + (r2 - r1) * t)
    g = round(g1 + (g2 - g1) * t)
    b = round(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _encode_gif(frame_dir: Path, out_gif: Path, *, fps: int = 15, max_colors: int = 192) -> None:
    palette = frame_dir / "palette.png"
    vf_gen = f"fps={fps},palettegen=max_colors={max_colors}:stats_mode=diff"
    vf_use = f"fps={fps}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-vf",
            vf_gen,
            str(palette),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-i",
            str(palette),
            "-lavfi",
            vf_use,
            "-loop",
            "0",
            str(out_gif),
        ],
        check=True,
    )


def _draw_arrow(
    d: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: str,
    width: int = 4,
    arrow: bool = True,
) -> None:
    for i in range(len(pts) - 1):
        d.line([pts[i], pts[i + 1]], fill=color, width=width)
    if arrow and len(pts) >= 2:
        x1, y1 = pts[-2]
        x2, y2 = pts[-1]
        ang = math.atan2(y2 - y1, x2 - x1)
        ah = 11
        p1 = (x2 - ah * math.cos(ang - 0.45), y2 - ah * math.sin(ang - 0.45))
        p2 = (x2 - ah * math.cos(ang + 0.45), y2 - ah * math.sin(ang + 0.45))
        d.polygon([(x2, y2), p1, p2], fill=color)


def _polyline_point(pts: list[tuple[float, float]], frac: float) -> tuple[float, float]:
    segs = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    tot = sum(segs)
    if tot <= 0:
        return pts[0]
    target = max(0.0, min(1.0, frac)) * tot
    acc = 0.0
    for i, slen in enumerate(segs):
        if acc + slen >= target or i == len(segs) - 1:
            local = (target - acc) / max(1e-6, slen)
            x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * local
            y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * local
            return (x, y)
        acc += slen
    return pts[-1]


# ---------------------------------------------------------------------------
# 1. Animated Architecture GIF (01_architecture_loop.gif)
# ---------------------------------------------------------------------------
def build_architecture_gif(out_path: Path, train_summary: dict[str, Any]) -> None:
    """Render 1280x720 15fps animated GIF of frozen-trunk LoopedGemma4."""
    W, H = 1280, 720
    S = 2  # 2x supersample for crisp anti-aliased graphics & borders
    FPS = 15
    FRAMES_PER_PASS = 45  # 3.0s per pass -> 9.0s loop (135 frames)
    TOTAL_FRAMES = FRAMES_PER_PASS * 3

    # Pre-build fonts at 2x scale
    _font(32 * S, bold=True)
    f_sub = _font(15 * S)
    f_h2 = _font(17 * S, bold=True)
    f_body = _font(13 * S)
    f_mono = _font(12 * S, mono=True)
    f_mono_b = _font(13 * S, bold=True, mono=True)
    f_badge = _font(14 * S, bold=True)
    f_small = _font(11 * S)

    pass_colors = [SLATE, BLUE, CORAL]
    pass_titles = [
        "Pass 0: Base Stem (T=1 identity)",
        "Pass 1: Gated Workspace #1",
        "Pass 2: Final Loop + LoopCD (w=0.15)",
    ]
    # 16 stylized routed-expert blocks representing the 128 frozen 4-bit experts
    # Different passes recruit distinct subsets via trainable mlp.gate router LoRA
    expert_subsets = [
        {1, 4, 7, 11},
        {2, 5, 10, 14},
        {0, 6, 9, 13},
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for fi in range(TOTAL_FRAMES):
            pass_idx = fi // FRAMES_PER_PASS
            local_t = (fi % FRAMES_PER_PASS) / float(FRAMES_PER_PASS)  # [0, 1)
            pcol = pass_colors[pass_idx]

            img = Image.new("RGB", (W * S, H * S), BG)
            d = ImageDraw.Draw(img)

            # Header (shifted cleanly so zero collision with pill or loop arrow)
            f_title_fit = _font(27 * S, bold=True)
            d.text((48 * S, 24 * S), "Looped Gemma 4 26B-A4B: Frozen-Trunk Architecture", fill=INK, font=f_title_fit)
            d.text(
                (48 * S, 62 * S),
                "Macro-block split aligned to 5 sliding + 1 full pattern  |  128 routed 4-bit experts stay 100% frozen",
                fill=MUTED,
                font=f_sub,
            )

            # Top-right pass pill
            px1, py1, px2, py2 = 855 * S, 22 * S, 1232 * S, 64 * S
            d.rounded_rectangle([px1, py1, px2, py2], radius=10 * S, fill=_mix_hex(CARD, pcol, 0.12), outline=pcol, width=2 * S)
            d.text((873 * S, 34 * S), pass_titles[pass_idx], fill=pcol, font=f_badge)

            # Main flow boxes shifted down cleanly below y=112 loop arc
            # Box 1: Prelude (Frozen)
            b1 = [48 * S, 152 * S, 278 * S, 396 * S]
            d.rounded_rectangle(b1, radius=14 * S, fill=CARD, outline=BORDER, width=2 * S)
            d.rounded_rectangle([b1[0], b1[1], b1[2], b1[1] + 40 * S], radius=14 * S, fill="#EAECEF")
            d.rectangle([b1[0], b1[1] + 24 * S, b1[2], b1[1] + 40 * S], fill="#EAECEF")
            d.text((64 * S, 162 * S), "Prelude (Frozen)", fill=INK, font=f_h2)
            d.text((64 * S, 206 * S), "Layers 0..11 (12L)", fill=INK, font=f_mono_b)
            d.text((64 * S, 232 * S), "2 macro-blocks:", fill=MUTED, font=f_body)
            d.text((64 * S, 254 * S), "  2x (5 sliding + 1 full)", fill=MUTED, font=f_body)
            d.text((64 * S, 288 * S), "4-bit OptiQ frozen", fill=SLATE, font=f_body)
            d.text((64 * S, 312 * S), "Runs ONCE (t = 0)", fill=SLATE, font=f_body)
            d.rounded_rectangle([64 * S, 348 * S, 262 * S, 380 * S], radius=8 * S, fill=CARD_ALT, outline=BORDER, width=1 * S)
            d.text((76 * S, 356 * S), "anchor m0 = h_11", fill=INK, font=f_mono)

            # Box 2: Looped Core (Center Hero)
            b2 = [340 * S, 134 * S, 780 * S, 474 * S]
            d.rounded_rectangle(
                b2,
                radius=16 * S,
                fill=_mix_hex(CARD, pcol, 0.04),
                outline=pcol,
                width=3 * S,
            )
            d.rounded_rectangle([b2[0], b2[1], b2[2], b2[1] + 44 * S], radius=16 * S, fill=_mix_hex("#FFFFFF", pcol, 0.14))
            d.rectangle([b2[0], b2[1] + 26 * S, b2[2], b2[1] + 44 * S], fill=_mix_hex("#FFFFFF", pcol, 0.14))
            d.text((360 * S, 145 * S), "Looped Core: Layers 12..17 (1 Macro-Block)", fill=INK, font=f_h2)

            # Entry & Mixer sub-card inside Core
            em = [360 * S, 192 * S, 760 * S, 260 * S]
            mixer_active = pass_idx > 0
            em_col = pcol if mixer_active else SLATE
            d.rounded_rectangle(em, radius=10 * S, fill=CARD, outline=em_col, width=2 * S)
            d.text((374 * S, 202 * S), "WorkspaceEntry + CrossPassMixer", fill=em_col, font=f_badge)
            cond_txt = (
                "Bypassed on Pass 0 (zero-init identity)"
                if pass_idx == 0
                else f"Active on Pass {pass_idx}: mix(m_{pass_idx-1}, m0) cond=(p={pass_idx}, rem={2-pass_idx})"
            )
            d.text((374 * S, 229 * S), cond_txt, fill=MUTED, font=f_mono)

            # Sub-cards: Attention + Shared/Router LoRA | 128 Frozen Experts
            sub_l = [360 * S, 276 * S, 552 * S, 454 * S]
            sub_r = [568 * S, 276 * S, 760 * S, 454 * S]
            d.rounded_rectangle(sub_l, radius=10 * S, fill=CARD, outline=BORDER, width=1 * S)
            d.text((372 * S, 286 * S), "Trainable Core Adapters", fill=INK, font=f_badge)
            d.text((372 * S, 314 * S), "• Attn q/k/v/o LoRA", fill=INDIGO if pass_idx > 0 else INK, font=f_body)
            d.text((372 * S, 336 * S), "  (5 sliding + 1 full)", fill=MUTED, font=f_small)
            d.text((372 * S, 360 * S), "• Shared Expert LoRA", fill=INDIGO if pass_idx > 0 else INK, font=f_body)
            d.text((372 * S, 386 * S), "• mlp.gate Router LoRA", fill=pcol, font=f_body)
            d.text((372 * S, 410 * S), f"-> recruits Pass {pass_idx} mix", fill=pcol, font=f_mono)

            d.rounded_rectangle(sub_r, radius=10 * S, fill=CARD_ALT, outline=BORDER, width=1 * S)
            d.text((580 * S, 286 * S), "128 Experts (Frozen 4-bit)", fill=INK, font=f_badge)
            d.text((580 * S, 308 * S), "top-8 + stop_grad(topk)", fill=MUTED, font=f_small)
            # 4x4 grid of representative expert tiles
            active_ex = expert_subsets[pass_idx]
            gx0, gy0 = 584 * S, 334 * S
            cell_w, cell_h, gap = 36 * S, 22 * S, 6 * S
            for r in range(4):
                for c in range(4):
                    idx = r * 4 + c
                    cx1 = gx0 + c * (cell_w + gap)
                    cy1 = gy0 + r * (cell_h + gap)
                    is_on = idx in active_ex
                    fill_c = pcol if is_on else "#E5E2DA"
                    d.rounded_rectangle([cx1, cy1, cx1 + cell_w, cy1 + cell_h], radius=4 * S, fill=fill_c)
                    txt_c = "#FFFFFF" if is_on else MUTED
                    d.text((cx1 + 8 * S, cy1 + 4 * S), f"E{idx:02d}", fill=txt_c, font=f_small)

            # Box 3: LoopCD-Hidden + Coda (L18..29)
            b3 = [842 * S, 152 * S, 1075 * S, 396 * S]
            cd_active = pass_idx == 2
            cd_col = CORAL if cd_active else BORDER
            d.rounded_rectangle(b3, radius=14 * S, fill=CARD, outline=cd_col, width=(3 if cd_active else 2) * S)
            d.rounded_rectangle([b3[0], b3[1], b3[2], b3[1] + 40 * S], radius=14 * S, fill=_mix_hex("#EAECEF", CORAL, 0.25 if cd_active else 0.0))
            d.rectangle([b3[0], b3[1] + 24 * S, b3[2], b3[1] + 40 * S], fill=_mix_hex("#EAECEF", CORAL, 0.25 if cd_active else 0.0))
            d.text((858 * S, 162 * S), "LoopCD + Coda (12L)", fill=INK, font=f_h2)
            # LoopCD pill
            lcd_box = [858 * S, 206 * S, 1059 * S, 270 * S]
            d.rounded_rectangle(
                lcd_box,
                radius=8 * S,
                fill=_mix_hex(CARD_ALT, CORAL, 0.16 if cd_active else 0.0),
                outline=CORAL if cd_active else BORDER,
                width=2 * S if cd_active else 1 * S,
            )
            d.text((870 * S, 215 * S), "LoopCD-Hidden", fill=CORAL if cd_active else INK, font=f_badge)
            d.text((870 * S, 240 * S), "m2 + 0.15*(m2 - m1)", fill=MUTED, font=f_mono)
            d.text((858 * S, 288 * S), "Layers 18..29 (2 blocks)", fill=INK, font=f_body)
            d.text((858 * S, 312 * S), "6L LoRA active when T>1", fill=MUTED, font=f_body)
            d.text((858 * S, 336 * S), "RMSNorm + lm_head", fill=MUTED, font=f_body)
            d.text((858 * S, 360 * S), "shared_kv -> Drafter", fill=INDIGO if cd_active else MUTED, font=f_mono)

            # Box 4: Output
            b4 = [1122 * S, 206 * S, 1236 * S, 342 * S]
            out_col = GREEN if pass_idx == 2 and local_t > 0.45 else BORDER
            d.rounded_rectangle(b4, radius=14 * S, fill=CARD, outline=out_col, width=2 * S)
            d.text((1142 * S, 228 * S), "Output", fill=INK, font=f_h2)
            d.text((1138 * S, 262 * S), "Next token", fill=MUTED, font=f_body)
            d.text((1138 * S, 284 * S), "& logits", fill=MUTED, font=f_body)
            d.text((1138 * S, 308 * S), "T = 3 + CD", fill=GREEN if cd_active else SLATE, font=f_mono_b)

            # Arrows & Animated Flow Pulses (loop arc cleanly at y=106, below subtitle)
            a1 = [(278 * S, 266 * S), (340 * S, 266 * S)]
            a_loop = [
                (780 * S, 310 * S),
                (806 * S, 310 * S),
                (806 * S, 106 * S),
                (314 * S, 106 * S),
                (314 * S, 226 * S),
                (340 * S, 226 * S),
            ]
            a_out = [(780 * S, 272 * S), (842 * S, 272 * S)]
            a_fin = [(1075 * S, 274 * S), (1122 * S, 274 * S)]

            _draw_arrow(d, a1, SLATE if pass_idx == 0 else BORDER, width=3 * S)
            _draw_arrow(d, a_loop, pcol if pass_idx < 2 else BORDER, width=(4 if pass_idx < 2 else 2) * S)
            _draw_arrow(d, a_out, CORAL if pass_idx == 2 else BORDER, width=(4 if pass_idx == 2 else 2) * S)
            _draw_arrow(d, a_fin, CORAL if pass_idx == 2 else BORDER, width=(4 if pass_idx == 2 else 2) * S)

            # Draw glowing flow pulse dot along active trajectory
            if pass_idx == 0:
                if local_t < 0.35:
                    pt = _polyline_point(a1, local_t / 0.35)
                elif local_t < 0.70:
                    pt = _polyline_point([(340 * S, 266 * S), (780 * S, 310 * S)], (local_t - 0.35) / 0.35)
                else:
                    pt = _polyline_point(a_loop, (local_t - 0.70) / 0.30)
            elif pass_idx == 1:
                if local_t < 0.55:
                    pt = _polyline_point([(340 * S, 226 * S), (780 * S, 310 * S)], local_t / 0.55)
                else:
                    pt = _polyline_point(a_loop, (local_t - 0.55) / 0.45)
            else:
                if local_t < 0.45:
                    pt = _polyline_point([(340 * S, 226 * S), (780 * S, 272 * S)], local_t / 0.45)
                elif local_t < 0.75:
                    pt = _polyline_point(a_out, (local_t - 0.45) / 0.30)
                else:
                    pt = _polyline_point(a_fin, (local_t - 0.75) / 0.25)

            r_dot = 9 * S
            d.ellipse([pt[0] - r_dot, pt[1] - r_dot, pt[0] + r_dot, pt[1] + r_dot], fill=pcol, outline="#FFFFFF", width=2 * S)

            # Bottom Strip 1: Per-Pass Logical KV Cache Slots
            kv_box = [48 * S, 502 * S, 780 * S, 688 * S]
            d.rounded_rectangle(kv_box, radius=14 * S, fill=CARD, outline=BORDER, width=2 * S)
            d.text((66 * S, 514 * S), "Logical KV Cache Isolation (per core pass, sliding=1024 + full k_eq_v)", fill=INK, font=f_h2)
            slot_w = 216 * S
            for s_idx in range(3):
                sx1 = (66 + s_idx * 232) * S
                sy1 = 550 * S
                sx2, sy2 = sx1 + slot_w, 670 * S
                filled = s_idx <= pass_idx
                current = s_idx == pass_idx
                scol = pass_colors[s_idx] if filled else BORDER
                d.rounded_rectangle(
                    [sx1, sy1, sx2, sy2],
                    radius=10 * S,
                    fill=_mix_hex(CARD_ALT, scol, 0.14 if current else (0.06 if filled else 0.0)),
                    outline=scol,
                    width=(3 if current else 1) * S,
                )
                d.text((sx1 + 14 * S, sy1 + 12 * S), f"Slot {s_idx} (Pass {s_idx})", fill=scol if filled else MUTED, font=f_badge)
                st_txt = "WRITING NOW" if current else ("Cached (done)" if filled else "Waiting...")
                d.text((sx1 + 14 * S, sy1 + 42 * S), st_txt, fill=INK if filled else MUTED, font=f_mono)
                d.text((sx1 + 14 * S, sy1 + 68 * S), "5x SWA (1024) + 1x Full", fill=MUTED, font=f_small)
                d.text((sx1 + 14 * S, sy1 + 88 * S), "KV len: 6 layers", fill=MUTED, font=f_small)

            # Bottom Strip 2: Budget & Training Footprint Callout
            stat_box = [808 * S, 502 * S, 1236 * S, 688 * S]
            d.rounded_rectangle(stat_box, radius=14 * S, fill=CARD, outline=BORDER, width=2 * S)
            d.text((828 * S, 514 * S), "Pilot Footprint (M5 Pro, 64 GB RAM)", fill=INK, font=f_h2)
            lines = [
                ("Trainable adapters", "14.03M (0.054% of 26B)", INDIGO),
                ("Routed 4-bit experts", "128 / 128 frozen (0 grads)", TEAL),
                ("400-step pilot time", "11.4 min (1.71 s/step)", BLUE),
                ("Peak training RAM", f"{train_summary['max_peak_gb']:.2f} GB (zero swap)", CORAL),
                ("T=1 parity (Gate A)", "0.000e+00 max delta logit", GREEN),
            ]
            for li, (k_txt, v_txt, col) in enumerate(lines):
                yy = (552 + li * 26) * S
                d.text((828 * S, yy), k_txt + ":", fill=MUTED, font=f_body)
                d.text((1008 * S, yy), v_txt, fill=col, font=f_mono_b)

            out_img = img.resize((W, H), Image.Resampling.LANCZOS)
            out_img.save(tmp_dir / f"frame_{fi:04d}.png")

        _encode_gif(tmp_dir, out_path, fps=FPS)


# ---------------------------------------------------------------------------
# 2. Outcomes Infographic PNG (02_outcomes_infographic.png)
# ---------------------------------------------------------------------------
def build_outcomes_png(out_path: Path, summary: dict[str, Any], train_rows: list[dict[str, Any]]) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": BORDER,
            "axes.linewidth": 1.0,
            "figure.facecolor": BG,
            "axes.facecolor": CARD,
        }
    )

    fig = plt.figure(figsize=(10.0, 6.25), dpi=160, facecolor=BG)
    # Manual axes layout for exact whitespace and clean header/footer
    fig.text(
        0.045,
        0.945,
        "Pilot Outcomes: 3 Internal Passes Double Hard-Slice Accuracy While Halving Thinking Length",
        fontsize=14.5,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.913,
        "Paired greedy evaluation on Gemma 4 26B-A4B (OptiQ-4bit), ckpt_400 (14.03M trainable params, 19.74 GB peak training RAM)",
        fontsize=9.2,
        color=MUTED,
    )

    arms = ["T1_base", "T2_loop", "T3_loop", "T3_loopcd"]
    arm_labels = ["T1_base\n(Unmodified)", "T2_loop\n(T=2)", "T3_loop\n(T=3)", "T3_loopcd\n(T=3, w=0.15)"]
    arm_cols = [SLATE, BLUE, TEAL, CORAL]

    # Panel 1 (Top-Left): Paired Accuracy by Benchmark
    ax1 = fig.add_axes([0.055, 0.52, 0.42, 0.335])
    cats = ["gsm8k_think", "humaneval_plus", "aime_2024", "overall_30_hard"]
    cat_labels = ["GSM8K\n(n=10)", "HumanEval+\n(n=10)", "AIME 2024\n(n=10)", "Overall Hard\n(n=30)"]
    x = np.arange(len(cats))
    w = 0.19
    for ai, (arm, col) in enumerate(zip(arms, arm_cols)):
        vals = [summary[arm][c]["acc"] * 100.0 for c in cats]
        bars = ax1.bar(x + (ai - 1.5) * w, vals, width=w, color=col, label=arm, edgecolor="none", zorder=3)
        for bi, val in enumerate(vals):
            if ai in (0, 3):  # Label baseline & winning arm to stay clean
                ax1.text(
                    bars[bi].get_x() + bars[bi].get_width() / 2.0,
                    val + 2.0,
                    f"{val:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if ai == 3 else "normal",
                    color=col if ai == 3 else MUTED,
                )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, fontsize=8.3, color=INK)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Accuracy (%)", fontsize=8.5, color=MUTED)
    ax1.set_title("A. Accuracy Across Reasoning Benchmarks (+13 / -0 net wins)", loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=8, colors=MUTED)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)

    # Panel 2 (Top-Right): Mean <think> Tokens & Token-Cap Truncations
    ax2 = fig.add_axes([0.555, 0.52, 0.41, 0.335])
    think_toks = [summary[a]["overall_30_hard"]["mean_think_tokens"] for a in arms]
    caps = [summary[a]["overall_30_hard"]["caps"] for a in arms]
    bx = np.arange(len(arms))
    bars2 = ax2.bar(bx, think_toks, width=0.52, color=arm_cols, zorder=3)
    for i, (b, tk, cp) in enumerate(zip(bars2, think_toks, caps)):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            tk + 35,
            f"{tk:.0f} tok\n({cp} caps)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if i == 3 else "normal",
            color=CORAL if i == 3 else INK,
        )
    ax2.annotate(
        "-57.6% <think> tokens\n20 -> 6 caps (-70%)",
        xy=(3.0, think_toks[3] + 245),
        xytext=(1.70, 1200),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.3},
        fontsize=8.2,
        fontweight="bold",
        color=CORAL,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF7ED", "ec": CORAL, "lw": 0.9},
    )
    ax2.set_xticks(bx)
    ax2.set_xticklabels(arm_labels, fontsize=8.0, color=INK)
    ax2.set_ylim(0, 1620)
    ax2.set_ylabel("Mean <think> Tokens", fontsize=8.5, color=MUTED)
    ax2.set_title("B. External Reasoning Compression (Overall 30 Hard)", loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=8, colors=MUTED)

    # Panel 3 (Bottom-Left): Accuracy vs Wall-Clock Time per Question
    ax3 = fig.add_axes([0.055, 0.10, 0.42, 0.315])
    walls = [summary[a]["overall_30_hard"]["mean_wall_s"] for a in arms]
    accs = [summary[a]["overall_30_hard"]["acc"] * 100.0 for a in arms]
    ax3.plot(walls, accs, color=BORDER, lw=1.4, linestyle="--", zorder=2)
    label_pos = [
        (26.5, 40.5, "left"),    # T1_base
        (16.6, 54.0, "center"),  # T2_loop
        (20.9, 71.0, "left"),    # T3_loop
        (17.6, 81.5, "center"),  # T3_loopcd
    ]
    for i, (arm, wx, ay, col) in enumerate(zip(arms, walls, accs, arm_cols)):
        ax3.scatter([wx], [ay], s=140 if i == 3 else 100, color=col, edgecolors="#FFFFFF", linewidth=1.6, zorder=4)
        lx, ly, ha = label_pos[i]
        ax3.text(
            lx,
            ly,
            f"{arm}\n{ay:.1f}% @ {wx:.1f}s",
            ha=ha,
            fontsize=7.8,
            fontweight="bold" if i == 3 else "normal",
            color=col,
        )
    ax3.annotate(
        "1.62x faster wall-clock\n+43.3 pp accuracy",
        xy=(walls[3] + 0.5, accs[3] - 1.5),
        xytext=(23.8, 55.0),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.3},
        fontsize=8.0,
        fontweight="bold",
        color=CORAL,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF7ED", "ec": CORAL, "lw": 0.9},
    )
    ax3.set_xlim(13.5, 33.5)
    ax3.set_ylim(22, 95)
    ax3.set_xlabel("Mean Wall-Clock Time per Question (s)  [lower is faster]", fontsize=8.3, color=MUTED)
    ax3.set_ylabel("Accuracy (%)", fontsize=8.5, color=MUTED)
    ax3.set_title("C. Pareto Frontier: Accuracy vs Wall-Clock Latency", loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
    ax3.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.tick_params(labelsize=8, colors=MUTED)

    # Panel 4 (Bottom-Right): Real 400-step Training Loss Trajectory
    ax4 = fig.add_axes([0.555, 0.10, 0.41, 0.315])
    steps = np.array([r["step"] for r in train_rows], dtype=float)
    losses = np.array([r["loss"] for r in train_rows], dtype=float)
    win = 20
    roll = np.convolve(losses, np.ones(win) / win, mode="valid")
    roll_steps = steps[win - 1 :]
    ax4.plot(steps, losses, color="#CBD5E1", lw=0.8, alpha=0.85, label="Raw step loss", zorder=2)
    ax4.plot(roll_steps, roll, color=BLUE, lw=2.2, label="20-step rolling mean", zorder=3)
    early40 = float(losses[:40].mean())
    last40 = float(losses[-40:].mean())
    ax4.scatter([20, 380], [early40, last40], color=[SLATE, CORAL], s=55, zorder=4)
    ax4.text(28, early40 + 0.35, f"First 40 mean: {early40:.2f}", fontsize=8.0, color=SLATE, fontweight="bold")
    ax4.text(230, last40 + 0.55, f"Last 40 mean: {last40:.2f}\n(11.4 min, peak 19.74 GB)", fontsize=8.0, color=CORAL, fontweight="bold")
    ax4.set_xlim(0, 405)
    ax4.set_ylim(0, max(5.2, float(losses.max()) * 1.05))
    ax4.set_xlabel("Optimizer Step (grad_accum=2, seq_len=768)", fontsize=8.3, color=MUTED)
    ax4.set_ylabel("Total Loss (CE + KL)", fontsize=8.5, color=MUTED)
    ax4.set_title("D. 400-Step Detached-Stem Training Curve", loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
    ax4.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.tick_params(labelsize=8, colors=MUTED)
    ax4.legend(frameon=False, fontsize=7.6, loc="upper right")

    fig.text(
        0.045,
        0.018,
        "Source: runs/eval_pilot_v1/summary.json & runs/pilot_gemma4_v1/train.jsonl  |  Control check gsm8k_direct (n=20): T1_base 50%, T2_loop 55%, T3_loop 55%, T3_loopcd 50%",
        fontsize=7.6,
        color=MUTED,
    )
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Animated Think-Chain Race GIF (03_loop_depth_vs_think.gif)
# ---------------------------------------------------------------------------
def build_race_gif(out_path: Path) -> None:
    """Animate real wall-clock and token race across 3 paired wins (GSM8K, HumanEval+, AIME)."""
    t1 = {
        (r["benchmark"], r["idx"]): r
        for r in (json.loads(l) for l in (ROOT / "runs/eval_pilot_v1/T1_base.jsonl").read_text().splitlines() if l.strip())
    }
    t3 = {
        (r["benchmark"], r["idx"]): r
        for r in (json.loads(l) for l in (ROOT / "runs/eval_pilot_v1/T3_loopcd.jsonl").read_text().splitlines() if l.strip())
    }

    picks = [
        ("GSM8K #2", ("gsm8k_think", 2), 1024, "Gold: 70000"),
        ("HumanEval+ #6", ("humaneval_plus", 6), 1536, "Unit tests pass"),
        ("AIME 2024 #9", ("aime_2024", 9), 2048, "Gold: 116"),
    ]
    rows_data = []
    for title, key, cap_tok, note in picks:
        r1, r3 = t1[key], t3[key]
        rows_data.append(
            {
                "title": title,
                "note": note,
                "cap": cap_tok,
                "t1_wall": float(r1["wall_s"]),
                "t1_think": int(r1["think_tokens"]),
                "t1_tot": int(r1["total_tokens"]),
                "t3_wall": float(r3["wall_s"]),
                "t3_think": int(r3["think_tokens"]),
                "t3_tot": int(r3["total_tokens"]),
                "t3_pred": str(r3["pred"]),
            }
        )

    W, H = 1280, 720
    S = 2
    FPS = 15
    T_MAX_SEC = 52.0
    RACE_FRAMES = 105  # 7.0s animating 0s -> 52s
    HOLD_FRAMES = 36   # 2.4s hold on final scores
    TOTAL_FRAMES = RACE_FRAMES + HOLD_FRAMES

    f_title = _font(30 * S, bold=True)
    f_sub = _font(15 * S)
    f_h2 = _font(18 * S, bold=True)
    f_body = _font(14 * S)
    f_mono = _font(13 * S, mono=True)
    f_mono_b = _font(14 * S, bold=True, mono=True)
    f_clock = _font(22 * S, bold=True, mono=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for fi in range(TOTAL_FRAMES):
            frac = min(1.0, fi / float(RACE_FRAMES - 1))
            sim_t = frac * T_MAX_SEC

            img = Image.new("RGB", (W * S, H * S), BG)
            d = ImageDraw.Draw(img)

            # Header
            d.text((48 * S, 26 * S), "Why Looping Beats Long CoT: Real Problem Wall-Clock Race", fill=INK, font=f_title)
            d.text(
                (48 * S, 66 * S),
                "Paired runs from eval_pilot_v1: T3_loopcd solves inside 100-325 <think> tokens while T1_base loops until truncation",
                fill=MUTED,
                font=f_sub,
            )

            # Clock pill
            cx1, cy1, cx2, cy2 = 1018 * S, 26 * S, 1232 * S, 76 * S
            d.rounded_rectangle([cx1, cy1, cx2, cy2], radius=12 * S, fill=CARD, outline=CORAL, width=2 * S)
            d.text((1038 * S, 37 * S), f"t = {sim_t:4.1f}s", fill=CORAL, font=f_clock)

            # Legend strip
            d.rounded_rectangle([48 * S, 102 * S, 1232 * S, 138 * S], radius=8 * S, fill=CARD_ALT)
            d.ellipse([66 * S, 113 * S, 80 * S, 127 * S], fill=CORAL)
            d.text((88 * S, 110 * S), "<think>", fill=INK, font=f_body)
            d.ellipse([162 * S, 113 * S, 176 * S, 127 * S], fill=TEAL)
            d.text((184 * S, 110 * S), "final answer (T3_loopcd)", fill=INK, font=f_body)
            d.ellipse([420 * S, 113 * S, 434 * S, 127 * S], fill=SLATE)
            d.text((442 * S, 110 * S), "T1_base (1 pass, hits token cap)", fill=INK, font=f_body)
            d.text((940 * S, 110 * S), "Bar width = tokens / budget", fill=MUTED, font=f_mono)

            lane_x = 232 * S
            bar_x0 = 336 * S
            bar_max_w = 570 * S
            status_x = 928 * S

            for ri, row in enumerate(rows_data):
                cy = (158 + ri * 176) * S
                card = [48 * S, cy, 1232 * S, cy + 158 * S]
                d.rounded_rectangle(card, radius=14 * S, fill=CARD, outline=BORDER, width=2 * S)

                # Left problem label column
                d.text((66 * S, cy + 20 * S), row["title"], fill=INK, font=f_h2)
                d.text((66 * S, cy + 52 * S), row["note"], fill=MUTED, font=f_body)
                d.text((66 * S, cy + 78 * S), f"Cap: {row['cap']} tok", fill=MUTED, font=f_mono)

                # T3_loopcd lane
                y_t3 = cy + 26 * S
                d.text((lane_x, y_t3 + 8 * S), "T3_loopcd", fill=CORAL, font=f_mono_b)
                d.rounded_rectangle([bar_x0, y_t3, bar_x0 + bar_max_w, y_t3 + 38 * S], radius=8 * S, fill=CARD_ALT)
                p3 = min(1.0, sim_t / row["t3_wall"])
                tok3_now = round(p3 * row["t3_tot"])
                w3 = max(14 * S, int((tok3_now / float(row["cap"])) * bar_max_w))
                # Draw think portion + answer portion
                w3_think = int((min(tok3_now, row["t3_think"]) / float(row["cap"])) * bar_max_w)
                if w3 > 0:
                    d.rounded_rectangle([bar_x0, y_t3, bar_x0 + max(14 * S, w3), y_t3 + 38 * S], radius=8 * S, fill=TEAL)
                if w3_think > 0:
                    d.rounded_rectangle([bar_x0, y_t3, bar_x0 + max(12 * S, w3_think), y_t3 + 38 * S], radius=8 * S, fill=CORAL)

                if sim_t >= row["t3_wall"]:
                    badge_col = GREEN
                    st_txt = f"SOLVED  {row['t3_wall']:.1f}s ({row['t3_think']} <think>)"
                else:
                    badge_col = CORAL
                    st_txt = f"thinking... {tok3_now} tok"
                d.text((status_x, y_t3 + 9 * S), st_txt, fill=badge_col, font=f_mono_b)

                # T1_base lane
                y_t1 = cy + 88 * S
                d.text((lane_x, y_t1 + 8 * S), "T1_base", fill=SLATE, font=f_mono_b)
                d.rounded_rectangle([bar_x0, y_t1, bar_x0 + bar_max_w, y_t1 + 38 * S], radius=8 * S, fill=CARD_ALT)
                p1 = min(1.0, sim_t / row["t1_wall"])
                tok1_now = round(p1 * row["t1_tot"])
                w1 = max(14 * S, int((tok1_now / float(row["cap"])) * bar_max_w))
                d.rounded_rectangle(
                    [bar_x0, y_t1, bar_x0 + w1, y_t1 + 38 * S],
                    radius=8 * S,
                    fill=SLATE,
                )
                if sim_t >= row["t1_wall"]:
                    # Distinct red cap-wall marker on the right end
                    d.rounded_rectangle(
                        [bar_x0 + w1 - 10 * S, y_t1, bar_x0 + w1, y_t1 + 38 * S],
                        radius=4 * S,
                        fill=RED,
                    )
                    st1_txt = f"CAP HIT {row['t1_wall']:.1f}s ({row['t1_think']} tok, FAIL)"
                    st1_col = RED
                else:
                    st1_txt = f"rambling... {tok1_now}/{row['cap']} tok"
                    st1_col = MUTED
                d.text((status_x, y_t1 + 9 * S), st1_txt, fill=st1_col, font=f_mono_b)

            # Footer summary bar
            d.text(
                (48 * S, 686 * S),
                "Hard-slice totals (n=30):  T1_base 10/30 (33.3%, 28.55 s/q)   ->   T3_loopcd 23/30 (76.7%, 17.62 s/q, 0 regressions)",
                fill=MUTED,
                font=f_body,
            )

            img.resize((W, H), Image.Resampling.LANCZOS).save(tmp_dir / f"frame_{fi:04d}.png")

        _encode_gif(tmp_dir, out_path, fps=FPS)


# ---------------------------------------------------------------------------
# 4. Speculative Speedup Infographic PNG (04_speculative_speedup.png)
# ---------------------------------------------------------------------------
def build_speculative_png(out_path: Path, spec_bench: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": BORDER,
            "axes.linewidth": 1.0,
            "figure.facecolor": BG,
            "axes.facecolor": CARD,
        }
    )

    arms_data = spec_bench["arms"]
    fig = plt.figure(figsize=(10.0, 6.0), dpi=160, facecolor=BG)

    fig.text(
        0.045,
        0.945,
        "Zero-Shot MTP Drafting Restores Interactive Speed on Top of 3-Pass Reasoning",
        fontsize=14.2,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.912,
        "4-layer Google Gemma 4 Assistant (BF16, 0.81 GiB) paired with Looped Gemma 4 across 10 hard prompts (max_tokens=512, 18.88 GB peak)",
        fontsize=9.1,
        color=MUTED,
    )

    # Panel A (Left): Throughput (tok/s) & Wall-clock per Prompt
    ax1 = fig.add_axes([0.145, 0.12, 0.345, 0.72])
    order = [
        ("T1_base", "T1_base\n(Non-spec)", SLATE),
        ("T1_base_stock_asst", "T1_base +\nStock K=4", BLUE),
        ("T3_loopcd", "T3_loopcd\n(Non-spec)", "#94A3B8"),
        ("T3_loopcd_calib_asst", "T3_loopcd +\nCalib v2 K=4", AMBER),
        ("T3_loopcd_stock_asst_k5", "T3_loopcd +\nStock K=5", TEAL),
        ("T3_loopcd_stock_asst", "T3_loopcd +\nStock K=4 (Best)", CORAL),
    ]
    y = np.arange(len(order))
    tps = [arms_data[k]["mean_tok_per_s"] for k, _, _ in order]
    walls = [arms_data[k]["mean_wall_s"] for k, _, _ in order]
    cols = [c for _, _, c in order]

    bars = ax1.barh(y, tps, height=0.58, color=cols, zorder=3)
    for i, (b, tp, wl) in enumerate(zip(bars, tps, walls)):
        is_star = i == len(order) - 1
        ax1.text(
            tp + 1.8,
            b.get_y() + b.get_height() / 2.0,
            f"{tp:.1f} tok/s\n({wl:.2f}s/q)",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if is_star else "normal",
            color=CORAL if is_star else INK,
        )
    ax1.axvline(arms_data["T1_base"]["mean_tok_per_s"], color=SLATE, lw=1.1, ls=":", zorder=2)
    ax1.annotate(
        "65.3 tok/s (+64% vs T3_loopcd)\n2.16x faster wall/q than T1_base",
        xy=(101.0, y[-1] - 0.15),
        xytext=(74.0, 2.05),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2, "connectionstyle": "arc3,rad=0.28"},
        fontsize=7.4,
        fontweight="bold",
        color=CORAL,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF7ED", "ec": CORAL, "lw": 0.9},
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in order], fontsize=8.0, color=INK)
    ax1.set_xlim(0, 144)
    ax1.set_xlabel("Mean Decode Throughput (tok/s)", fontsize=8.5, color=MUTED)
    ax1.set_title("A. Throughput & Mean Wall-Clock per Prompt", loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=8, colors=MUTED)

    # Panel B (Top-Right): Per-Position Acceptance Curve (pos 1..4)
    ax2 = fig.add_axes([0.555, 0.51, 0.41, 0.33])
    pos = np.array([1, 2, 3, 4])
    curves = [
        ("T1_base_stock_asst", "T1_base + Stock (mean 3.240/step)", BLUE, "o"),
        ("T3_loopcd_stock_asst", "T3_loopcd + Stock (mean 3.074/step)", CORAL, "s"),
        ("T3_loopcd_calib_asst", "T3_loopcd + Calib v2 (mean 2.961/step)", AMBER, "^"),
    ]
    for key, lbl, col, mk in curves:
        acc_pct = [v * 100.0 for v in arms_data[key]["per_pos_accept"]]
        ax2.plot(pos, acc_pct, marker=mk, markersize=6, lw=2.1, color=col, label=lbl, zorder=3)
    ax2.text(1.04, 86.0, "88.1%", fontsize=7.6, color=CORAL, fontweight="bold")
    ax2.text(1.04, 93.3, "91.3%", fontsize=7.6, color=AMBER, fontweight="bold")
    ax2.text(4.06, 80.3, "80.1%", fontsize=7.6, color=CORAL, fontweight="bold", va="center")
    ax2.text(4.06, 78.4, "79.0%", fontsize=7.6, color=AMBER, fontweight="bold", va="center")
    ax2.set_xticks(pos)
    ax2.set_xticklabels([f"Draft Pos {p}" for p in pos], fontsize=8.3, color=INK)
    ax2.set_xlim(0.78, 4.38)
    ax2.set_ylim(74, 96.5)
    ax2.set_ylabel("Conditional Accept (%)", fontsize=8.5, color=MUTED)
    ax2.set_title("B. Per-Position Draft Acceptance Rate (K=4)", loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
    ax2.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=8, colors=MUTED)
    ax2.legend(frameon=False, fontsize=7.4, loc="lower left")

    # Panel C (Bottom-Right): Clean MTP Verify/Rollback Schematic
    ax3 = fig.add_axes([0.555, 0.10, 0.41, 0.30])
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, 100)
    ax3.axis("off")
    ax3.set_title("C. Lossless Multi-Pass MTP Verify Loop", loc="left", fontsize=10, fontweight="bold", color=INK, pad=4)

    def _box(bx, by, bw, bh, title, body, col=BORDER, bg=CARD):
        p = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.4,rounding_size=3.0", facecolor=bg, edgecolor=col, linewidth=1.4)
        ax3.add_patch(p)
        ax3.text(bx + bw / 2.0, by + bh * 0.68, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK)
        ax3.text(bx + bw / 2.0, by + bh * 0.30, body, ha="center", va="center", fontsize=7.0, color=MUTED)

    _box(2, 54, 28, 36, "LoopedGemma4", "T=3 + LoopCD\nh_last + shared_kv", CORAL, "#FFF7ED")
    _box(36, 54, 30, 36, "4L BF16 Drafter", "K=4 sequential\n[tok_emb, h] -> d1..d4", INDIGO, "#EEF2FF")
    _box(72, 54, 26, 36, "M=5 Verify", "1 batched target pass\naccepts 3.07 + 1 bonus", TEAL, "#F0FDFA")
    _box(20, 8, 60, 28, "KV Cache & shared_kv Rollback", "Trim (K - n_acc) tokens across RotatingKVCache + KVCache\n100% CPU FP32 lossless; 99.16% GPU M>1 match (max gap <= 0.625)", BORDER, CARD_ALT)

    ax3.annotate("", xy=(35.5, 72), xytext=(30.5, 72), arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.3})
    ax3.annotate("", xy=(71.5, 72), xytext=(66.5, 72), arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.3})
    ax3.annotate("", xy=(80.5, 37.5), xytext=(85.0, 53.5), arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.3})
    ax3.annotate("", xy=(16.0, 53.5), xytext=(20.0, 37.5), arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.3})

    fig.text(
        0.045,
        0.02,
        "Source: runs/eval_pilot_v1/speculative_bench.json  |  Note: Unspeculative T3_loopcd emits 51.1% fewer tokens than T1_base on these 10 prompts (2410 vs 4924).",
        fontsize=7.6,
        color=MUTED,
    )
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "runs/eval_pilot_v1/summary.json").read_text())
    train_rows = [json.loads(l) for l in (ROOT / "runs/pilot_gemma4_v1/train.jsonl").read_text().splitlines() if l.strip()]
    spec_bench = json.loads((ROOT / "runs/eval_pilot_v1/speculative_bench.json").read_text())

    train_summary = {
        "max_peak_gb": max(float(r["peak_gb"]) for r in train_rows),
    }

    print("1/4 Building 01_architecture_loop.gif ...")
    build_architecture_gif(ASSETS / "01_architecture_loop.gif", train_summary)

    print("2/4 Building 02_outcomes_infographic.png ...")
    build_outcomes_png(ASSETS / "02_outcomes_infographic.png", summary, train_rows)

    print("3/4 Building 03_loop_depth_vs_think.gif ...")
    build_race_gif(ASSETS / "03_loop_depth_vs_think.gif")

    print("4/4 Building 04_speculative_speedup.png ...")
    build_speculative_png(ASSETS / "04_speculative_speedup.png", spec_bench)

    print("Done. Generated assets:")
    for p in sorted(ASSETS.iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
