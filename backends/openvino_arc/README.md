# Intel Arc / OpenVINO GPU Backend for `gemmaloop`

Experimental non-MLX backend that loads `seraphimserapis/Looped-Gemma-4-26B-A4B-it` (`ckpt_400.safetensors`, `54 MB`) **zero-shot** onto the Intel Arc OpenVINO BITCOS Mixed-Ternary build ([`TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770`](https://huggingface.co/TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770)) with zero-shot Official 4-layer Gemma 4 MTP speculative decoding (`Split-K=128`) on a **single 16 GB consumer Intel Arc A770**.

---

## Architecture & VRAM Footprint (Single 16 GB Arc A770, Full `256k` Context)

- **Zero trunk weight duplication (`0 MB` extra MoE weights):** Unrolls `L12..L17` for passes `1..T-1` inside a single OpenVINO GPU graph while reusing Pass 0's exact `Constant` weight nodes (all 128 frozen BITCOS/INT4 routed experts remain 100% untouched).
- **4 minimal additive OpenCL kernels:** Adds pre-folded `(p_idx, rem_idx)` LoRA deltas right before Q/K-norm+RoPE (`QKVSlAdd`, `QKVGlAdd`), before GeGLU (`MGUAdd`), and inside the MoE router (`RouterAdd`). Runtime graph compiles with **`0` GPU Reorders** and `bfyx` linear layouts everywhere.
- **Isolated per-pass KV caches (`80` total KV variables at `T=3`, full `262,144`-token context):**
  - Steady / active peak VRAM on a single headless Intel Arc A770 16 GB (`GPU.0`): **`14.32 GiB` (`15.377 GB`) / `16.00 GiB`** (`1.68 GiB` free headroom), **`0.028 → 0.028 GB` flat shared (`0.000 GB` model spill)**.
- **Dynamic `loop_omega` scalar input:** Supports both `T3_loop` (`omega=0.0`) and `T3_loopcd` (`omega=0.15`) inside one compiled model without recompiling.
- **Zero-shot Official MTP (`mtp_assistant.xml`):** Shares Coda `L28`/`L29` KV zero-copy via `USM_DEVICE_BUFFER` `RemoteTensor`s (`0 MB` extra KV VRAM).

---

## Quickstart (Windows + Python 3.12 + Intel Arc A770 16 GB)

1. Set up the self-contained OpenVINO `2026.4.1-63022` environment from [`TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770`](https://huggingface.co/TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770) (`README_run.md`).
2. Download `ckpt_400.safetensors` from [`seraphimserapis/Looped-Gemma-4-26B-A4B-it`](https://huggingface.co/seraphimserapis/Looped-Gemma-4-26B-A4B-it).
3. Run:

```powershell
python backends/openvino_arc/run_looped_ov.py `
  --release-dir "C:\path\to\Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770" `
  --adapter "C:\path\to\ckpt_400.safetensors" `
  --device GPU.0 `
  --num-passes 3 `
  --omega 0.0 `
  --show-thinking `
  --prompt "Write a Python function to find the longest palindromic substring."
```

---

## Verification & Zero-Shot Cross-Hardware / Cross-Quantization Findings

### 1. Port Integrity & Parity Gates (`GPU.0`, Intel Arc A770 16 GB)

| Check | Result |
|---|---|
| **Gate A (`--zero-ablate`, `T=2` vs. Stock `T=1`)** | **Exact token-for-token match** (`top1_val_diff = 0.00013`) |
| **Isolated `+Add` kernels (`M=4` vs `M=1` & vs NumPy)** | `QKVSlAdd = 0.000000` · `QKVGlAdd = 0.000000` · `MGUAdd = 0.000000` · `RouterAdd = 0.000000` |
| **Runtime graph layouts / Reorders / NaNs** | `0` GPU Reorders · `0` blocked layouts (`bfyx` everywhere) · `0` NaNs |
| **Single-Card `GPU.0` Active VRAM (`T=3`, `256k` KV + MTP)** | **`14.32 GiB` (`15.377 GB`)** peak dedicated · **`0.000 GB`** model shared spill |

### 2. Zero-Shot Transfer (`OptiQ-4bit` MLX `ckpt_400` → `BITCOS mixed-ternary` OpenVINO)

Measured on Intel Arc A770 16 GB with unmodified Official Gemma 4 MTP (`Split-K=128`):

| Benchmark | Stock BITCOS (`T1_base`) | **`T3_loop` (`omega=0.0`, `ckpt_400` zero-shot)** | Notes |
|---|---|---|---|
| **Short Hard Pilot** (`n=6`, `2048` cap, greedy `temp=0.0`) | `1/6` (`16.7%`, `5` caps) · `89.8 tok/s` · `22.70s`/Q | **`5/6` (`83.3%`, `0` think caps)** · **`62.2 tok/s`** *(peak `82.9`)* · **`14.54s`/Q** (`1.56×` faster) · **`80.3%`** zero-shot MTP | `T3_loopcd` (`omega=0.15`): `4/6`, `62.9 tok/s`, `79.3%` MTP |
| **Official `IFEval-50`** (`temp=1.0`, `top_p=0.95`, `top_k=64`) | `96.0%` strict / `98.0%` loose · `3,348` avg think · `59.5 min` | **`92.0%`** strict / `92.0%` loose (`46/50`) · **`997` avg think (`-70.2%`)** · `0` loops · **`18.5 min` (`3.22×` faster)** | Strong general instruction retention |
| **Partial `IFEval-541`** (`n=252/541`, `temp=1.0`) | `91.1%` strict / `93.2%` loose · `5,712` avg tok · `14` loops | **`88.5%`** strict / **`90.1%`** loose · **`1,804` avg tok (`-68.4%`)** · `2` loops | Holds within ~3 pp at `3.2×` fewer tokens |
| **Official `LiveCodeBench-50`** (`64k` cap, `temp=1.0`, `top_p=0.95`, `top_k=64`) | **`62.0%` (`31/50`)** · E `6/6`, M `16/19`, H `9/25` | **`32.0%` (`16/50`)** · E `5/6`, M `7/19`, H `4/25` · `51.2 tok/s` · `2` trunc · `3` no-code | **Actionable v0.2 training finding (see below)** |

### 3. Diagnostic Findings for `gemmaloop` v0.2 Training

Because Gate A and all custom kernels verified bit-exact (`0` bugs, `0` NaNs), the `LiveCodeBench-50` drop (`62% → 32%`) isolates an important limitation of the `v0.1-pilot` (`400` steps, `seq_len=768`):

1. **Out-of-distribution `<|channel>thought ... <channel|>` closure past `seq_len=768`:** On `16+/50` LiveCodeBench problems (all prompts `391–1,795` tokens), `think_closed` was `False` (`avg_answer_tokens = 6,899`), causing chain-of-thought comments and placeholder stubs to leak into Python code blocks (`NameError` / runtime failures).
2. **Over-aggressive thought compression on hard/medium algorithms:** On problems where Stock BITCOS reasoned for `8k–22k` tokens and passed, `ckpt_400` frequently stopped after `368–1,430` tokens and emitted subtly buggy algorithms.
3. **Greedy long-horizon repetition collapse:** Re-testing failed LiveCodeBench prompts (`428–474` prompt tokens) at `temperature=0.0` greedy still failed to close `<channel|>` and degenerated into `16,384`-token repetition loops.

**Recommended v0.2 training targets:** Longer training sequences (`seq_len >= 2048–4096`), long-horizon competitive coding rollouts, and explicit `<channel|>` boundary retention loss so `T=3` keeps its impressive `3×` thinking compression on short tasks without regressing long-horizon coding.
