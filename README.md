# gemmaloop

**Experimental frozen-trunk recurrent-depth (`gated_workspace`) adapter and speculative decoding port for `google/gemma-4-26B-A4B-it` in Apple MLX.**

* **Adapter weights (`54 MB`):** [`seraphimserapis/Looped-Gemma-4-26B-A4B-it`](https://huggingface.co/seraphimserapis/Looped-Gemma-4-26B-A4B-it) (`ckpt_400.safetensors`)
* **Technical write-up:** [docs/WRITEUP.md](docs/WRITEUP.md)

Looping a single 6-layer macro-block internally (`T=3` passes plus `LoopCD-Hidden` at `omega=0.15`) doubles reasoning accuracy on a 30-problem hard pilot slice (`33.3%` to `76.7%`, zero regressions) while cutting mean `<think>` length by `57.6%` (`1316.4` down to `557.9` tokens) and running `1.62x` faster per question (`17.62 s` vs `28.55 s`). Pairing the looped model with Google's unmodified 4-layer `gemma-4-26B-A4B-it-assistant` (`0.81 GiB` BF16) restores decode throughput to `65.28 tok/s` (`2.16x` faster wall-clock per prompt than unspeculative `T1_base` at `18.88 GB` peak RAM).

> [!NOTE]
> **Pilot status (`v0.1-pilot`).** These numbers come from a 400-step pilot (`11.4 minutes` on a 64 GB MacBook Pro with Apple M5 Pro) evaluated on 30 hard prompts plus 20 direct controls. Read [the full technical write-up](docs/WRITEUP.md) for the complete training setup, calibration experiments, and limitations.

---

## Credits and prior art

* **Architecture and training design by [Jason Titus](https://github.com/jasontitus/loopedqwen) ([`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen), [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)).** This repository ports Jason's frozen-trunk `gated_workspace` recurrent-depth architecture, zero-initialized `WorkspaceEntry` and `CrossPassMixer` pass conditioning, detached-stem top-K KL retention training loop, `LoopCD-Hidden` inference extrapolation, and frozen-experts MoE pattern to Gemma 4 in MLX. His MIT copyright notice is preserved in [NOTICE](NOTICE).
* **Base model and MTP drafter by Google DeepMind.** Targets [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) and Google's Apache 2.0 4-layer drafter [`google/gemma-4-26B-A4B-it-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant).
* **Base 4-bit mixed-precision checkpoint by [`mlx-optiq`](https://mlx-optiq.com).** Uses [`mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit) (`17.52 GiB`) as the frozen backbone.

---

## Why loop internally instead of thinking out loud

![Real-problem wall-clock race between T3_loopcd and T1_base](docs/assets/03_loop_depth_vs_think.gif)

---

## Architecture

Gemma 4 26B-A4B stacks 30 layers as 5 macro-blocks of `[5x sliding_attention (window=1024) + 1x full_attention (k_eq_v, p-RoPE)]` with 128 routed MoE experts plus 1 shared dense expert (`hidden_size=2816`). `LoopedGemma4` splits strictly on macro-block boundaries:

* **Prelude (`L0..L11`, 2 macro-blocks, frozen):** Runs once and saves `m0` as the recurrent anchor.
* **Looped Core (`L12..L17`, 1 macro-block, repeated `T` times):** Zero-initialized `WorkspaceEntry` and `CrossPassMixer` (`rank=128`, conditioned on `(pass_idx, remaining_passes)`) keep Pass 0 bit-identical to stock `T=1` (`0.000e+00` delta). Trainable pass-conditioned LoRAs (`rank=16`) adapt attention (`q/k/v/o`), the shared expert, and `mlp.gate` router logits while all 128 routed 4-bit experts stay 100% frozen with `mx.stop_gradient` around `mx.argpartition` top-k indices. Each pass writes to its own logical KV cache slot.
* **LoopCD-Hidden + Coda (`L18..L29`, 2 macro-blocks, top-6 LoRA active at `T>1`):** Applies `LoopCD-Hidden` (`omega=0.15`, RMS-matched) before the Coda during thinking.

![Animated frozen-trunk recurrent depth architecture](docs/assets/01_architecture_loop.gif)

---

## Pilot results

![Pilot outcomes across accuracy, think compression, latency, and training loss](docs/assets/02_outcomes_infographic.png)

### Phase 3 paired evaluation (`ckpt_400`, `14.03M` trainable params, greedy decode)

| Arm | GSM8K Think (`n=10`) | HumanEval+ (`n=10`) | AIME 2024 (`n=10`) | GSM8K Direct (`n=20`) | Overall 30 Hard | Mean `<think>` Tokens | Caps | Speed & Wall / Q |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `T1_base` (stock) | `5/10` (`50%`) | `5/10` (`50%`) | `0/10` (`0%`) | `10/20` (`50%`) | `10/30` (`33.3%`) | `1316.4` | `20` | `49.62 tok/s`, `28.55 s` |
| `T2_loop` (`T=2`) | `9/10` (`90%`) | `8/10` (`80%`) | `3/10` (`30%`) | `11/20` (`55%`) | `20/30` (`66.7%`) | `606.0` | `7` | `43.79 tok/s`, `17.42 s` |
| `T3_loop` (`T=3`) | `10/10` (`100%`) | `9/10` (`90%`) | `3/10` (`30%`) | `11/20` (`55%`) | `22/30` (`73.3%`) | `602.2` | `7` | `38.87 tok/s`, `20.18 s` |
| `T3_loopcd` (`T=3, omega=0.15`) | `10/10` (`100%`) | `9/10` (`90%`) | `4/10` (`40%`) | `10/20` (`50%`) | `23/30` (`76.7%`) | `557.9` (`-57.6%`) | `6` | `39.00 tok/s`, `17.62 s` |

### Phase 4 speculative decoding with `gemma-4-26B-A4B-it-assistant` (`10` hard prompts, `max_tokens=512`)

![Speculative decoding speedup and per-position draft acceptance](docs/assets/04_speculative_speedup.png)

Because all 128 routed experts remain frozen and KL retention anchors Coda representations near base Gemma 4, Google's unmodified stock assistant transfers directly zero-shot (`3.074` accepted drafts per 4-token verify step, `65.28 tok/s`, `3.886 s` mean wall-clock per prompt) and outperformed both LoRA calibration trials overall (`63.56 tok/s` for v2).

| Arm | Draft `K` | Mean Accepted / Step | Accept Rate | Mean `tok/s` (Speedup vs Non-Spec) | Mean Wall / Prompt | Full Forward Match / Max Gap | Peak RAM |
|---|---:|---:|---:|---|---:|---:|---:|
| `T1_base` (non-spec) | - | - | - | `59.51` (`1.00x`) | `8.384 s` | - | `18.58 GB` |
| `T1_base + Stock` | `4` | `3.240` | `81.23%` | `93.63` (`1.573x`) | `5.415 s` | `99.52%` / `0.375` | `18.88 GB` |
| `T3_loopcd` (non-spec) | - | - | - | `39.82` (`1.00x`) | `6.215 s` | - | `18.60 GB` |
| `T3_loopcd + Stock` | `4` | `3.074` | `77.03%` | `65.28` (`1.639x`) | `3.886 s` | `99.16%` / `0.625` | `18.88 GB` |
| `T3_loopcd + Calib v2` | `4` | `2.961` | `74.24%` | `63.56` (`1.596x`) | `4.061 s` | `99.16%` / `0.625` | `18.88 GB` |
| `T3_loopcd + Stock (K=5)` | `5` | `3.556` | `71.27%` | `64.55` (`1.621x`) | `3.928 s` | `99.36%` / `0.250` | `18.88 GB` |

---

## Quickstart

Requires an Apple Silicon Mac (`32 GB+` Unified RAM recommended for inference with speculative drafting, `48 GB+` for training) and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:SeraphimSerapis/gemmaloop.git
cd gemmaloop
uv sync
```

### Run inference (HuggingFace adapter or local checkpoint)

Standard `mlx-lm` does not implement `LoopedGemma4` yet; run prompts via [generate.py](generate.py), which defaults to `--adapter seraphimserapis/Looped-Gemma-4-26B-A4B-it`:

```bash
# Non-speculative T=3 + LoopCD (interactive REPL when --prompt is omitted)
uv run python generate.py \
  --prompt "A store sells notebooks for $3 each and pens for $1.50 each. Maya buys 4 notebooks and 6 pens. How much does she spend?"

# With zero-shot Google Gemma 4 Assistant speculative decoding (K=4, ~65 tok/s)
uv run python generate.py \
  --speculative \
  --show-thinking \
  --prompt "Write a Python function to find the longest palindromic substring."

# Or load a locally trained checkpoint directly
uv run python generate.py \
  --adapter runs/pilot_gemma4_v1/ckpt_400.safetensors \
  --speculative
```

### Verify unit gates, train, and benchmark

```bash
# Synthetic Gate A/B/C and speculative parity unit tests (< 50 MB RAM)
HF_HUB_OFFLINE=1 uv run pytest -v

# Prepare pilot data, train 400 steps, and run paired Phase 3 evaluation
uv run python scripts/prepare_data.py
uv run python train_loop_gemma4.py --steps 400 --out runs/pilot_gemma4_v1
uv run python eval_looped_gemma4.py --ckpt runs/pilot_gemma4_v1/ckpt_400.safetensors --out runs/eval_pilot_v1

# Run Phase 4 zero-shot oracle and 6-arm speculative benchmark
uv run python scripts/oracle_assistant_gemma4.py
uv run python bench_speculative_gemma4.py
```

---

## Repository structure

* [looped_gemma4.py](looped_gemma4.py): `LoopGemma4Config`, `WorkspaceEntry`, `CrossPassMixer`, `LoRALinear`, `Gemma4CoreStep`, router `stop_gradient`, per-pass KV cache management, and `LoopCD-Hidden`.
* [train_loop_gemma4.py](train_loop_gemma4.py): Detached-stem trainer with sparse top-128 KL retention and AdamW weight-decay grouping.
* [eval_looped_gemma4.py](eval_looped_gemma4.py): Paired 4-arm evaluation across GSM8K, HumanEval+, AIME 2024, and GSM8K Direct.
* [gemma4_assistant.py](gemma4_assistant.py): Native MLX port of Google's 4-layer `Gemma4AssistantForCausalLM` (`scale=1.0`, full `n_kv_heads=2`, sliding `n_kv_heads=8`).
* [speculative_gemma4.py](speculative_gemma4.py): Speculative draft/verify loop with `RotatingKVCache` + `KVCache` + `shared_kv_states` rollback.
* [train_assistant_gemma4.py](train_assistant_gemma4.py) & [bench_speculative_gemma4.py](bench_speculative_gemma4.py): Drafter calibration and speculative benchmarking suite.
* [generate.py](generate.py): Single-prompt and interactive CLI runner.
* [scripts/make_visuals.py](scripts/make_visuals.py): Reproducible generator for the 4 charts and GIFs in [docs/assets](docs/assets).
* [docs/WRITEUP.md](docs/WRITEUP.md) & [docs/HF_MODEL_CARD.md](docs/HF_MODEL_CARD.md): Full write-up and HuggingFace model card for `seraphimserapis/Looped-Gemma-4-26B-A4B-it`.

---

## License

Code and pilot adapter weights in this repository are licensed under the [Apache License 2.0](LICENSE) with third-party attributions in [NOTICE](NOTICE). Use of the underlying `google/gemma-4-26B-A4B-it` base weights remains subject to the Gemma Terms of Use.
