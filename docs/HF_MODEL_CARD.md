---
library_name: mlx
license: apache-2.0
base_model: mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit
base_model_relation: adapter
pipeline_tag: text-generation
tags:
  - mlx
  - gemma-4
  - moe
  - recurrent-depth
  - looped-transformer
  - speculative-decoding
  - apple-silicon
  - adapter
---

# Looped-Gemma-4-26B-A4B-it (`v0.1-pilot`, MLX Adapter)

> **Adapter-only experimental release (`54 MB`).** This repository contains only the recurrent-depth adapter weights (`ckpt_400.safetensors` + `ckpt_400.json`) for [`mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit). Standard `mlx-lm` and `transformers` do not natively implement `LoopedGemma4`; use the code in [`SeraphimSerapis/gemmaloop`](https://github.com/SeraphimSerapis/gemmaloop) to load and run these weights.

![Real-problem wall-clock race between T3_loopcd and T1_base](assets/03_loop_depth_vs_think.gif)

## Credits and prior art

* **Recurrent-depth architecture by [Jason Titus](https://github.com/jasontitus/loopedqwen) ([`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen), [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)).** Ported from his MIT-licensed frozen-trunk `gated_workspace` design (`WorkspaceEntry`, `(pass_idx, remaining_passes)`-conditioned `CrossPassMixer`, detached-stem sparse top-K KL retention, `LoopCD-Hidden` extrapolation, and frozen-experts MoE routing).
* **Base model and speculative drafter by Google DeepMind.** Built on [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) and paired at inference with [`google/gemma-4-26B-A4B-it-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant).
* **Base quantization by [`mlx-optiq`](https://mlx-optiq.com).** Trained against [`mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit).

---

## Model overview

`seraphimserapis/Looped-Gemma-4-26B-A4B-it` retrofits a single 6-layer Gemma 4 macro-block (`Layers 12..17`, `5x sliding_attention + 1x full_attention`) to iterate `T=3` passes internally before speaking while keeping all `128` routed 4-bit MoE experts 100% frozen.

![Animated frozen-trunk recurrent depth architecture](assets/01_architecture_loop.gif)

* **Trainable surface:** `14,030,624` parameters (`0.054%` of the 26B base checkpoint), `53.5 MB` on disk (`WorkspaceEntry`, `CrossPassMixer` rank `128`, pass-conditioned LoRA rank `16` on core `q/k/v/o`, shared expert, and `mlp.gate` router, plus Coda top-6 layers active only at `T>1`).
* **Training run:** `400` optimizer steps (`11.4 minutes`, `19.74 GB` peak Metal memory, zero swap) on a 64 GB MacBook Pro (Apple M5 Pro) using a detached `Prelude + Pass 0` stem and top-128 KL retention.
* **T=1 compatibility:** Zero-initialized workspace and mixer modules preserve exact bit-identity (`0.000e+00` max logit delta) at `num_passes=1`.

---

## Pilot evaluation results

All numbers below were measured locally with greedy decoding on an experimental 30-problem hard slice plus 20 direct controls.

![Pilot outcomes across accuracy, think compression, latency, and training loss](assets/02_outcomes_infographic.png)

### Accuracy and thinking compression (30 hard problems + 20 controls)

| Arm | GSM8K Think (`n=10`) | HumanEval+ (`n=10`) | AIME 2024 (`n=10`) | GSM8K Direct (`n=20`) | Overall 30 Hard | Mean `<think>` Tokens | Token-Cap Hits | Mean Wall / Q |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `T1_base` (unmodified) | `50%` | `50%` | `0%` | `50%` | `33.3%` (`10/30`) | `1316.4` | `20` | `28.55 s` |
| `T2_loop` (`T=2`) | `90%` | `80%` | `30%` | `55%` | `66.7%` (`20/30`) | `606.0` | `7` | `17.42 s` |
| `T3_loop` (`T=3`) | `100%` | `90%` | `30%` | `55%` | `73.3%` (`22/30`) | `602.2` | `7` | `20.18 s` |
| `T3_loopcd` (`T=3, omega=0.15`) | `100%` | `90%` | `40%` | `50%` | `76.7%` (`23/30`) | `557.9` (`-57.6%`) | `6` | `17.62 s` (`1.62x`) |

### Zero-shot speculative decoding (`10` hard prompts, `max_tokens=512`)

![Speculative decoding speedup and per-position draft acceptance](assets/04_speculative_speedup.png)

Pairing `T3_loopcd` with Google's unmodified [`google/gemma-4-26B-A4B-it-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) works zero-shot because frozen experts and KL retention keep Coda representations close to base Gemma 4. We tested LoRA calibration on the drafter as well, and left it out because Google's unmodified stock assistant achieved higher overall acceptance (`3.074` vs `2.961`) and throughput (`65.28` vs `63.56 tok/s`).

| Configuration | Draft `K` | Mean Accepted / Step | Accept Rate | Mean Decode `tok/s` | Mean Wall / Prompt | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| `T1_base` (non-spec) | - | - | - | `59.51` | `8.384 s` | `18.58 GB` |
| `T1_base + Stock Assistant` | `4` | `3.240` | `81.23%` | `93.63` | `5.415 s` | `18.88 GB` |
| `T3_loopcd` (non-spec) | - | - | - | `39.82` | `6.215 s` | `18.60 GB` |
| `T3_loopcd + Stock Assistant` | `4` | `3.074` | `77.03%` | `65.28` (`1.639x`) | `3.886 s` | `18.88 GB` |

---

## Usage

```bash
git clone git@github.com:SeraphimSerapis/gemmaloop.git
cd gemmaloop
uv sync

uv run python generate.py \
  --adapter seraphimserapis/Looped-Gemma-4-26B-A4B-it \
  --speculative \
  --prompt "A store sells notebooks for $3 each and pens for $1.50 each. Maya buys 4 notebooks and 6 pens. How much does she spend in total?"
```

Recommended inference parameters: `num_passes=3`, `loop_cd_omega=0.15`, `num_draft=4` with `google/gemma-4-26B-A4B-it-assistant`.

---

## Limitations

* **Pilot evaluation scope:** Evaluated on a 30-problem hard slice and 20 direct GSM8K controls after 400 training steps; full benchmark sweeps (full GSM8K, full HumanEval+, MATH-500) have not yet been run.
* **Quantized Metal BF16 tie-flips:** Exact greedy speculative parity is established on CPU `float32`; on Metal BF16 `OptiQ-4bit`, `M=5` verify vs long prefill reduction differs on `0.48%` to `0.84%` of tokens at tiny logit margins (`<= 0.625`).
* **Runtime requirement:** Requires the custom MLX wrapper in `SeraphimSerapis/gemmaloop` and an Apple Silicon Mac (`32 GB+` Unified RAM recommended when loading base + stock assistant together).

---

## License

The adapter weights and code are released under the **Apache License 2.0** (matching the upstream `gemma-4-26B-A4B-it-assistant` license and preserving Jason Titus's MIT attribution for `loopedqwen` in `NOTICE`). Use of the `google/gemma-4-26B-A4B-it` base model remains governed by Google's Gemma Terms of Use.
