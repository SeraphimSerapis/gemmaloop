"""Build Phase 2 training/retention pools and Phase 3 disjoint eval slice."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_ROOT = ROOT / "ref" / "loopedqwen"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REF_ROOT))

import pyarrow.parquet as pq
from data.coding_tasks import CODING_RETENTION_ITEMS, build_coding_split
from data.latent_tasks import RETENTION_PROMPTS
from data.latent_tasks import build as build_latent
from huggingface_hub import hf_hub_download

GSM_COT_PROMPT = (
    "Solve the math word problem. Think step by step, then write the final "
    "answer as: #### <number>\n\nProblem: {q}\nAnswer:"
)


def _clean_gsm8k_cot(answer_raw: str) -> tuple[str, str]:
    cleaned = re.sub(r"<<[^>]*>>", "", answer_raw).strip()
    if "####" in cleaned:
        cot, _, final = cleaned.rpartition("####")
        return cot.strip(), f"#### {final.strip()}"
    return cleaned, cleaned


def _canonical_number(text: str) -> str:
    whole, _, fraction = text.replace(",", "").lstrip("+-").partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    if fraction:
        whole += "." + fraction
    return "-" + whole if text.startswith("-") and whole != "0" else whole


def _distill_native_gsm8k(
    model_id: str,
    gsm_rows: list[dict],
    *,
    max_items: int,
    max_seconds: float,
    max_tokens: int = 700,
) -> list[dict]:
    import mlx.core as mx
    from mlx_lm import load

    base, tok = load(model_id)
    base.eval()
    eos_ids = set(tok.eos_token_ids or [tok.eos_token_id])
    distilled: list[dict] = []
    t_start = time.perf_counter()

    for r in gsm_rows[:max_items]:
        if time.perf_counter() - t_start > max_seconds:
            break
        q = r["question"].strip()
        _, gold_str = _clean_gsm8k_cot(r["answer"])
        gold = _canonical_number(gold_str.replace("####", "").strip())
        prompt_text = GSM_COT_PROMPT.format(q=q)
        p_ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=True,
        )
        if hasattr(p_ids, "input_ids"):
            p_ids = p_ids.input_ids
        p_arr = mx.array([list(p_ids)], dtype=mx.int32)
        cache = base.make_cache()
        lg = base(p_arr, cache=cache)
        mx.eval(lg)
        gen: list[int] = []
        nxt = mx.argmax(lg[:, -1:], axis=-1)
        for _ in range(max_tokens):
            tid = int(nxt.item())
            if tid in eos_ids:
                break
            gen.append(tid)
            lg = base(nxt, cache=cache)
            nxt = mx.argmax(lg[:, -1:], axis=-1)
            mx.eval(nxt)
        del cache
        mx.clear_cache()

        text = tok.decode(gen, skip_special_tokens=False)
        if "<channel|>" not in text:
            continue
        thought, _, ans = text.rpartition("<channel|>")
        thought = thought.replace("<|channel>thought", "").strip()
        ans = ans.replace("<turn|>", "").strip()
        m = re.findall(r"####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", ans)
        if not m:
            continue
        pred = _canonical_number(m[-1])
        if pred == gold and thought and len(gen) <= max_tokens:
            distilled.append(
                {
                    "task": "gsm8k_distill",
                    "prompt": prompt_text,
                    "reasoning": thought,
                    "answer": ans,
                }
            )
    return distilled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--distill-n", type=int, default=0)
    ap.add_argument("--distill-max-sec", type=float, default=180.0)
    ap.add_argument("--model", default="mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gsm_tr_p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    gsm_te_p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    he_te_p = hf_hub_download("evalplus/humanevalplus", "test.jsonl", repo_type="dataset")
    aime_p = hf_hub_download("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet", repo_type="dataset")

    gsm_tr = pq.read_table(gsm_tr_p).to_pylist()
    gsm_te = pq.read_table(gsm_te_p).to_pylist()
    with open(he_te_p) as f:
        he_te = [json.loads(ln) for ln in f if ln.strip()]
    aime_24 = pq.read_table(aime_p).to_pylist()

    # 1. Training pool: 400 coding + 450 latent + 400 GSM8K train CoT (+ optional native distilled)
    coding_items = [
        {
            "task": it["task"],
            "prompt": it["prompt"],
            "reasoning": it.get("reasoning"),
            "answer": it["answer"],
        }
        for it in build_coding_split("train", 400, seed=args.seed)
    ]
    latent_items = build_latent("train", 150, seed=args.seed, difficulty="mixed")
    gsm_cot_train = []
    for r in gsm_tr[:400]:
        cot, ans = _clean_gsm8k_cot(r["answer"])
        gsm_cot_train.append(
            {
                "task": "gsm8k_cot",
                "prompt": GSM_COT_PROMPT.format(q=r["question"].strip()),
                "reasoning": cot,
                "answer": ans,
            }
        )

    distilled_items: list[dict] = []
    if args.distill_n > 0:
        distilled_items = _distill_native_gsm8k(
            args.model,
            gsm_tr[500 : 500 + args.distill_n],
            max_items=args.distill_n,
            max_seconds=args.distill_max_sec,
        )
        print(f"distilled {len(distilled_items)}/{args.distill_n} native Gemma 4 GSM8K traces")

    train_items = coding_items + latent_items + gsm_cot_train + (distilled_items * 2)
    rng = random.Random(args.seed)
    rng.shuffle(train_items)

    train_path = out_dir / "train_pilot.jsonl"
    with train_path.open("w") as f:
        for row in train_items:
            f.write(json.dumps(row) + "\n")

    # 2. Retention pool: RETENTION_PROMPTS + CODING_RETENTION_ITEMS + 200 disjoint GSM8K train CoT
    ret_items = [{"task": "ret", "prompt": p, "answer": None} for p in RETENTION_PROMPTS]
    ret_items.extend(CODING_RETENTION_ITEMS)
    for r in gsm_tr[600:800]:
        cot, ans = _clean_gsm8k_cot(r["answer"])
        ret_items.append(
            {
                "task": "gsm8k_ret",
                "prompt": GSM_COT_PROMPT.format(q=r["question"].strip()),
                "reasoning": cot,
                "answer": ans,
            }
        )
    ret_path = out_dir / "ret_pilot.jsonl"
    with ret_path.open("w") as f:
        for row in ret_items:
            f.write(json.dumps(row) + "\n")

    # 3. Disjoint Phase 3 eval slice (30 hard + 20 direct GSM8K probe)
    he_indices = [0, 16, 32, 48, 64, 80, 96, 112, 128, 144]
    eval_slice = {
        "gsm8k_think": gsm_te[0:10],
        "humaneval_plus": [he_te[i] for i in he_indices],
        "aime_2024": aime_24[0:10],
        "gsm8k_direct": gsm_te[10:30],
    }
    eval_path = out_dir / "eval_slice.json"
    eval_path.write_text(json.dumps(eval_slice, indent=2))

    print(
        f"wrote {train_path} ({len(train_items)} items), "
        f"{ret_path} ({len(ret_items)} items), "
        f"{eval_path} (10 gsm8k_think + 10 humaneval_plus + 10 aime_2024 + 20 gsm8k_direct)"
    )


if __name__ == "__main__":
    main()
