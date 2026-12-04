"""Build mlx-lm LoRA JSONL splits from Support and intent routing data.

Writes completions-format files that mlx_lm.lora expects under --data:
  train.jsonl  — required for --train
  valid.jsonl  — optional; used for val loss during training
  test.jsonl   — used with --test (held-out exam; never in train/valid)

The JSONL *schema* (keys + filenames) is an mlx-lm convention.
Qwen only supplies the chat template mlx-lm applies when tokenizing.

Usage:
  uv run python prepare_mlx_data.py
  uv run python prepare_mlx_data.py --limit 500
  uv run python prepare_mlx_data.py --out-dir ./data --valid-frac 0.1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import (  # noqa: E402
    DOMAIN_SUPPORT_INTENT,
    EVAL_SUPPORT_INTENT_PATH,
    iter_bev_examples,
    load_jsonl,
)

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "data"
DEFAULT_SEED = 42
DEFAULT_VALID_FRAC = 0.1


def example_key(ex: dict) -> tuple:
    return (ex["state"], ex["question"], tuple(ex["choices"]), int(ex["correct_idx"]))


def to_mlx_completion(ex: dict) -> dict[str, str]:
    """One mlx-lm completions row: prompt + gold option text."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    choice_lines = []
    for i, text in enumerate(ex["choices"]):
        label = letters[i] if i < len(letters) else str(i + 1)
        choice_lines.append(f"{label}. {text}")
    prompt = (
        f"State: {ex['state']}\n"
        f"Question: {ex['question']}\n"
        f"Options:\n"
        + "\n".join(choice_lines)
        + "\n"
        "Reply with the exact text of the best option."
    )
    gold = ex["choices"][int(ex["correct_idx"])]
    return {"prompt": prompt, "completion": gold}


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare mlx-lm train/valid/test.jsonl for LoRA."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--exam-jsonl",
        type=Path,
        default=EVAL_SUPPORT_INTENT_PATH,
        help="Held-out exam → test.jsonl (excluded from train/valid).",
    )
    parser.add_argument("--domain", type=str, default=DOMAIN_SUPPORT_INTENT)
    parser.add_argument("--valid-frac", type=float, default=DEFAULT_VALID_FRAC)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on train+valid pool size (after excluding exam).",
    )
    args = parser.parse_args()

    if not (0.0 < args.valid_frac < 1.0):
        raise SystemExit("--valid-frac must be in (0, 1)")

    if not args.exam_jsonl.exists():
        raise SystemExit(f"exam file missing: {args.exam_jsonl}")

    exam_rows = load_jsonl(args.exam_jsonl)
    exam_keys = {example_key(e) for e in exam_rows}

    print(f"Loading domain={args.domain!r} from avbiswas/bev-decision …")
    pool: list[dict] = []
    for ex in iter_bev_examples(split="train", domain=args.domain):
        if example_key(ex) in exam_keys:
            continue
        pool.append(ex)

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    if args.limit is not None:
        if args.limit < 2:
            raise SystemExit("--limit must be >= 2 so train and valid are non-empty")
        pool = pool[: args.limit]

    n_valid = max(1, int(round(len(pool) * args.valid_frac)))
    n_valid = min(n_valid, len(pool) - 1)
    valid_raw = pool[:n_valid]
    train_raw = pool[n_valid:]

    train_rows = [to_mlx_completion(ex) for ex in train_raw]
    valid_rows = [to_mlx_completion(ex) for ex in valid_raw]
    test_rows = [to_mlx_completion(ex) for ex in exam_rows]

    out = args.out_dir
    save_jsonl(out / "train.jsonl", train_rows)
    save_jsonl(out / "valid.jsonl", valid_rows)
    save_jsonl(out / "test.jsonl", test_rows)

    print(f"Wrote {out / 'train.jsonl'}  ({len(train_rows)} rows)")
    print(f"Wrote {out / 'valid.jsonl'}  ({len(valid_rows)} rows)")
    print(f"Wrote {out / 'test.jsonl'}   ({len(test_rows)} rows)")
    print("Format: mlx-lm completions  {\"prompt\", \"completion\"}")
    print("Sample train[0] prompt head:")
    print(train_rows[0]["prompt"][:400])
    print("…")
    print("completion:", train_rows[0]["completion"])


if __name__ == "__main__":
    main()
