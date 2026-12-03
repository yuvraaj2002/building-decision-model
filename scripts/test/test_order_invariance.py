"""Verify option-order invariance of BiEncoderHeads on cache/eval_bev.pt.

Run:
    uv run python scripts/test/test_order_invariance.py
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "run" / "validation"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from config import HeadConfig  # noqa: E402
from eval_heads import score_eval_split  # noqa: E402


def permute_options(
    choice_option_ids: list[list[int]],
    correct_idx: list[int],
    seed: int,
) -> tuple[list[list[int]], list[int]]:
    rng = random.Random(seed)
    new_ids: list[list[int]] = []
    new_correct: list[int] = []
    for opt_ids, c_idx in zip(choice_option_ids, correct_idx):
        perm = list(range(len(opt_ids)))
        rng.shuffle(perm)
        new_ids.append([opt_ids[p] for p in perm])
        new_correct.append(perm.index(int(c_idx)))
    return new_ids, new_correct


def main() -> None:
    parser = argparse.ArgumentParser(description="Order-invariance shuffle test.")
    parser.add_argument("--eval-cache", type=str, default="cache/eval_bev.pt")
    parser.add_argument("--ckpt", type=str, default="results/heads_run2/best.pt")
    parser.add_argument("--n-shuffles", type=int, default=5)
    args = parser.parse_args()

    eval_data = torch.load(args.eval_cache, map_location="cpu", weights_only=False)
    states = eval_data["states"].float()
    options = eval_data["options"].float()
    choice_option_ids: list[list[int]] = eval_data["choice_option_ids"]
    correct_idx: list[int] = list(eval_data["correct_idx"])
    qtypes: list[str] = list(eval_data["qtypes"])

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BiEncoderHeads(ckpt.get("head_config", HeadConfig()))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        states_z = model.encode_states(states)
        options_z = model.encode_actions(options)

    orig_acc, _ = score_eval_split(
        states_z, options_z, choice_option_ids, correct_idx, qtypes
    )
    print(f"Original order:  acc={orig_acc:.4f}")

    diffs: list[float] = []
    for s in range(args.n_shuffles):
        shuf_ids, shuf_correct = permute_options(choice_option_ids, correct_idx, seed=100 + s)
        shuf_acc, _ = score_eval_split(
            states_z, options_z, shuf_ids, shuf_correct, qtypes
        )
        diff = abs(shuf_acc - orig_acc)
        diffs.append(diff)
        print(f"Shuffle {s + 1}/{args.n_shuffles}:     acc={shuf_acc:.4f} (diff={diff:.6f})")

    max_diff = max(diffs)
    print(f"Max diff across {args.n_shuffles} shuffles: {max_diff:.6f}")
    assert max_diff == 0.0, f"Order invariance violated! max_diff={max_diff}"
    print("Order invariance check PASSED (exact 0.000000 difference).")


if __name__ == "__main__":
    main()
