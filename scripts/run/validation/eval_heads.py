"""Evaluate trained BiEncoderHeads checkpoint on cached domain exam (eval.pt).

Run:
    uv run python scripts/run/validation/eval_heads.py
    uv run python scripts/run/validation/eval_heads.py --ckpt results/support_intent/best.pt
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from config import HeadConfig  # noqa: E402


@torch.no_grad()
def score_eval_split(
    states_z: torch.Tensor,
    options_z: torch.Tensor,
    choice_option_ids: list[list[int]],
    correct_idx: list[int],
    qtypes: list[str],
) -> tuple[float, dict[str, float]]:
    correct = 0
    by_qtype_correct: dict[str, int] = defaultdict(int)
    by_qtype_total: dict[str, int] = defaultdict(int)

    for i, opt_ids in enumerate(choice_option_ids):
        q = qtypes[i]
        cand_z = options_z[opt_ids]  # [K, D]
        scores = cand_z @ states_z[i]  # [K]
        pred = int(scores.argmax().item())
        is_ok = int(pred == int(correct_idx[i]))
        correct += is_ok
        by_qtype_correct[q] += is_ok
        by_qtype_total[q] += 1

    overall = correct / len(choice_option_ids)
    per_qtype = {
        q: by_qtype_correct[q] / by_qtype_total[q] for q in sorted(by_qtype_total)
    }
    return overall, per_qtype


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BiEncoderHeads on cache/eval.pt.")
    parser.add_argument("--eval-cache", type=str, default="cache/eval.pt")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="results/support_intent/best.pt",
    )
    args = parser.parse_args()

    eval_data = torch.load(args.eval_cache, map_location="cpu", weights_only=False)
    states = eval_data["states"].float()
    options = eval_data["options"].float()
    choice_option_ids: list[list[int]] = eval_data["choice_option_ids"]
    correct_idx: list[int] = list(eval_data["correct_idx"])
    qtypes: list[str] = list(eval_data["qtypes"])

    chance = sum(1.0 / len(ids) for ids in choice_option_ids) / len(choice_option_ids)

    # 1. Frozen baseline
    frozen_acc, frozen_q = score_eval_split(
        F.normalize(states, p=2, dim=-1),
        F.normalize(options, p=2, dim=-1),
        choice_option_ids,
        correct_idx,
        qtypes,
    )

    # 2. Trained checkpoint
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    head_cfg = ckpt.get("head_config", HeadConfig())
    model = BiEncoderHeads(head_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        states_z = model.encode_states(states)
        options_z = model.encode_actions(options)

    head_acc, head_q = score_eval_split(
        states_z, options_z, choice_option_ids, correct_idx, qtypes
    )

    print(
        f"Eval split: {len(choice_option_ids)} rows "
        f"(prompt={eval_data.get('prompt_format')}, pool={eval_data.get('pool')})"
    )
    print(f"Checkpoint: {args.ckpt} (epoch {ckpt.get('epoch')}, val_acc={ckpt.get('val_acc'):.3f})")
    print(f"Random chance:   {chance:.3f}")
    print(f"Frozen baseline: {frozen_acc:.3f}  | {frozen_q}")
    print(f"Trained heads:   {head_acc:.3f}  | {head_q}  (delta {head_acc - frozen_acc:+.3f})")


if __name__ == "__main__":
    main()
