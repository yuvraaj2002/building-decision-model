"""Validate a trained BiEncoderHeads checkpoint on the cache train/val split.

Uses the same val_fraction + seed as training so the 500-row holdout matches.
Reports validation loss (MaskedOptionLoss) and top-1 accuracy.

Run:
    uv run python scripts/run/validation/validate_heads.py
    uv run python scripts/run/validation/validate_heads.py --config configs/train.yaml
    uv run python scripts/run/validation/validate_heads.py --ckpt results/heads_yaml_run/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from cached_batch import CachedEmbeddingBatch, make_cached_loaders  # noqa: E402
from config import HeadConfig  # noqa: E402
from loss import MaskedOptionLoss  # noqa: E402


def count_correct(
    scores: torch.Tensor, mask: torch.Tensor, target_idx: torch.Tensor
) -> int:
    preds = scores.masked_fill(~mask, float("-inf")).argmax(dim=-1)
    return int((preds == target_idx).sum().item())


def move_batch(
    batch: CachedEmbeddingBatch, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch.state_embs.to(device),
        batch.option_embs.to(device),
        batch.mask.to(device),
        batch.target_idx.to(device),
    )


@torch.no_grad()
def evaluate(
    model: BiEncoderHeads,
    loader: torch.utils.data.DataLoader,
    criterion: MaskedOptionLoss,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_rows = 0

    for batch in loader:
        states, options, mask, target_idx = move_batch(batch, device)
        scores = model.score_options(states, options, scaled=True)
        loss = criterion(scores, mask, target_idx)
        bsz = states.shape[0]
        total_loss += float(loss.item()) * bsz
        total_correct += count_correct(scores, mask, target_idx)
        total_rows += bsz

    return total_loss / total_rows, total_correct / total_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate BiEncoderHeads on the cache val split (loss + accuracy)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "train.yaml",
        help="YAML used for cache_dir / val_fraction / seed / batch_size / device",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Checkpoint path (default: <config out_dir>/best.pt)",
    )
    parser.add_argument(
        "--split",
        choices=("val", "train"),
        default="val",
        help="Which split to score (default: val)",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if args.ckpt else ROOT / cfg["out_dir"] / "best.pt"
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    device = torch.device(cfg.get("device", "cpu"))
    train_loader, val_loader = make_cached_loaders(
        cache_dir=ROOT / cfg["cache_dir"],
        batch_size=cfg["batch_size"],
        val_fraction=cfg["val_fraction"],
        seed=cfg["seed"],
    )
    loader = val_loader if args.split == "val" else train_loader
    n_rows = len(loader.dataset)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    head_cfg = ckpt.get("head_config") or HeadConfig(
        in_dim=cfg["in_dim"],
        out_dim=cfg["out_dim"],
        init_scale=cfg["init_scale"],
        dropout=cfg.get("dropout", 0.0),
    )
    model = BiEncoderHeads(head_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = MaskedOptionLoss()
    val_loss, val_acc = evaluate(model, loader, criterion, device)

    print(f"Config:     {args.config}")
    print(f"Checkpoint: {ckpt_path.relative_to(ROOT)}")
    print(f"  epoch={ckpt.get('epoch')}  ckpt_val_acc={ckpt.get('val_acc')}  ckpt_val_loss={ckpt.get('val_loss')}")
    print(
        f"Split:      {args.split} | rows={n_rows} | "
        f"val_fraction={cfg['val_fraction']} seed={cfg['seed']} batch_size={cfg['batch_size']}"
    )
    print(f"Device:     {device}")
    print(f"val_loss:   {val_loss:.4f}")
    print(f"val_acc:    {val_acc:.3f} ({int(val_acc * n_rows)}/{n_rows})")


if __name__ == "__main__":
    main()
