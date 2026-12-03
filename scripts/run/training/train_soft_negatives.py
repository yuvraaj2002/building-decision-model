"""Train state and action projection heads on pre-cached embeddings.

Run:
    uv run python scripts/run/training/train_soft_negatives.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from cached_batch import CachedEmbeddingBatch, make_cached_loaders  # noqa: E402
from config import HeadConfig  # noqa: E402
from loss import MaskedOptionLoss  # noqa: E402


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compute_correct(
    scores: torch.Tensor, mask: torch.Tensor, target_idx: torch.Tensor
) -> int:
    masked_scores = scores.masked_fill(~mask, float("-inf"))
    preds = masked_scores.argmax(dim=-1)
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
def evaluate_frozen_baseline(
    loader: torch.utils.data.DataLoader,
    criterion: MaskedOptionLoss,
    scale: float,
    device: torch.device,
) -> tuple[float, float]:
    """Measure raw cosine similarity on frozen embeddings (no trained heads)."""
    total_loss = 0.0
    total_correct = 0
    total_rows = 0

    for batch in loader:
        state_embs, option_embs, mask, target_idx = move_batch(batch, device)
        s = F.normalize(state_embs, p=2, dim=-1)
        o = F.normalize(option_embs, p=2, dim=-1)
        scores = scale * (s @ o.T)
        loss = criterion(scores, mask, target_idx)

        bsz = state_embs.shape[0]
        total_loss += float(loss.item()) * bsz
        total_correct += compute_correct(scores, mask, target_idx)
        total_rows += bsz

    return total_loss / total_rows, total_correct / total_rows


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
        state_embs, option_embs, mask, target_idx = move_batch(batch, device)
        scores = model.score_options(state_embs, option_embs, scaled=True)
        loss = criterion(scores, mask, target_idx)

        bsz = state_embs.shape[0]
        total_loss += float(loss.item()) * bsz
        total_correct += compute_correct(scores, mask, target_idx)
        total_rows += bsz

    return total_loss / total_rows, total_correct / total_rows


def train_one_epoch(
    model: BiEncoderHeads,
    loader: torch.utils.data.DataLoader,
    criterion: MaskedOptionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_rows = 0

    for batch in loader:
        state_embs, option_embs, mask, target_idx = move_batch(batch, device)

        optimizer.zero_grad()
        scores = model.score_options(state_embs, option_embs, scaled=True)
        loss = criterion(scores, mask, target_idx)
        loss.backward()
        optimizer.step()

        bsz = state_embs.shape[0]
        total_loss += float(loss.item()) * bsz
        total_correct += compute_correct(scores, mask, target_idx)
        total_rows += bsz

    return total_loss / total_rows, total_correct / total_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiEncoderHeads on cached embeddings.")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/heads_run2")
    parser.add_argument("--device", type=str, default=default_device())
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = make_cached_loaders(
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    head_cfg = HeadConfig(dropout=args.dropout)
    model = BiEncoderHeads(head_cfg).to(device)
    criterion = MaskedOptionLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    frozen_loss, frozen_acc = evaluate_frozen_baseline(
        val_loader, criterion, head_cfg.init_scale, device
    )
    print(
        f"Training on {device} | train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} | batch_size={args.batch_size} "
        f"epochs={args.epochs} lr={args.lr} wd={args.weight_decay} dropout={args.dropout}"
    )
    print(f"Frozen baseline (val): loss={frozen_loss:.4f} acc={frozen_acc:.3f}")

    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scale = float(model.scale.item())

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | "
            f"scale={scale:.2f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "head_config": head_cfg,
                },
                out_dir / "best.pt",
            )

    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "head_config": head_cfg,
        },
        out_dir / "last.pt",
    )
    print(f"Done. Best val_acc={best_val_acc:.3f}. Checkpoints saved to {out_dir}/")


if __name__ == "__main__":
    main()
