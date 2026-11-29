"""Quick test script to inspect and verify cached batch loading."""

from __future__ import annotations

import torch

from src.cached_batch import make_cached_loaders
from src.heads import ProjectionHead
from src.loss import MaskedOptionLoss


def main() -> None:
    train_loader, val_loader = make_cached_loaders(
        cache_dir="cache",
        batch_size=32,
        val_fraction=0.1,
        seed=42,
    )

    print(f"Train batches: {len(train_loader)} ({len(train_loader.dataset)} rows)")
    print(f"Val batches:   {len(val_loader)} ({len(val_loader.dataset)} rows)")

    # Check train/val split has zero overlap
    train_ids = set(train_loader.dataset.tensors[0].tolist())
    val_ids = set(val_loader.dataset.tensors[0].tolist())
    assert train_ids.isdisjoint(val_ids), "Train and val indices overlap!"

    # Inspect first batch
    batch = next(iter(train_loader))
    print("\nFirst train batch:")
    print(f"  state_embs:  {tuple(batch.state_embs.shape)} ({batch.state_embs.dtype})")
    print(f"  option_embs: {tuple(batch.option_embs.shape)} ({batch.option_embs.dtype})")
    print(f"  mask:        {tuple(batch.mask.shape)} ({batch.mask.dtype})")
    print(f"  target_idx:  {tuple(batch.target_idx.shape)} ({batch.target_idx.dtype})")

    # Verify shuffling across epochs
    first_epoch_ids = next(iter(train_loader)).row_ids.tolist()
    second_epoch_ids = next(iter(train_loader)).row_ids.tolist()
    assert first_epoch_ids != second_epoch_ids, "Train loader did not shuffle!"
    print("  shuffling:   OK (different row order across epochs)")

    # Verify end-to-end compatibility with ProjectionHead + MaskedOptionLoss
    in_dim = batch.state_embs.shape[-1]
    state_head = ProjectionHead(in_dim=in_dim, out_dim=256)
    action_head = ProjectionHead(in_dim=in_dim, out_dim=256)
    criterion = MaskedOptionLoss()

    z_s = state_head(batch.state_embs)
    z_o = action_head(batch.option_embs)
    scores = z_s @ z_o.T
    loss = criterion(scores, batch.mask, batch.target_idx)
    print(f"  smoke loss:  {loss.item():.4f}")
    print("\nAll checks passed!")


if __name__ == "__main__":
    main()
