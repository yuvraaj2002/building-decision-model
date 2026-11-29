"""Mine hard negatives from the cached option bank and train BiEncoderHeads.

For each training row, mines top-k highest-scoring wrong options from the full
4,687-option bank (excluding the row's own candidate options) using the M2
checkpoint, appends them to the row's candidate list, and trains with MaskedOptionLoss.

Run:
    uv run scripts/train_hard_negatives.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from cached_batch import CachedEmbeddingStore  # noqa: E402
from config import HeadConfig  # noqa: E402
from loss import MaskedOptionLoss  # noqa: E402
from train_heads import default_device, evaluate, train_one_epoch  # noqa: E402


@torch.no_grad()
def mine_hard_negatives(
    store: CachedEmbeddingStore,
    train_idx: torch.Tensor,
    miner_ckpt: str | Path,
    k: int,
    device: torch.device,
) -> None:
    """Append top-k hard negative option IDs to each training row in store."""
    if k <= 0:
        return

    ckpt = torch.load(miner_ckpt, map_location="cpu", weights_only=False)
    miner = BiEncoderHeads(ckpt.get("head_config", HeadConfig())).to(device)
    miner.load_state_dict(ckpt["model_state_dict"])
    miner.eval()

    all_opts = store.options.to(device=device, dtype=torch.float32)
    opts_z = miner.encode_actions(all_opts)  # [M, D]

    train_list = train_idx.tolist()
    for start in range(0, len(train_list), 256):
        chunk_ids = train_list[start : start + 256]
        states = store.states[chunk_ids].to(device=device, dtype=torch.float32)
        states_z = miner.encode_states(states)  # [C, D]
        sims = states_z @ opts_z.T  # [C, M]

        # Mask out each row's existing candidate options so we only mine new negatives
        for i, r in enumerate(chunk_ids):
            sims[i, store.choice_option_ids[r]] = float("-inf")

        topk_ids = sims.topk(k, dim=-1).indices.cpu().tolist()
        for i, r in enumerate(chunk_ids):
            store.choice_option_ids[r] = store.choice_option_ids[r] + topk_ids[i]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiEncoderHeads with hard negatives.")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--miner-ckpt", type=str, default="results/heads_run2/best.pt")
    parser.add_argument("--k-hard", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/heads_run3_hardneg")
    parser.add_argument("--device", type=str, default=default_device())
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    store = CachedEmbeddingStore(cache_dir=args.cache_dir, dtype=torch.float32)
    train_idx, val_idx = store.split_indices(val_fraction=args.val_fraction, seed=args.seed)

    print(f"Mining k={args.k_hard} hard negatives per training row using {args.miner_ckpt}...")
    mine_hard_negatives(store, train_idx, args.miner_ckpt, k=args.k_hard, device=device)

    train_loader = DataLoader(
        TensorDataset(train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=store.collate,
    )
    val_loader = DataLoader(
        TensorDataset(val_idx),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=store.collate,
    )

    head_cfg = HeadConfig(dropout=args.dropout)
    model = BiEncoderHeads(head_cfg).to(device)
    criterion = MaskedOptionLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print(
        f"Training on {device} | train={len(train_idx)} val={len(val_idx)} | "
        f"k_hard={args.k_hard} batch_size={args.batch_size} epochs={args.epochs}"
    )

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

    print(f"Done. Best val_acc={best_val_acc:.3f}. Saved to {out_dir}/")


if __name__ == "__main__":
    main()
