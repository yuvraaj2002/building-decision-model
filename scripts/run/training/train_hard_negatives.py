"""Train BiEncoderHeads on a cache whose training rows already have hard negatives.

Expects a JSON artifact from `mine_hard_negatives.py` (full per-row choice_option_ids).
Does not run mining itself.

Run:
    # 1) mine
    uv run python scripts/run/training/mine_hard_negatives.py \\
      --miner-ckpt results/hpo/soft_negatives/best_retrain/best.pt \\
      --k-hard 3 \\
      --out results/hpo/soft_negatives/hardneg_k3.json

    # 2) train (Trackio group: hard-negatives)
    uv run python scripts/run/training/train_hard_negatives.py \\
      --mined results/hpo/soft_negatives/hardneg_k3.json \\
      --out-dir results/heads_hardneg_k3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import trackio
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "run" / "training"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from cached_batch import CachedEmbeddingStore  # noqa: E402
from config import HeadConfig  # noqa: E402
from loss import MaskedOptionLoss  # noqa: E402
from train_soft_negatives import default_device, evaluate, train_one_epoch  # noqa: E402


def apply_mined_choices(store: CachedEmbeddingStore, mined_path: Path) -> dict:
    payload = json.loads(mined_path.read_text(encoding="utf-8"))
    choice_ids = payload["choice_option_ids"]
    if len(choice_ids) != store.num_rows:
        raise ValueError(
            f"mined choice_option_ids length {len(choice_ids)} != "
            f"store rows {store.num_rows}"
        )
    store.choice_option_ids = [list(map(int, row)) for row in choice_ids]
    return payload.get("meta") or {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train BiEncoderHeads using a pre-mined hard-negative artifact."
    )
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument(
        "--mined",
        type=str,
        required=True,
        help="JSON from mine_hard_negatives.py",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/heads_hardneg")
    parser.add_argument("--device", type=str, default=default_device())
    parser.add_argument("--trackio-project", type=str, default="decision-model")
    parser.add_argument("--trackio-group", type=str, default="hard-negatives")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Trackio run name (default: out-dir basename)",
    )
    parser.add_argument(
        "--no-trackio",
        action="store_true",
        help="Disable Trackio logging",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracking = not args.no_trackio
    run_name = args.run_name or out_dir.name

    store = CachedEmbeddingStore(cache_dir=args.cache_dir, dtype=torch.float32)
    meta = apply_mined_choices(store, Path(args.mined))
    train_idx, val_idx = store.split_indices(
        val_fraction=args.val_fraction, seed=args.seed
    )

    print(f"Loaded mined candidates from {args.mined}")
    if meta:
        print(f"  mine meta: {meta}")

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

    config: dict[str, Any] = {
        "cache_dir": args.cache_dir,
        "mined": args.mined,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "out_dir": str(out_dir),
        "device": str(device),
        "mine_meta": meta,
    }

    print(
        f"Training on {device} | train={len(train_idx)} val={len(val_idx)} | "
        f"batch_size={args.batch_size} epochs={args.epochs}"
    )

    if tracking:
        trackio.init(
            project=args.trackio_project,
            name=run_name,
            group=args.trackio_group,
            config=config,
        )

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    try:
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
            if tracking:
                trackio.log(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "scale": scale,
                    }
                )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "head_config": head_cfg,
                        "mined": str(args.mined),
                        "mine_meta": meta,
                    },
                    out_dir / "best.pt",
                )

        print(f"Done. Best val_acc={best_val_acc:.3f}. Saved to {out_dir}/")
        if tracking:
            trackio.log(
                {
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                }
            )
    finally:
        if tracking:
            trackio.finish()


if __name__ == "__main__":
    main()