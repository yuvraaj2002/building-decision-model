"""Mine hard negatives from the cached option bank and train BiEncoderHeads.

For each training row, mines top-k highest-scoring wrong options from the full
4,687-option bank (excluding the row's own candidate options) using the M2
checkpoint, appends them to the row's candidate list, and trains with MaskedOptionLoss.

Run:
    uv run python scripts/run/training/train_hard_negatives.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "run" / "training"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from cached_batch import CachedEmbeddingStore  # noqa: E402
from config import HeadConfig  # noqa: E402
from loss import MaskedOptionLoss  # noqa: E402
from train_soft_negatives import default_device, evaluate, train_one_epoch  # noqa: E402


@torch.no_grad()
def mine_hard_negatives(
    store: CachedEmbeddingStore,
    train_idx: torch.Tensor,
    miner_ckpt: str | Path,
    k: int,
    device: torch.device,
    domains: list[str] | None = None,
    hubness_k: int = 10,
) -> dict[str, float]:
    """Append top-k hard negative option IDs to each training row in store.

    Two fixes over the naive version (which mined hub options everywhere):
    - domains: if given (one group key per cache row, e.g. "domain|qtype"), a row's
      candidates are restricted to options that appear in training rows with the same key.
      Using the question type as well stops yes/no rows from receiving open-ended options.
    - hubness_k > 0: CSLS-style hubness correction. Each option's score is penalised
      by its mean similarity to its hubness_k nearest training states, so options that
      score high against everything stop dominating the mined set.
    """
    if k <= 0:
        return {"rows_mined": 0, "slots_added": 0, "rows_without_candidates": 0}

    ckpt = torch.load(miner_ckpt, map_location="cpu", weights_only=False)
    miner = BiEncoderHeads(ckpt.get("head_config", HeadConfig())).to(device)
    miner.load_state_dict(ckpt["model_state_dict"])
    miner.eval()

    all_opts = store.options.to(device=device, dtype=torch.float32)
    opts_z = miner.encode_actions(all_opts)  # [M, D]
    num_opts = opts_z.shape[0]
    train_list = train_idx.tolist()

    # Per-domain candidate pools, built from training rows only (no val leakage).
    domain_pool: dict[str, torch.Tensor] = {}
    if domains is not None:
        pools: dict[str, set[int]] = {}
        for r in train_list:
            pools.setdefault(domains[r], set()).update(store.choice_option_ids[r])
        for d, ids in pools.items():
            m = torch.zeros(num_opts, dtype=torch.bool, device=device)
            m[torch.tensor(sorted(ids), dtype=torch.long, device=device)] = True
            domain_pool[d] = m

    # Hubness penalty r_a: mean top-k similarity of each option to the training states.
    hub_penalty = torch.zeros(num_opts, device=device)
    if hubness_k > 0:
        all_states = store.states[train_list].to(device=device, dtype=torch.float32)
        all_states_z = miner.encode_states(all_states)  # [T, D]
        all_sims = all_states_z @ opts_z.T  # [T, M]
        hub_penalty = all_sims.topk(min(hubness_k, all_sims.shape[0]), dim=0).values.mean(dim=0)
        del all_sims

    rows_mined = 0
    slots_added = 0
    rows_without = 0
    for start in range(0, len(train_list), 256):
        chunk_ids = train_list[start : start + 256]
        states = store.states[chunk_ids].to(device=device, dtype=torch.float32)
        states_z = miner.encode_states(states)  # [C, D]
        sims = states_z @ opts_z.T  # [C, M]
        # CSLS: 2*cos - r_a. The per-state term r_s is constant within a row, so it
        # does not change the ranking and is dropped.
        scores = 2.0 * sims - hub_penalty[None, :] if hubness_k > 0 else sims

        for i, r in enumerate(chunk_ids):
            # Only the row's domain pool is eligible; its own choices are excluded.
            if domains is not None:
                allowed = domain_pool[domains[r]]
                scores[i, ~allowed] = float("-inf")
            scores[i, store.choice_option_ids[r]] = float("-inf")

        vals, idx = scores.topk(k, dim=-1)
        vals = vals.cpu()
        idx = idx.cpu()
        for i, r in enumerate(chunk_ids):
            keep = [int(o) for o, v in zip(idx[i].tolist(), vals[i].tolist()) if v != float("-inf")]
            if not keep:
                rows_without += 1
                continue
            store.choice_option_ids[r] = store.choice_option_ids[r] + keep
            rows_mined += 1
            slots_added += len(keep)

    return {
        "rows_mined": rows_mined,
        "slots_added": slots_added,
        "rows_without_candidates": rows_without,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiEncoderHeads with hard negatives.")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--miner-ckpt", type=str, default="results/heads_run2/best.pt")
    parser.add_argument("--k-hard", type=int, default=3)
    parser.add_argument("--hubness-k", type=int, default=10, help="CSLS neighbourhood size; 0 disables")
    parser.add_argument("--no-same-domain", action="store_true", help="mine from the whole bank")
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

    domains = None
    if not args.no_same_domain:
        with (Path(args.cache_dir) / "rows.jsonl").open("r", encoding="utf-8") as f:
            domains = [f"{m['domain']}|{m['qtype']}" for m in map(json.loads, f)]

    print(
        f"Mining k={args.k_hard} hard negatives per training row using {args.miner_ckpt} "
        f"(same_domain={domains is not None}, hubness_k={args.hubness_k})..."
    )
    stats = mine_hard_negatives(
        store,
        train_idx,
        args.miner_ckpt,
        k=args.k_hard,
        device=device,
        domains=domains,
        hubness_k=args.hubness_k,
    )
    print(f"Mining stats: {stats}")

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
