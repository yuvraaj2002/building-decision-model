"""Mine hard negatives with a trained BiEncoderHeads checkpoint (no training).

For each eligible training row, append top-k high-scoring wrong options from the
cached option bank (same domain|qtype by default, CSLS hubness optional).
Writes a JSON artifact that `train_hard_negatives.py` can load.

Run:
    uv run python scripts/run/training/mine_hard_negatives.py \\
      --miner-ckpt results/hpo/soft_negatives/best_retrain/best.pt \\
      --k-hard 3 \\
      --out results/hpo/soft_negatives/hardneg_k3.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "run" / "training"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from cached_batch import CachedEmbeddingStore  # noqa: E402
from config import HeadConfig  # noqa: E402
from train_soft_negatives import default_device  # noqa: E402


@torch.no_grad()
def mine_hard_negatives(
    store: CachedEmbeddingStore,
    train_idx: torch.Tensor,
    miner_ckpt: str | Path,
    k: int,
    device: torch.device,
    domains: list[str] | None = None,
    hubness_k: int = 10,
    skip_qtypes: set[str] | None = None,
    qtypes: list[str] | None = None,
) -> dict[str, float]:
    """Append top-k hard negative option IDs to eligible training rows in store.

    - domains: if given (e.g. "domain|qtype"), candidates are restricted to options
      that appear in training rows with the same key.
    - hubness_k > 0: CSLS-style hubness correction (penalise globally popular options).
    - skip_qtypes: row qtypes to leave unchanged (default mining skips nothing unless set).
    """
    if k <= 0:
        return {
            "rows_mined": 0,
            "slots_added": 0,
            "rows_without_candidates": 0,
            "rows_skipped_qtype": 0,
        }

    skip_qtypes = skip_qtypes or set()
    if skip_qtypes and qtypes is None:
        raise ValueError("qtypes must be provided when skip_qtypes is set")

    ckpt = torch.load(miner_ckpt, map_location="cpu", weights_only=False)
    miner = BiEncoderHeads(ckpt.get("head_config", HeadConfig())).to(device)
    miner.load_state_dict(ckpt["model_state_dict"])
    miner.eval()

    all_opts = store.options.to(device=device, dtype=torch.float32)
    opts_z = miner.encode_actions(all_opts)  # [M, D]
    num_opts = opts_z.shape[0]
    train_list = train_idx.tolist()

    domain_pool: dict[str, torch.Tensor] = {}
    if domains is not None:
        pools: dict[str, set[int]] = {}
        for r in train_list:
            pools.setdefault(domains[r], set()).update(store.choice_option_ids[r])
        for d, ids in pools.items():
            m = torch.zeros(num_opts, dtype=torch.bool, device=device)
            m[torch.tensor(sorted(ids), dtype=torch.long, device=device)] = True
            domain_pool[d] = m

    hub_penalty = torch.zeros(num_opts, device=device)
    if hubness_k > 0:
        all_states = store.states[train_list].to(device=device, dtype=torch.float32)
        all_states_z = miner.encode_states(all_states)
        all_sims = all_states_z @ opts_z.T
        hub_penalty = all_sims.topk(min(hubness_k, all_sims.shape[0]), dim=0).values.mean(
            dim=0
        )
        del all_sims

    rows_mined = 0
    slots_added = 0
    rows_without = 0
    rows_skipped = 0

    eligible = []
    for r in train_list:
        if qtypes is not None and qtypes[r] in skip_qtypes:
            rows_skipped += 1
            continue
        eligible.append(r)

    for start in range(0, len(eligible), 256):
        chunk_ids = eligible[start : start + 256]
        states = store.states[chunk_ids].to(device=device, dtype=torch.float32)
        states_z = miner.encode_states(states)
        sims = states_z @ opts_z.T
        scores = 2.0 * sims - hub_penalty[None, :] if hubness_k > 0 else sims

        for i, r in enumerate(chunk_ids):
            if domains is not None:
                allowed = domain_pool[domains[r]]
                scores[i, ~allowed] = float("-inf")
            scores[i, store.choice_option_ids[r]] = float("-inf")

        vals, idx = scores.topk(k, dim=-1)
        vals = vals.cpu()
        idx = idx.cpu()
        for i, r in enumerate(chunk_ids):
            keep = [
                int(o)
                for o, v in zip(idx[i].tolist(), vals[i].tolist())
                if v != float("-inf")
            ]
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
        "rows_skipped_qtype": rows_skipped,
    }


def load_row_meta(cache_dir: Path) -> tuple[list[str], list[str]]:
    """Return (domains as domain|qtype, qtypes) aligned with rows.jsonl."""
    domains: list[str] = []
    qtypes: list[str] = []
    with (cache_dir / "rows.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qtype = str(row["qtype"])
            qtypes.append(qtype)
            domains.append(f"{row['domain']}|{qtype}")
    return domains, qtypes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mine hard negatives with a trained miner checkpoint (no training)."
    )
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument(
        "--miner-ckpt",
        type=str,
        default="results/hpo/soft_negatives/best_retrain/best.pt",
    )
    parser.add_argument("--k-hard", type=int, default=3)
    parser.add_argument(
        "--hubness-k",
        type=int,
        default=10,
        help="CSLS neighbourhood size; 0 disables",
    )
    parser.add_argument(
        "--no-same-domain",
        action="store_true",
        help="mine from the whole option bank (ignore domain|qtype pools)",
    )
    parser.add_argument(
        "--include-noul",
        action="store_true",
        help="also mine for noul rows (default: skip noul — yes/no has no useful extras)",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=default_device())
    parser.add_argument(
        "--out",
        type=str,
        default="results/hpo/soft_negatives/hardneg_k3.json",
        help="JSON artifact with per-row choice_option_ids after mining",
    )
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    store = CachedEmbeddingStore(cache_dir=cache_dir, dtype=torch.float32)
    train_idx, _val_idx = store.split_indices(
        val_fraction=args.val_fraction, seed=args.seed
    )
    domains_all, qtypes = load_row_meta(cache_dir)
    domains = None if args.no_same_domain else domains_all
    skip_qtypes = set() if args.include_noul else {"noul"}

    device = torch.device(args.device)
    print(
        f"Mining k={args.k_hard} with {args.miner_ckpt} | "
        f"same_domain={domains is not None} hubness_k={args.hubness_k} "
        f"skip_qtypes={sorted(skip_qtypes) or '[]'} device={device}"
    )
    # Snapshot originals so the artifact can also store only the extras if needed.
    base_ids = [list(ids) for ids in store.choice_option_ids]

    stats = mine_hard_negatives(
        store,
        train_idx,
        args.miner_ckpt,
        k=args.k_hard,
        device=device,
        domains=domains,
        hubness_k=args.hubness_k,
        skip_qtypes=skip_qtypes,
        qtypes=qtypes,
    )
    print(f"Mining stats: {stats}")

    hard_only: dict[str, list[int]] = {}
    for r in train_idx.tolist():
        base = base_ids[r]
        full = store.choice_option_ids[r]
        extras = full[len(base) :]
        if extras:
            hard_only[str(r)] = extras

    payload: dict[str, Any] = {
        "meta": {
            "cache_dir": str(cache_dir),
            "miner_ckpt": args.miner_ckpt,
            "k_hard": args.k_hard,
            "hubness_k": args.hubness_k,
            "same_domain": domains is not None,
            "skip_qtypes": sorted(skip_qtypes),
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "stats": stats,
        },
        "choice_option_ids": store.choice_option_ids,
        "hard_negative_ids": hard_only,
    }
    out_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"Wrote mined candidates → {out_path}")
    print(f"  rows with hard negs: {len(hard_only)}")


if __name__ == "__main__":
    main()
