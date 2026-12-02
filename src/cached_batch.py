"""Batch loader for pre-cached state and option embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class CachedEmbeddingBatch:
    """A collated mini-batch of cached embeddings ready for ProjectionHead + MaskedOptionLoss."""

    state_embs: torch.Tensor  # [B, D]
    option_embs: torch.Tensor  # [N, D] unique options across the B states
    mask: torch.Tensor  # [B, N] bool, True where option j belongs to state i
    target_idx: torch.Tensor  # [B] long, column index in [0, N) of state i's positive option
    row_ids: torch.Tensor  # [B] long, original row indices


class CachedEmbeddingStore:
    """Loads cached embeddings and row metadata once and collates mini-batches."""

    def __init__(self, cache_dir: str | Path, dtype: torch.dtype = torch.float32) -> None:
        cache_path = Path(cache_dir)
        self.dtype = dtype
        self.states: torch.Tensor = torch.load(
            cache_path / "states.pt", map_location="cpu", weights_only=True
        )
        self.options: torch.Tensor = torch.load(
            cache_path / "options.pt", map_location="cpu", weights_only=True
        )

        self.choice_option_ids: list[list[int]] = []
        positive_ids: list[int] = []
        with (cache_path / "rows.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                self.choice_option_ids.append(row["choice_option_ids"])
                positive_ids.append(int(row["positive_option_id"]))
        self.positive_idx = torch.tensor(positive_ids, dtype=torch.long)

        if len(self.choice_option_ids) != self.states.shape[0]:
            raise ValueError(
                f"rows.jsonl count ({len(self.choice_option_ids)}) != "
                f"states.pt rows ({self.states.shape[0]})"
            )

    @property
    def num_rows(self) -> int:
        return self.states.shape[0]

    @property
    def hidden_size(self) -> int:
        return self.states.shape[1]

    def split_indices(
        self, val_fraction: float = 0.1, seed: int = 42
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic (train_indices, val_indices) tensors."""
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(self.num_rows, generator=gen)
        n_val = int(self.num_rows * val_fraction)
        return perm[n_val:], perm[:n_val]

    def collate(self, batch_items: list[tuple[torch.Tensor]]) -> CachedEmbeddingBatch:
        """Collate a list of (row_id,) tuples into a deduplicated CachedEmbeddingBatch."""
        row_ids = torch.tensor([int(item[0]) for item in batch_items], dtype=torch.long)
        state_embs = self.states[row_ids].to(dtype=self.dtype)

        unique_opt_ids: list[int] = []
        opt_to_col: dict[int, int] = {}
        row_cols: list[list[int]] = []
        target_cols: list[int] = []

        for r in row_ids.tolist():
            cols: list[int] = []
            for oid in self.choice_option_ids[r]:
                col = opt_to_col.get(oid)
                if col is None:
                    col = len(unique_opt_ids)
                    opt_to_col[oid] = col
                    unique_opt_ids.append(oid)
                cols.append(col)
            row_cols.append(cols)
            pos_oid = int(self.positive_idx[r])
            target_cols.append(opt_to_col[pos_oid])

        opt_idx_tensor = torch.tensor(unique_opt_ids, dtype=torch.long)
        option_embs = self.options[opt_idx_tensor].to(dtype=self.dtype)

        B = len(row_ids)
        N = len(unique_opt_ids)
        mask = torch.zeros((B, N), dtype=torch.bool)
        for i, cols in enumerate(row_cols):
            mask[i, cols] = True

        return CachedEmbeddingBatch(
            state_embs=state_embs,
            option_embs=option_embs,
            mask=mask,
            target_idx=torch.tensor(target_cols, dtype=torch.long),
            row_ids=row_ids,
        )


def make_cached_loaders(
    cache_dir: str | Path = "cache",
    batch_size: int = 64,
    val_fraction: float = 0.1,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> tuple[DataLoader, DataLoader]:
    """Build (train_loader, val_loader) over pre-cached embeddings."""
    store = CachedEmbeddingStore(cache_dir=cache_dir, dtype=dtype)
    train_idx, val_idx = store.split_indices(val_fraction=val_fraction, seed=seed)

    train_loader = DataLoader(
        TensorDataset(train_idx),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=store.collate,
    )
    val_loader = DataLoader(
        TensorDataset(val_idx),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=store.collate,
    )
    return train_loader, val_loader
