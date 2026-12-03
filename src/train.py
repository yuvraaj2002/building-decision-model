"""Class-based, config-driven training loop for BiEncoderHeads on cached embeddings.

Run:
    uv run python src/train.py
    uv run python src/train.py --config configs/train.yaml

Dashboard (after / during runs):
    uv run trackio show --project decision-model
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import trackio
import yaml

from bi_encoder import BiEncoderHeads
from cached_batch import CachedEmbeddingBatch, make_cached_loaders
from config import HeadConfig
from loss import MaskedOptionLoss

ROOT = Path(__file__).resolve().parents[1]


def _flatten_hparams(cfg: dict[str, Any]) -> dict[str, Any]:
    """Config logged to Trackio (exclude nested tracker settings / paths noise optional)."""
    skip = {"trackio"}
    return {k: v for k, v in cfg.items() if k not in skip}


class Trainer:
    """Manages BiEncoderHeads training, validation, and checkpointing."""

    def __init__(self, cfg: dict, config_name: str = "train.yaml") -> None:
        self.cfg = cfg
        self.config_name = config_name
        torch.manual_seed(cfg["seed"])

        self.device = torch.device(cfg["device"])
        self.out_dir = ROOT / cfg["out_dir"]
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.train_loader, self.val_loader = make_cached_loaders(
            cache_dir=ROOT / cfg["cache_dir"],
            batch_size=cfg["batch_size"],
            val_fraction=cfg["val_fraction"],
            seed=cfg["seed"],
        )

        self.head_cfg = HeadConfig(
            in_dim=cfg["in_dim"],
            out_dim=cfg["out_dim"],
            init_scale=cfg["init_scale"],
            dropout=cfg["dropout"],
        )
        self.model = BiEncoderHeads(self.head_cfg).to(self.device)
        self.criterion = MaskedOptionLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        self._tracking = bool(cfg.get("trackio", {}).get("enabled", False))

    @classmethod
    def from_yaml(cls, config_path: Path) -> Trainer:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return cls(cfg, config_name=config_path.name)

    def _start_tracking(self) -> None:
        if not self._tracking:
            return
        tcfg = self.cfg.get("trackio", {})
        run_name = tcfg.get("name") or Path(self.cfg["out_dir"]).name
        trackio.init(
            project=tcfg.get("project", "decision-model"),
            name=run_name,
            group=tcfg.get("group"),
            config=_flatten_hparams(self.cfg),
        )

    @staticmethod
    def count_correct(
        scores: torch.Tensor, mask: torch.Tensor, target_idx: torch.Tensor
    ) -> int:
        preds = scores.masked_fill(~mask, float("-inf")).argmax(dim=-1)
        return int((preds == target_idx).sum().item())

    def move_batch(
        self, batch: CachedEmbeddingBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            batch.state_embs.to(self.device),
            batch.option_embs.to(self.device),
            batch.mask.to(self.device),
            batch.target_idx.to(self.device),
        )

    def run_epoch(
        self,
        loader: torch.utils.data.DataLoader,
        *,
        training: bool = False,
        frozen_scale: float | None = None,
    ) -> tuple[float, float]:
        """Run one train or eval epoch; frozen_scale skips the projection heads."""
        self.model.train(training)
        total_loss, total_correct, total_rows = 0.0, 0, 0

        for batch in loader:
            states, options, mask, target_idx = self.move_batch(batch)
            with torch.set_grad_enabled(training):
                if frozen_scale is not None:
                    s = F.normalize(states, p=2, dim=-1)
                    o = F.normalize(options, p=2, dim=-1)
                    scores = frozen_scale * (s @ o.T)
                else:
                    scores = self.model.score_options(states, options, scaled=True)
                loss = self.criterion(scores, mask, target_idx)

            if training:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            bsz = states.shape[0]
            total_loss += float(loss.item()) * bsz
            total_correct += self.count_correct(scores, mask, target_idx)
            total_rows += bsz

        return total_loss / total_rows, total_correct / total_rows

    def fit(self) -> float:
        self._start_tracking()
        try:
            frozen_loss, frozen_acc = self.run_epoch(
                self.val_loader, frozen_scale=self.head_cfg.init_scale
            )
            print(
                f"Device={self.device} | Config={self.config_name} | "
                f"Frozen val: loss={frozen_loss:.4f} acc={frozen_acc:.3f}"
            )
            if self._tracking:
                trackio.log(
                    {
                        "epoch": 0,
                        "frozen_val_loss": frozen_loss,
                        "frozen_val_acc": frozen_acc,
                    }
                )

            best_val_acc = -1.0
            best_val_loss = float("inf")
            best_epoch = 0
            epochs = self.cfg["epochs"]
            for epoch in range(1, epochs + 1):
                tr_loss, tr_acc = self.run_epoch(self.train_loader, training=True)
                va_loss, va_acc = self.run_epoch(self.val_loader, training=False)
                scale = float(self.model.scale.item())
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} | "
                    f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | "
                    f"val_loss={va_loss:.4f} val_acc={va_acc:.3f} | "
                    f"scale={scale:.2f}"
                )
                if self._tracking:
                    trackio.log(
                        {
                            "epoch": epoch,
                            "train_loss": tr_loss,
                            "train_acc": tr_acc,
                            "val_loss": va_loss,
                            "val_acc": va_acc,
                            "scale": scale,
                        }
                    )
                if va_acc > best_val_acc:
                    best_val_acc = va_acc
                    best_val_loss = va_loss
                    best_epoch = epoch
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "val_loss": va_loss,
                            "val_acc": va_acc,
                            "head_config": self.head_cfg,
                        },
                        self.out_dir / "best.pt",
                    )

            print(f"Done. Best val_acc={best_val_acc:.3f}. Saved to {self.out_dir}/")
            if self._tracking:
                trackio.log(
                    {
                        "best_epoch": best_epoch,
                        "best_val_acc": best_val_acc,
                        "best_val_loss": best_val_loss,
                    }
                )
            return best_val_acc
        finally:
            if self._tracking:
                trackio.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiEncoderHeads from YAML config.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Override trackio.run name (useful for hyperparam sweeps)",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.run_name:
        cfg.setdefault("trackio", {})["name"] = args.run_name
        cfg.setdefault("trackio", {})["enabled"] = True
    Trainer(cfg, config_name=args.config.name).fit()


if __name__ == "__main__":
    main()
