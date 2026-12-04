"""Hard-negative k ablation: mine → train → exam eval → scoreboard (+ Trackio).

Isolated from soft-neg training/HPO. Only `k` changes across runs.

Run:
    uv run python experiments/hardneg_k/run.py
    uv run python experiments/hardneg_k/run.py --k 1 --k 7
    uv run python experiments/hardneg_k/run.py --skip-existing
    uv run trackio show --project decision-model
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import trackio
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from config import HeadConfig  # noqa: E402

# Reuse exam scoring from validation script
sys.path.insert(0, str(ROOT / "scripts" / "run" / "validation"))
from eval_heads import score_eval_split  # noqa: E402


def _load_cfg(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def eval_exam(ckpt_path: Path, eval_cache: Path) -> dict[str, Any]:
    eval_data = torch.load(eval_cache, map_location="cpu", weights_only=False)
    states = eval_data["states"].float()
    options = eval_data["options"].float()
    choice_option_ids: list[list[int]] = eval_data["choice_option_ids"]
    correct_idx: list[int] = list(eval_data["correct_idx"])
    qtypes: list[str] = list(eval_data["qtypes"])

    chance = sum(1.0 / len(ids) for ids in choice_option_ids) / len(choice_option_ids)
    frozen_acc, _ = score_eval_split(
        F.normalize(states, p=2, dim=-1),
        F.normalize(options, p=2, dim=-1),
        choice_option_ids,
        correct_idx,
        qtypes,
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BiEncoderHeads(ckpt.get("head_config", HeadConfig()))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        states_z = model.encode_states(states)
        options_z = model.encode_actions(options)
    exam_acc, per_qtype = score_eval_split(
        states_z, options_z, choice_option_ids, correct_idx, qtypes
    )

    return {
        "exam_acc": float(exam_acc),
        "frozen_exam_acc": float(frozen_acc),
        "chance": float(chance),
        "per_qtype": per_qtype,
        "best_epoch": ckpt.get("epoch"),
        "val_acc": float(ckpt["val_acc"]) if ckpt.get("val_acc") is not None else None,
        "val_loss": float(ckpt["val_loss"]) if ckpt.get("val_loss") is not None else None,
        "n_exam": len(choice_option_ids),
    }


def write_scoreboard(
    path: Path,
    *,
    control: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Hard-negative k ablation scoreboard",
        "",
        f"Updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "| Run | k | Exam top-1 | Val acc | Best epoch | Δ vs soft-neg | Ckpt |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        (
            f"| {control.get('label', 'soft-neg')} | — | "
            f"{control['exam_acc']:.3f} | {control['val_acc']:.3f} | — | "
            f"0.000 | `{control.get('ckpt', '')}` |"
        ),
    ]
    soft = float(control["exam_acc"])
    for r in sorted(rows, key=lambda x: int(x["k"])):
        exam = float(r["exam_acc"])
        val = r.get("val_acc")
        val_s = f"{val:.3f}" if val is not None else "—"
        epoch = r.get("best_epoch")
        epoch_s = str(epoch) if epoch is not None else "—"
        lines.append(
            f"| hardneg | {r['k']} | {exam:.3f} | {val_s} | {epoch_s} | "
            f"{exam - soft:+.3f} | `{r.get('ckpt', '')}` |"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def run_one_k(
    *,
    k: int,
    cfg: dict[str, Any],
    out_root: Path,
    skip_existing: bool,
) -> dict[str, Any] | None:
    k_dir = out_root / f"k{k}"
    mined_path = k_dir / "hardneg.json"
    ckpt_path = k_dir / "best.pt"
    result_path = out_root / "results.jsonl"

    if skip_existing and ckpt_path.exists():
        existing = [r for r in load_results(result_path) if int(r["k"]) == k]
        if existing:
            print(f"Skipping k={k} (checkpoint + result already exist)")
            return existing[-1]

    k_dir.mkdir(parents=True, exist_ok=True)
    mine_cfg = cfg.get("mine") or {}
    train_cfg = cfg.get("train") or {}
    tcfg = cfg.get("trackio") or {}

    mine_cmd = [
        "uv",
        "run",
        "python",
        "scripts/run/training/mine_hard_negatives.py",
        "--cache-dir",
        str(cfg["cache_dir"]),
        "--miner-ckpt",
        str(cfg["miner_ckpt"]),
        "--k-hard",
        str(k),
        "--hubness-k",
        str(mine_cfg.get("hubness_k", 10)),
        "--val-fraction",
        str(train_cfg.get("val_fraction", 0.1)),
        "--seed",
        str(train_cfg.get("seed", 42)),
        "--out",
        str(mined_path),
    ]
    if train_cfg.get("device"):
        mine_cmd.extend(["--device", str(train_cfg["device"])])
    _run(mine_cmd)

    train_cmd = [
        "uv",
        "run",
        "python",
        "scripts/run/training/train_hard_negatives.py",
        "--cache-dir",
        str(cfg["cache_dir"]),
        "--mined",
        str(mined_path),
        "--out-dir",
        str(k_dir),
        "--batch-size",
        str(train_cfg.get("batch_size", 64)),
        "--epochs",
        str(train_cfg.get("epochs", 20)),
        "--lr",
        str(train_cfg.get("lr", 3e-4)),
        "--weight-decay",
        str(train_cfg.get("weight_decay", 1e-2)),
        "--dropout",
        str(train_cfg.get("dropout", 0.2)),
        "--val-fraction",
        str(train_cfg.get("val_fraction", 0.1)),
        "--seed",
        str(train_cfg.get("seed", 42)),
        "--run-name",
        f"train-k{k}",
        "--trackio-project",
        str(tcfg.get("project", "decision-model")),
        "--trackio-group",
        str(tcfg.get("group", "hardneg-k-ablation")),
    ]
    if train_cfg.get("device"):
        train_cmd.extend(["--device", str(train_cfg["device"])])
    _run(train_cmd)

    metrics = eval_exam(ckpt_path, ROOT / cfg["eval_cache"])
    soft = float(cfg["soft_neg_control"]["exam_acc"])
    row = {
        "k": k,
        "exam_acc": metrics["exam_acc"],
        "val_acc": metrics["val_acc"],
        "val_loss": metrics["val_loss"],
        "best_epoch": metrics["best_epoch"],
        "frozen_exam_acc": metrics["frozen_exam_acc"],
        "chance": metrics["chance"],
        "delta_vs_soft": metrics["exam_acc"] - soft,
        "per_qtype": metrics["per_qtype"],
        "ckpt": str(ckpt_path.relative_to(ROOT)),
        "mined": str(mined_path.relative_to(ROOT)),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    # Drop prior row for this k so re-runs stay clean
    prior = [r for r in load_results(result_path) if int(r["k"]) != k]
    result_path.write_text(
        "".join(json.dumps(r) + "\n" for r in prior) + json.dumps(row) + "\n",
        encoding="utf-8",
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ablate hard-negative k: mine, train, eval, scoreboard + Trackio."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.yaml",
    )
    parser.add_argument(
        "--k",
        type=int,
        action="append",
        default=None,
        help="Override k list (repeatable). Default: config k_values",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip k runs that already have best.pt + a results.jsonl row",
    )
    parser.add_argument(
        "--no-trackio",
        action="store_true",
        help="Disable the ablation summary Trackio run (train runs still log unless edited)",
    )
    args = parser.parse_args()

    cfg = _load_cfg(args.config)
    out_root = ROOT / cfg["out_root"]
    out_root.mkdir(parents=True, exist_ok=True)
    k_values = args.k if args.k else list(cfg["k_values"])
    tcfg = cfg.get("trackio") or {}
    control = cfg["soft_neg_control"]

    print(
        f"Hard-neg k ablation | ks={k_values} | miner={cfg['miner_ckpt']} | "
        f"out={out_root.relative_to(ROOT)}"
    )

    summary_tracking = not args.no_trackio
    if summary_tracking:
        trackio.init(
            project=tcfg.get("project", "decision-model"),
            name="k-ablation-summary",
            group=tcfg.get("group", "hardneg-k-ablation"),
            config={
                "miner_ckpt": cfg["miner_ckpt"],
                "k_values": k_values,
                "soft_neg_exam": control["exam_acc"],
                "soft_neg_val": control["val_acc"],
                "train": cfg.get("train"),
                "mine": cfg.get("mine"),
            },
        )

    rows: list[dict[str, Any]] = []
    try:
        for k in k_values:
            print(f"\n======== k={k} ========")
            row = run_one_k(
                k=k,
                cfg=cfg,
                out_root=out_root,
                skip_existing=args.skip_existing,
            )
            if row is None:
                continue
            rows.append(row)
            print(
                f"k={k} → exam={row['exam_acc']:.3f} val={row.get('val_acc')} "
                f"Δsoft={row['delta_vs_soft']:+.3f}"
            )
            if summary_tracking:
                trackio.log(
                    {
                        "k": k,
                        "exam_acc": row["exam_acc"],
                        "val_acc": row["val_acc"],
                        "val_loss": row["val_loss"],
                        "best_epoch": row["best_epoch"],
                        "delta_vs_soft": row["delta_vs_soft"],
                        "frozen_exam_acc": row["frozen_exam_acc"],
                    }
                )

        # Rebuild scoreboard from full results file (includes skipped prior runs)
        all_rows = load_results(out_root / "results.jsonl")
        # Prefer latest row per k
        by_k: dict[int, dict[str, Any]] = {}
        for r in all_rows:
            by_k[int(r["k"])] = r
        write_scoreboard(
            out_root / "scoreboard.md",
            control=control,
            rows=list(by_k.values()),
        )
        print(f"\nScoreboard → {out_root.relative_to(ROOT)}/scoreboard.md")
        print(
            "Trackio:    uv run trackio show --project "
            f"{tcfg.get('project', 'decision-model')}"
        )
    finally:
        if summary_tracking:
            trackio.finish()


if __name__ == "__main__":
    main()
