"""Optuna hyperparameter sweep for soft-negative bi-encoder head training.

Each trial trains via `Trainer` and logs one Trackio run under a shared group
(Trackio's recommended Optuna pattern: https://huggingface.co/docs/trackio/sweeps).

Run:
    uv run python scripts/run/training/sweep_soft_negatives.py
    uv run python scripts/run/training/sweep_soft_negatives.py --n-trials 5
    uv run trackio show --project decision-model

Resume the same study (SQLite storage):
    uv run python scripts/run/training/sweep_soft_negatives.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import optuna
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from train import Trainer  # noqa: E402


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _suggest(trial: optuna.Trial, name: str, spec: dict[str, Any]) -> Any:
    kind = spec["type"]
    if kind == "float":
        return trial.suggest_float(
            name,
            float(spec["low"]),
            float(spec["high"]),
            log=bool(spec.get("log", False)),
        )
    if kind == "int":
        kwargs: dict[str, Any] = {
            "log": bool(spec.get("log", False)),
        }
        if "step" in spec and spec["step"] is not None:
            kwargs["step"] = spec["step"]
        return trial.suggest_int(
            name, int(spec["low"]), int(spec["high"]), **kwargs
        )
    if kind == "categorical":
        return trial.suggest_categorical(name, list(spec["choices"]))
    raise ValueError(f"unsupported search type for {name}: {kind}")


def build_trial_cfg(
    trial: optuna.Trial,
    *,
    base_cfg: dict[str, Any],
    sweep_cfg: dict[str, Any],
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.update(sweep_cfg.get("fixed") or {})

    suggested: dict[str, Any] = {}
    for name, spec in (sweep_cfg.get("search") or {}).items():
        suggested[name] = _suggest(trial, name, spec)
    cfg.update(suggested)

    out_root = ROOT / sweep_cfg["out_root"]
    trial_dir = out_root / f"trial_{trial.number:03d}"
    cfg["out_dir"] = str(trial_dir.relative_to(ROOT))

    tcfg = copy.deepcopy(sweep_cfg.get("trackio") or {})
    tcfg.setdefault("enabled", True)
    tcfg["name"] = f"trial-{trial.number:03d}"
    # Keep suggested hparams visible in Trackio config panel.
    cfg["trackio"] = tcfg
    cfg["_optuna_trial"] = trial.number
    cfg["_suggested"] = suggested
    return cfg


def make_objective(
    *,
    base_cfg: dict[str, Any],
    sweep_cfg: dict[str, Any],
):
    def objective(trial: optuna.Trial) -> float:
        cfg = build_trial_cfg(trial, base_cfg=base_cfg, sweep_cfg=sweep_cfg)
        suggested = cfg.pop("_suggested")
        trial_no = cfg.pop("_optuna_trial")
        print(
            f"\n=== Trial {trial_no} ===\n"
            + "\n".join(f"  {k}: {v}" for k, v in suggested.items())
        )
        best_val_acc = float(Trainer(cfg, config_name=f"trial-{trial_no:03d}").fit())
        # Attach extras for Optuna dashboard / best-trial dump
        trial.set_user_attr("out_dir", cfg["out_dir"])
        trial.set_user_attr("suggested", suggested)
        return best_val_acc

    return objective


def dump_best(study: optuna.Study, out_root: Path, base_cfg: dict[str, Any]) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    best = study.best_trial
    payload = {
        "study_name": study.study_name,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_trial_number": best.number,
        "best_out_dir": best.user_attrs.get("out_dir"),
        "n_trials": len(study.trials),
    }
    json_path = out_root / "best_params.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Ready-to-train YAML: base + winning knobs
    train_cfg = copy.deepcopy(base_cfg)
    train_cfg.update(study.best_params)
    train_cfg["out_dir"] = str((out_root / "best_retrain").relative_to(ROOT))
    train_cfg.setdefault("trackio", {})
    train_cfg["trackio"]["enabled"] = True
    train_cfg["trackio"]["name"] = "best-retrain"
    train_cfg["trackio"]["group"] = "soft-negatives-hpo-best"
    yaml_path = out_root / "best_train.yaml"
    yaml_path.write_text(
        yaml.safe_dump(train_cfg, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optuna sweep for soft-negative BiEncoderHeads training."
    )
    parser.add_argument(
        "--sweep-config",
        type=Path,
        default=ROOT / "configs" / "sweep_soft_negatives.yaml",
    )
    parser.add_argument("--n-trials", type=int, default=None, help="Override n_trials")
    parser.add_argument(
        "--study-name",
        type=str,
        default=None,
        help="Override study name (also changes SQLite study identity)",
    )
    args = parser.parse_args()

    sweep_cfg = _load_yaml(args.sweep_config)
    base_path = ROOT / sweep_cfg["base_config"]
    base_cfg = _load_yaml(base_path)

    n_trials = args.n_trials if args.n_trials is not None else int(sweep_cfg["n_trials"])
    study_name = args.study_name or sweep_cfg["study_name"]
    out_root = ROOT / sweep_cfg["out_root"]
    out_root.mkdir(parents=True, exist_ok=True)

    storage_path = ROOT / sweep_cfg["storage"]
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path}"

    sampler = optuna.samplers.TPESampler(seed=int(sweep_cfg.get("seed", 42)))
    study = optuna.create_study(
        study_name=study_name,
        direction=sweep_cfg.get("direction", "maximize"),
        storage=storage,
        load_if_exists=True,
        sampler=sampler,
    )

    print(
        f"Optuna study={study_name} | storage={storage_path} | "
        f"n_trials={n_trials} | trackio group={sweep_cfg.get('trackio', {}).get('group')}"
    )
    study.optimize(
        make_objective(base_cfg=base_cfg, sweep_cfg=sweep_cfg),
        n_trials=n_trials,
        n_jobs=1,
    )

    yaml_path = dump_best(study, out_root, base_cfg)
    print("\n=== Sweep done ===")
    print(f"Best val_acc: {study.best_value:.4f}")
    print(f"Best params:  {study.best_params}")
    print(f"Wrote:        {out_root / 'best_params.json'}")
    print(f"Retrain cfg:  {yaml_path}")
    print(
        "Dashboard:    uv run trackio show --project "
        f"{sweep_cfg.get('trackio', {}).get('project', 'decision-model')}"
    )


if __name__ == "__main__":
    main()
