"""Run mlx_lm.lora with metrics logged to Trackio (wandb-compatible shim).

mlx-lm only supports --report-to wandb|swanlab. Trackio speaks the wandb API, so we
register a thin shim as `wandb` before mlx-lm imports it, then pass --report-to wandb.

Smoke vs full is not a special mlx flag — use short --iters + a clear run/adapter name.

Examples:
  # smoke (Trackio project qwen-finetuning, run name smoke-100)
  uv run python run_lora.py --smoke

  # full-ish train
  uv run python run_lora.py --iters 600 --run-name full-600

  # pass-through any mlx_lm.lora flags after --
  uv run python run_lora.py --smoke -- --batch-size 1 --grad-checkpoint

Dashboard:
  uv run trackio show --project qwen-finetuning
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = "qwen-finetuning"
DEFAULT_DATA = HERE / "data"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def install_trackio_as_wandb() -> None:
    """Make `import wandb` inside mlx-lm resolve to Trackio."""
    import trackio

    shim = types.ModuleType("wandb")

    def init(*, project=None, name=None, dir=None, config=None, **kwargs):
        # mlx WandBCallback passes dir=; Trackio has no dir= — drop it.
        allowed = {
            k: v
            for k, v in kwargs.items()
            if k
            in {
                "group",
                "space_id",
                "resume",
                "settings",
                "private",
                "embed",
            }
        }
        return trackio.init(
            project=project or DEFAULT_PROJECT,
            name=name,
            config=config,
            **allowed,
        )

    shim.init = init  # type: ignore[attr-defined]
    shim.log = trackio.log  # type: ignore[attr-defined]
    shim.finish = trackio.finish  # type: ignore[attr-defined]
    shim.__getattr__ = lambda name: getattr(trackio, name)  # type: ignore[attr-defined]

    sys.modules["wandb"] = shim

    # If mlx_lm already imported a real/missing wandb, refresh the callback module binding.
    mod = sys.modules.get("mlx_lm.tuner.callbacks")
    if mod is not None:
        mod.wandb = shim


def build_mlx_argv(args: argparse.Namespace, passthrough: list[str]) -> list[str]:
    iters = args.iters
    run_name = args.run_name
    if args.smoke:
        iters = args.smoke_iters if args.iters is None else args.iters
        run_name = run_name or f"smoke-{iters}"
    else:
        iters = 600 if iters is None else iters
        run_name = run_name or f"lora-{iters}"

    adapter_path = args.adapter_path or str(HERE / "adapters" / run_name)

    argv = [
        "--model",
        args.model,
        "--train",
        "--data",
        str(args.data),
        "--fine-tune-type",
        "lora",
        "--mask-prompt",
        "--batch-size",
        str(args.batch_size),
        "--iters",
        str(iters),
        "--learning-rate",
        str(args.learning_rate),
        "--num-layers",
        str(args.num_layers),
        "--max-seq-length",
        str(args.max_seq_length),
        "--adapter-path",
        adapter_path,
        "--save-every",
        str(args.save_every),
        "--steps-per-report",
        str(args.steps_per_report),
        "--steps-per-eval",
        str(args.steps_per_eval),
        "--report-to",
        "wandb",
        "--project-name",
        args.project,
        *passthrough,
    ]
    print(f"Trackio project: {args.project}")
    print(f"Run / adapter:   {run_name}  →  {adapter_path}")
    print(f"Iters:           {iters}  ({'SMOKE' if args.smoke else 'train'})")
    print(f"Dashboard:       uv run trackio show --project {args.project}")
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="mlx-lm LoRA with Trackio logging (project qwen-finetuning)."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short pipeline check (default 100 iters, run name smoke-100).",
    )
    parser.add_argument("--smoke-iters", type=int, default=100)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--project", type=str, default=DEFAULT_PROJECT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--steps-per-report", type=int, default=10)
    parser.add_argument("--steps-per-eval", type=int, default=50)
    args, passthrough = parser.parse_known_args()
    # Allow `run_lora.py --smoke -- --batch-size 1`
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    if not (args.data / "train.jsonl").exists():
        raise SystemExit(
            f"Missing {args.data / 'train.jsonl'}. Run: uv run python prepare_mlx_data.py"
        )

    install_trackio_as_wandb()

    mlx_argv = build_mlx_argv(args, passthrough)
    sys.argv = ["mlx_lm.lora", *mlx_argv]

    from mlx_lm.lora import main as mlx_lora_main

    mlx_lora_main()


if __name__ == "__main__":
    main()
