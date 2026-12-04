"""Compare System One / choice models on the domain exam (single config-driven script).

Reads `configs/eval_baselines.yaml`, runs every `enabled` model on the same JSONL
exam rows, writes a scoreboard + JSON, and optionally logs to Trackio.

Run:
    uv sync --extra baselines          # once: bev-decider + opendecider
    uv run python scripts/run/validation/eval_baselines.py
    uv run python scripts/run/validation/eval_baselines.py --only soft-neg,bev-decider-0.4B
    uv run python scripts/run/validation/eval_baselines.py --limit 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "run" / "validation"))

from bi_encoder import BiEncoderHeads  # noqa: E402
from config import HeadConfig  # noqa: E402
from data import load_jsonl  # noqa: E402
from eval_heads import score_eval_split  # noqa: E402


class Predictor(Protocol):
    def predict_idx(self, row: dict[str, Any]) -> int: ...


def _choice_question(row: dict[str, Any]) -> dict[str, Any]:
    """Typed Choice payload shared by bev-decider / OpenDecider / CLM HTTP."""
    choices: list[str] = list(row["choices"])
    # Stable unique keys even if two option strings collide.
    criteria = {f"opt_{i}": text for i, text in enumerate(choices)}
    return {
        "type": "choice",
        "instructions": row.get("question") or "Pick the best option.",
        "criteria": criteria,
    }


def _pred_from_choice_key(choice_key: str, n: int) -> int:
    if not str(choice_key).startswith("opt_"):
        raise ValueError(f"unexpected choice key: {choice_key!r}")
    idx = int(str(choice_key).split("_", 1)[1])
    if idx < 0 or idx >= n:
        raise ValueError(f"choice index out of range: {choice_key!r}")
    return idx


@dataclass
class ModelResult:
    id: str
    type: str
    exam_acc: float
    n: int
    correct: int
    seconds: float
    skipped: bool = False
    skip_reason: str | None = None
    error: str | None = None


class OurHeadsPredictor:
    """Score from cache/eval.pt (same rows as exam JSONL)."""

    def __init__(self, ckpt: Path, eval_cache: Path) -> None:
        data = torch.load(eval_cache, map_location="cpu", weights_only=False)
        self.choice_option_ids: list[list[int]] = data["choice_option_ids"]
        self.correct_idx = list(data["correct_idx"])
        self.qtypes = list(data["qtypes"])
        states = data["states"].float()
        options = data["options"].float()

        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = BiEncoderHeads(blob.get("head_config", HeadConfig()))
        model.load_state_dict(blob["model_state_dict"])
        model.eval()
        with torch.no_grad():
            self.states_z = model.encode_states(states)
            self.options_z = model.encode_actions(options)

    def accuracy(self, n: int | None = None) -> tuple[float, int]:
        n = n or len(self.choice_option_ids)
        ids = self.choice_option_ids[:n]
        correct = self.correct_idx[:n]
        qtypes = self.qtypes[:n]
        acc, _ = score_eval_split(
            self.states_z[:n], self.options_z, ids, correct, qtypes
        )
        return float(acc), int(round(acc * n))


class FrozenCachePredictor:
    def __init__(self, eval_cache: Path) -> None:
        data = torch.load(eval_cache, map_location="cpu", weights_only=False)
        self.choice_option_ids: list[list[int]] = data["choice_option_ids"]
        self.correct_idx = list(data["correct_idx"])
        self.qtypes = list(data["qtypes"])
        self.states_z = F.normalize(data["states"].float(), p=2, dim=-1)
        self.options_z = F.normalize(data["options"].float(), p=2, dim=-1)

    def accuracy(self, n: int | None = None) -> tuple[float, int]:
        n = n or len(self.choice_option_ids)
        acc, _ = score_eval_split(
            self.states_z[:n],
            self.options_z,
            self.choice_option_ids[:n],
            self.correct_idx[:n],
            self.qtypes[:n],
        )
        return float(acc), int(round(acc * n))


class BevDeciderPredictor:
    def __init__(self, *, device: str, precision: str = "fp32") -> None:
        try:
            from bev_decider import load  # type: ignore
        except ImportError as e:
            raise ImportError(
                "bev-decider not installed. Run: uv sync --extra baselines"
            ) from e
        self.model = load(device=device, precision=precision)

    def predict_idx(self, row: dict[str, Any]) -> int:
        answers = self.model.decide(
            {"message": row["state"]},
            {"q": _choice_question(row)},
        )
        key = answers["q"]["choice"]
        return _pred_from_choice_key(key, len(row["choices"]))


class OpenDeciderPredictor:
    def __init__(self, model_id: str) -> None:
        try:
            from opendecider import load  # type: ignore
        except ImportError as e:
            raise ImportError(
                "opendecider not installed. Run: uv sync --extra baselines"
            ) from e
        self.model = load(model_id)

    def predict_idx(self, row: dict[str, Any]) -> int:
        result = self.model.system_one(
            row["state"],
            {"q": _choice_question(row)},
        )
        answers = result["answers"] if isinstance(result, dict) and "answers" in result else result
        key = answers["q"]["choice"]
        return _pred_from_choice_key(key, len(row["choices"]))


class ClmHttpPredictor:
    """CLM / Jev-compatible POST {base}/v1/systemone (or {base}/system_one)."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def predict_idx(self, row: dict[str, Any]) -> int:
        payload = {
            "state": row["state"],
            "questions": {"q": _choice_question(row)},
        }
        body = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None
        for path in ("/v1/systemone", "/system_one", "/v1/system_one"):
            req = urllib.request.Request(
                self.base_url + path,
                data=body,
                headers={"content-type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                answers = data.get("answers") or data
                key = answers["q"]["choice"]
                return _pred_from_choice_key(key, len(row["choices"]))
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, ValueError) as e:
                last_err = e
                continue
        raise RuntimeError(f"CLM HTTP failed against {self.base_url}: {last_err}")


def score_rows(predictor: Predictor, rows: list[dict[str, Any]]) -> tuple[float, int]:
    correct = 0
    for row in rows:
        pred = predictor.predict_idx(row)
        if pred == int(row["correct_idx"]):
            correct += 1
    return correct / len(rows), correct


def write_scoreboard(
    path: Path,
    results: list[ModelResult],
    *,
    control_acc: float,
) -> None:
    lines = [
        "# Exam baseline comparison",
        "",
        f"Updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "| Model | Exam top-1 | Correct | Seconds | Δ vs soft-neg | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if r.skipped or r.error:
            status = r.skip_reason or r.error or "skipped"
            lines.append(
                f"| {r.id} | — | — | — | — | {status} |"
            )
            continue
        delta = r.exam_acc - control_acc
        lines.append(
            f"| {r.id} | {r.exam_acc:.3f} | {r.correct}/{r.n} | "
            f"{r.seconds:.1f} | {delta:+.3f} | ok |"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_model(
    spec: dict[str, Any],
    *,
    rows: list[dict[str, Any]],
    eval_cache: Path,
    device: str,
) -> ModelResult:
    mid = spec["id"]
    mtype = spec["type"]
    t0 = time.perf_counter()

    if mtype == "unavailable":
        return ModelResult(
            id=mid,
            type=mtype,
            exam_acc=0.0,
            n=len(rows),
            correct=0,
            seconds=0.0,
            skipped=True,
            skip_reason=spec.get("note") or "unavailable on this setup",
        )

    try:
        if mtype == "our_heads":
            pred = OurHeadsPredictor(ROOT / spec["ckpt"], eval_cache)
            acc, correct = pred.accuracy(n=len(rows))
        elif mtype == "frozen":
            pred = FrozenCachePredictor(eval_cache)
            acc, correct = pred.accuracy(n=len(rows))
        elif mtype == "bev_decider":
            p = BevDeciderPredictor(
                device=device, precision=str(spec.get("precision", "fp32"))
            )
            acc, correct = score_rows(p, rows)
        elif mtype == "opendecider":
            p = OpenDeciderPredictor(str(spec["model"]))
            acc, correct = score_rows(p, rows)
        elif mtype == "clm_http":
            p = ClmHttpPredictor(str(spec["base_url"]))
            acc, correct = score_rows(p, rows)
        else:
            return ModelResult(
                id=mid,
                type=mtype,
                exam_acc=0.0,
                n=len(rows),
                correct=0,
                seconds=0.0,
                skipped=True,
                skip_reason=f"unknown type {mtype!r}",
            )
    except Exception as e:  # noqa: BLE001 — report per-model failures, keep suite going
        return ModelResult(
            id=mid,
            type=mtype,
            exam_acc=0.0,
            n=len(rows),
            correct=0,
            seconds=time.perf_counter() - t0,
            error=f"{type(e).__name__}: {e}",
        )

    return ModelResult(
        id=mid,
        type=mtype,
        exam_acc=float(acc),
        n=len(rows),
        correct=int(correct),
        seconds=time.perf_counter() - t0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Config-driven System One baseline comparison on the domain exam."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "eval_baselines.yaml",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated model ids to run (overrides enabled flags)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Score only first N rows")
    parser.add_argument("--no-trackio", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exam_path = ROOT / cfg["exam_jsonl"]
    eval_cache = ROOT / cfg["eval_cache"]
    out_dir = ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = str(cfg.get("device", "cpu"))

    rows = load_jsonl(exam_path)
    limit = args.limit if args.limit is not None else cfg.get("limit")
    if limit is not None:
        rows = rows[: int(limit)]

    if eval_cache.exists():
        cached = torch.load(eval_cache, map_location="cpu", weights_only=False)
        n_cache = len(cached["choice_option_ids"])
        if n_cache != len(load_jsonl(exam_path)):
            print(
                f"Warning: eval_cache rows ({n_cache}) != exam_jsonl "
                f"({len(load_jsonl(exam_path))}); our_heads/frozen may misalign"
            )

    only = (
        {x.strip() for x in args.only.split(",") if x.strip()}
        if args.only
        else None
    )
    specs = []
    for spec in cfg.get("models") or []:
        if only is not None:
            if spec["id"] in only:
                specs.append(spec)
        elif spec.get("enabled", False):
            specs.append(spec)

    if not specs:
        raise SystemExit("No models selected. Enable entries in the YAML or pass --only.")

    print(f"Exam: {exam_path.relative_to(ROOT)} ({len(rows)} rows)")
    print(f"Models: {[s['id'] for s in specs]}")

    results: list[ModelResult] = []
    for spec in specs:
        print(f"\n=== {spec['id']} ({spec['type']}) ===")
        r = run_model(spec, rows=rows, eval_cache=eval_cache, device=device)
        results.append(r)
        if r.skipped:
            print(f"  skipped: {r.skip_reason}")
        elif r.error:
            print(f"  error: {r.error}")
        else:
            print(f"  exam_acc={r.exam_acc:.3f} ({r.correct}/{r.n}) in {r.seconds:.1f}s")

    control = float(cfg.get("ours_control", {}).get("exam_acc", 0.96))
    soft = next((r for r in results if r.id == "soft-neg" and not r.error and not r.skipped), None)
    if soft is not None:
        control = soft.exam_acc

    scoreboard = out_dir / "scoreboard.md"
    write_scoreboard(scoreboard, results, control_acc=control)
    payload = {
        "exam_jsonl": str(exam_path.relative_to(ROOT)),
        "n": len(rows),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "control_exam_acc": control,
        "results": [r.__dict__ for r in results],
    }
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {scoreboard.relative_to(ROOT)}")
    print(f"Wrote {(out_dir / 'results.json').relative_to(ROOT)}")

    tcfg = cfg.get("trackio") or {}
    if tcfg.get("enabled", False) and not args.no_trackio:
        import trackio

        trackio.init(
            project=tcfg.get("project", "decision-model"),
            name=tcfg.get("name", "exam-compare"),
            group=tcfg.get("group", "exam-baselines"),
            config={"exam": str(exam_path), "n": len(rows), "models": [s["id"] for s in specs]},
        )
        try:
            for r in results:
                if r.skipped or r.error:
                    continue
                trackio.log(
                    {
                        "model_id": r.id,
                        "exam_acc": r.exam_acc,
                        "seconds": r.seconds,
                        "delta_vs_soft": r.exam_acc - control,
                    }
                )
        finally:
            trackio.finish()
        print(
            "Trackio: uv run trackio show --project "
            f"{tcfg.get('project', 'decision-model')}"
        )


if __name__ == "__main__":
    main()
