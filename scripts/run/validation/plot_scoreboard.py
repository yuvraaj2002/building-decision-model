#!/usr/bin/env python3
"""Generate static evaluation charts for the README scoreboard.

Reads results under results/ when present, falls back to the frozen README numbers,
and writes PNGs (+ SVG) into assets/eval/.

Usage:
  uv sync --extra charts
  uv run python scripts/run/validation/plot_scoreboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "assets" / "eval"

# Technical palette — muted slate / teal / amber (no purple)
C = {
    "bg": "#f7f8fa",
    "paper": "#ffffff",
    "grid": "#e6e8ec",
    "text": "#1a1d23",
    "muted": "#5c6570",
    "chance": "#9aa3ad",
    "frozen": "#6b7280",
    "champ": "#0f766e",
    "hardneg": "#2563eb",
    "baseline": "#b45309",
    "delta_neg": "#b91c1c",
    "delta_pos": "#15803d",
    "bar_line": "#0f172a",
}

def _base_layout(**overrides) -> dict:
    layout = dict(
        paper_bgcolor=C["paper"],
        plot_bgcolor=C["bg"],
        font=dict(family="IBM Plex Sans, Inter, Helvetica, Arial, sans-serif", size=13, color=C["text"]),
        margin=dict(l=60, r=28, t=56, b=56),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    layout.update(overrides)
    return layout


def _axis(**kwargs):
    base = dict(
        showgrid=True,
        gridcolor=C["grid"],
        zeroline=False,
        showline=True,
        linecolor="#cbd2d9",
        ticks="outside",
        tickcolor="#cbd2d9",
        title_font=dict(size=12, color=C["muted"]),
    )
    base.update(kwargs)
    return base


def _write(fig: go.Figure, stem: str) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ext, scale in (("png", 2), ("svg", 1)):
        path = OUT_DIR / f"{stem}.{ext}"
        fig.write_image(str(path), width=960, height=480, scale=scale)
        paths.append(path)
        print(f"wrote {path.relative_to(ROOT)}")
    return paths


def load_scoreboard_runs() -> list[dict]:
    """Main scoreboard rows (exam + val)."""
    soft = {"run": "Soft negs", "exam": 0.960, "val": 0.953, "kind": "champ"}
    chance = {"run": "Random chance", "exam": 0.247, "val": None, "kind": "chance"}
    frozen = {"run": "Frozen baseline", "exam": 0.370, "val": 0.383, "kind": "frozen"}

    hardneg_path = ROOT / "results" / "experiments" / "hardneg_k" / "results.jsonl"
    hard: list[dict] = []
    if hardneg_path.exists():
        for line in hardneg_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            hard.append(
                {
                    "run": f"Hardneg k={row['k']}",
                    "exam": float(row["exam_acc"]),
                    "val": float(row["val_acc"]),
                    "kind": "hardneg",
                    "k": int(row["k"]),
                }
            )
    else:
        hard = [
            {"run": "Hardneg k=1", "exam": 0.950, "val": 0.947, "kind": "hardneg", "k": 1},
            {"run": "Hardneg k=3", "exam": 0.955, "val": 0.937, "kind": "hardneg", "k": 3},
            {"run": "Hardneg k=5", "exam": 0.950, "val": 0.945, "kind": "hardneg", "k": 5},
            {"run": "Hardneg k=7", "exam": 0.950, "val": 0.955, "kind": "hardneg", "k": 7},
        ]

    return [chance, frozen, soft, *hard]


def load_baselines() -> list[dict]:
    path = ROOT / "results" / "baselines" / "results.json"
    if path.exists():
        payload = json.loads(path.read_text())
        rows = []
        for r in payload["results"]:
            if r.get("skipped"):
                continue
            rows.append(
                {
                    "id": r["id"],
                    "exam": float(r["exam_acc"]),
                    "correct": int(r["correct"]),
                    "n": int(r["n"]),
                    "type": r.get("type", ""),
                }
            )
        return rows

    return [
        {"id": "soft-neg", "exam": 0.960, "correct": 192, "n": 200, "type": "our_heads"},
        {"id": "hardneg-k3", "exam": 0.955, "correct": 191, "n": 200, "type": "our_heads"},
        {"id": "hardneg-k7", "exam": 0.950, "correct": 190, "n": 200, "type": "our_heads"},
        {"id": "frozen", "exam": 0.370, "correct": 74, "n": 200, "type": "frozen"},
        {"id": "bev-decider-0.4B", "exam": 0.815, "correct": 163, "n": 200, "type": "bev_decider"},
        {"id": "opendecider-nano", "exam": 0.850, "correct": 170, "n": 200, "type": "opendecider"},
    ]


def load_error_margins() -> list[float]:
    path = ROOT / "results" / "error_analysis_softneg_exam.json"
    if not path.exists():
        return [0.06, 0.0146, 0.152, 0.2151, 0.0723, 0.3593, 0.1666, 0.2208]
    rows = json.loads(path.read_text())
    return [float(r["margin_pred_minus_gold"]) for r in rows]


def color_for(kind: str) -> str:
    return {
        "chance": C["chance"],
        "frozen": C["frozen"],
        "champ": C["champ"],
        "hardneg": C["hardneg"],
        "baseline": C["baseline"],
    }.get(kind, C["hardneg"])


def chart_exam_top1(runs: list[dict]) -> go.Figure:
    labels = [r["run"] for r in runs]
    values = [r["exam"] for r in runs]
    colors = [color_for(r["kind"]) for r in runs]
    text = [f"{v:.1%}" for v in values]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colors, line=dict(color=C["bar_line"], width=0.6)),
            text=text,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>exam top-1=%{y:.3f}<extra></extra>",
        )
    )
    soft = next(r for r in runs if r["kind"] == "champ")
    fig.add_hline(
        y=soft["exam"],
        line=dict(color=C["champ"], width=1.5, dash="dot"),
        annotation_text=f"champ {soft['exam']:.3f}",
        annotation_position="top left",
        annotation_font=dict(size=11, color=C["champ"]),
    )
    fig.update_layout(
        **_base_layout(
            title=dict(text="Exam top-1 · Support & intent routing (n=200)", x=0.02, xanchor="left"),
            yaxis=_axis(title="Exam top-1 accuracy", range=[0, 1.08], tickformat=".0%"),
            xaxis=_axis(title="", showgrid=False, tickangle=-20),
            showlegend=False,
        )
    )
    return fig


def chart_hardneg_ablation(runs: list[dict]) -> go.Figure:
    soft = next(r for r in runs if r["kind"] == "champ")
    hard = [r for r in runs if r["kind"] == "hardneg"]
    ks = [r["k"] for r in hard]
    exam = [r["exam"] for r in hard]
    val = [r["val"] for r in hard]
    delta = [r["exam"] - soft["exam"] for r in hard]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        subplot_titles=("Exam vs val by k", "Δ exam vs soft-neg"),
        horizontal_spacing=0.10,
    )
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=exam,
            mode="lines+markers",
            name="Exam top-1",
            line=dict(color=C["hardneg"], width=2.5),
            marker=dict(size=10, symbol="circle"),
            hovertemplate="k=%{x}<br>exam=%{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=val,
            mode="lines+markers",
            name="Val acc",
            line=dict(color="#94a3b8", width=2, dash="dash"),
            marker=dict(size=9, symbol="diamond"),
            hovertemplate="k=%{x}<br>val=%{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=soft["exam"],
        line=dict(color=C["champ"], width=1.5, dash="dot"),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=1,
        y=soft["exam"],
        text="soft-neg exam",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font=dict(size=10, color=C["champ"]),
        xref="x",
        yref="y",
        xshift=4,
        yshift=2,
    )

    bar_colors = [C["delta_neg"] if d < 0 else C["delta_pos"] for d in delta]
    fig.add_trace(
        go.Bar(
            x=[f"k={k}" for k in ks],
            y=delta,
            marker=dict(color=bar_colors, line=dict(color=C["bar_line"], width=0.5)),
            text=[f"{d:+.1%}" for d in delta],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
            hovertemplate="%{x}<br>Δ=%{y:+.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0, line=dict(color=C["muted"], width=1), row=1, col=2)

    fig.update_layout(
        **_base_layout(
            title=dict(text="Hard-neg k ablation · no k beats soft-neg on exam", x=0.02, xanchor="left"),
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
            margin=dict(l=56, r=24, t=72, b=48),
        )
    )
    fig.update_xaxes(
        _axis(title="k (hard negatives)", tickmode="array", tickvals=ks, showgrid=False),
        row=1,
        col=1,
    )
    fig.update_yaxes(_axis(title="Accuracy", tickformat=".1%", range=[0.92, 0.97]), row=1, col=1)
    fig.update_xaxes(_axis(title="", showgrid=False), row=1, col=2)
    fig.update_yaxes(
        _axis(title="Δ exam", tickformat="+.1%", range=[min(delta) - 0.008, 0.004]),
        row=1,
        col=2,
    )
    return fig


def chart_baselines(rows: list[dict]) -> go.Figure:
    # Sort by exam ascending so champ sits at top of horizontal bars
    rows = sorted(rows, key=lambda r: r["exam"])
    labels = [r["id"] for r in rows]
    values = [r["exam"] for r in rows]
    colors = []
    for r in rows:
        if r["id"] == "soft-neg":
            colors.append(C["champ"])
        elif r["type"] in {"our_heads", "frozen"} or r["id"].startswith("hardneg"):
            colors.append(C["hardneg"] if r["id"] != "frozen" else C["frozen"])
        else:
            colors.append(C["baseline"])

    soft = next(r for r in rows if r["id"] == "soft-neg")
    text = [f"{v:.1%}  ({r['correct']}/{r['n']})" for v, r in zip(values, rows)]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker=dict(color=colors, line=dict(color=C["bar_line"], width=0.5)),
            text=text,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>exam=%{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=soft["exam"],
        line=dict(color=C["champ"], width=1.5, dash="dot"),
    )
    fig.update_layout(
        **_base_layout(
            title=dict(text="External baselines · same 200-row exam", x=0.02, xanchor="left"),
            xaxis=_axis(title="Exam top-1", range=[0, 1.18], tickformat=".0%"),
            yaxis=_axis(title="", showgrid=False),
            showlegend=False,
            height=480,
            margin=dict(l=140, r=80, t=56, b=48),
        )
    )
    return fig


def chart_error_margins(margins: list[float]) -> go.Figure:
    labels = [f"miss {i+1}" for i in range(len(margins))]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=margins,
            marker=dict(color="#dc2626", line=dict(color=C["bar_line"], width=0.5)),
            text=[f"{m:.3f}" for m in margins],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>pred−gold margin=%{y:.4f}<extra></extra>",
        )
    )
    mean_m = sum(margins) / len(margins)
    fig.add_hline(
        y=mean_m,
        line=dict(color=C["muted"], width=1.5, dash="dash"),
        annotation_text=f"mean {mean_m:.3f}",
        annotation_position="top right",
        annotation_font=dict(size=11, color=C["muted"]),
    )
    fig.update_layout(
        **_base_layout(
            title=dict(
                text=f"Soft-neg exam misses · pred−gold score margin (n={len(margins)})",
                x=0.02,
                xanchor="left",
            ),
            yaxis=_axis(title="Margin (pred − gold)", rangemode="tozero"),
            xaxis=_axis(title="", showgrid=False),
            showlegend=False,
        )
    )
    return fig


def main() -> None:
    runs = load_scoreboard_runs()
    baselines = load_baselines()
    margins = load_error_margins()

    _write(chart_exam_top1(runs), "exam_top1")
    _write(chart_hardneg_ablation(runs), "hardneg_k_ablation")
    _write(chart_baselines(baselines), "baselines_compare")
    _write(chart_error_margins(margins), "error_margins")
    print(f"done → {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
