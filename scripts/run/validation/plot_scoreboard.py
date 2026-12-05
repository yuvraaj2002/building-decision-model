#!/usr/bin/env python3
"""Generate premium editorial evaluation charts for the README scoreboard.

Matches the banner aesthetic: warm paper ground, charcoal monochrome,
serif titles, quiet hierarchy. Reads results/ when present, falls back
to frozen README numbers, writes PNG (+ SVG) into assets/eval/.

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

# Banner-aligned editorial palette (no teal / blue / orange / purple)
C = {
    "paper": "#f3f1ec",
    "panel": "#ebe8e1",
    "ink": "#1c1b19",
    "soft": "#6e6a63",
    "mute": "#9a958c",
    "rule": "#d4d0c8",
    "grid": "#e4e0d8",
    "champ": "#1c1b19",
    "ours": "#3f3c38",
    "external": "#7a756c",
    "weak": "#b5aea3",
    "delta": "#8a4a3d",
    "miss": "#6b4a42",
}

SERIF = "Didot, Bodoni 72, Baskerville, Georgia, serif"
SANS = "Avenir Next, Helvetica Neue, Helvetica, Arial, sans-serif"


def _layout(**overrides) -> dict:
    layout = dict(
        paper_bgcolor=C["paper"],
        plot_bgcolor=C["paper"],
        font=dict(family=SANS, size=13, color=C["ink"]),
        title_font=dict(family=SERIF, size=22, color=C["ink"]),
        margin=dict(l=64, r=36, t=72, b=56),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=12, color=C["soft"]),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    layout.update(overrides)
    return layout


def _axis(**kwargs):
    base = dict(
        showgrid=True,
        gridcolor=C["grid"],
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor=C["rule"],
        linewidth=1,
        ticks="outside",
        tickcolor=C["rule"],
        tickfont=dict(size=11, color=C["soft"], family=SANS),
        title_font=dict(size=12, color=C["soft"], family=SANS),
        automargin=True,
    )
    base.update(kwargs)
    return base


def _write(fig: go.Figure, stem: str) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ext, scale in (("png", 2), ("svg", 1)):
        path = OUT_DIR / f"{stem}.{ext}"
        fig.write_image(str(path), width=1100, height=560, scale=scale)
        paths.append(path)
        print(f"wrote {path.relative_to(ROOT)}")
    return paths


def load_scoreboard_runs() -> list[dict]:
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
    """Headline external comparison only (internals live on exam_top1)."""
    path = ROOT / "results" / "baselines" / "results.json"
    wanted = {
        "soft-neg": ("Soft-neg (ours)", "champ"),
        "opendecider-nano": ("OpenDecider-nano", "external"),
        "bev-decider-0.4B": ("bev-decider-0.4B", "external"),
        "frozen": ("Frozen Qwen3-0.6B", "weak"),
    }
    if path.exists():
        payload = json.loads(path.read_text())
        by_id = {r["id"]: r for r in payload["results"] if not r.get("skipped")}
        rows = []
        for rid, (label, kind) in wanted.items():
            r = by_id.get(rid)
            if not r:
                continue
            rows.append(
                {
                    "id": rid,
                    "label": label,
                    "exam": float(r["exam_acc"]),
                    "correct": int(r["correct"]),
                    "n": int(r["n"]),
                    "kind": kind,
                }
            )
        rows.append({"id": "chance", "label": "Random chance", "exam": 0.247, "correct": 0, "n": 200, "kind": "chance"})
        return rows

    return [
        {"id": "soft-neg", "label": "Soft-neg (ours)", "exam": 0.960, "correct": 192, "n": 200, "kind": "champ"},
        {"id": "opendecider-nano", "label": "OpenDecider-nano", "exam": 0.850, "correct": 170, "n": 200, "kind": "external"},
        {"id": "bev-decider-0.4B", "label": "bev-decider-0.4B", "exam": 0.815, "correct": 163, "n": 200, "kind": "external"},
        {"id": "frozen", "label": "Frozen Qwen3-0.6B", "exam": 0.370, "correct": 74, "n": 200, "kind": "weak"},
        {"id": "chance", "label": "Random chance", "exam": 0.247, "correct": 0, "n": 200, "kind": "chance"},
    ]


def load_error_margins() -> list[float]:
    path = ROOT / "results" / "error_analysis_softneg_exam.json"
    if not path.exists():
        return [0.06, 0.0146, 0.152, 0.2151, 0.0723, 0.3593, 0.1666, 0.2208]
    rows = json.loads(path.read_text())
    return [float(r["margin_pred_minus_gold"]) for r in rows]


def chart_baselines(rows: list[dict]) -> go.Figure:
    """Ranked race track: soft-neg first, deltas vs champ for others."""
    soft = next(r for r in rows if r["kind"] == "champ")
    rows = sorted(rows, key=lambda r: r["exam"], reverse=True)
    labels = [r["label"] for r in rows]
    values = [r["exam"] for r in rows]
    colors = {
        "champ": C["champ"],
        "external": C["external"],
        "weak": C["weak"],
        "chance": C["mute"],
    }
    bar_colors = [colors.get(r["kind"], C["external"]) for r in rows]

    texts = []
    for r in rows:
        if r["kind"] == "champ":
            texts.append(f"{r['exam']:.1%}  ·  {r['correct']}/{r['n']}  ·  champ")
        elif r["id"] == "chance":
            texts.append(f"{r['exam']:.1%}  ·  chance")
        else:
            d = (r["exam"] - soft["exam"]) * 100
            texts.append(f"{r['exam']:.1%}  ·  {r['correct']}/{r['n']}  ·  {d:+.1f} pp")

    fig = go.Figure(
        go.Bar(
            y=labels[::-1],
            x=values[::-1],
            orientation="h",
            marker=dict(color=bar_colors[::-1], line=dict(width=0)),
            text=texts[::-1],
            textposition="outside",
            textfont=dict(size=12, color=C["ink"], family=SANS),
            cliponaxis=False,
            width=0.55,
            hovertemplate="%{y}<br>exam=%{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=soft["exam"], line=dict(color=C["ink"], width=1, dash="dot"))
    fig.add_annotation(
        x=soft["exam"],
        y=1.08,
        yref="paper",
        text="champ",
        showarrow=False,
        font=dict(size=11, color=C["soft"], family=SANS),
        xanchor="center",
    )
    fig.update_layout(
        **_layout(
            title=dict(
                text="External baselines · same 200-row exam",
                x=0.01,
                xanchor="left",
                font=dict(family=SERIF, size=22, color=C["ink"]),
            ),
            xaxis=_axis(title="Exam top-1", range=[0, 1.28], tickformat=".0%", showgrid=True),
            yaxis=_axis(title="", showgrid=False, showline=False, ticks="", tickfont=dict(size=13, color=C["ink"])),
            showlegend=False,
            margin=dict(l=180, r=200, t=72, b=56),
        )
    )
    return fig


def chart_exam_top1(runs: list[dict]) -> go.Figure:
    """Slim lollipop leaderboard with champion emphasis."""
    order = sorted(runs, key=lambda r: r["exam"])
    labels = [r["run"] for r in order]
    values = [r["exam"] for r in order]
    soft = next(r for r in runs if r["kind"] == "champ")

    stem_colors = []
    for r in order:
        if r["kind"] == "champ":
            stem_colors.append(C["champ"])
        elif r["kind"] == "hardneg":
            stem_colors.append(C["ours"])
        elif r["kind"] == "frozen":
            stem_colors.append(C["weak"])
        else:
            stem_colors.append(C["mute"])

    fig = go.Figure()
    for label, value, color in zip(labels, values, stem_colors):
        fig.add_trace(
            go.Scatter(
                x=[0, value],
                y=[label, label],
                mode="lines",
                line=dict(color=color, width=2 if color == C["champ"] else 1.4),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=values,
            y=labels,
            mode="markers+text",
            marker=dict(
                size=[14 if c == C["champ"] else 10 for c in stem_colors],
                color=stem_colors,
                line=dict(width=0),
            ),
            text=[f"{v:.1%}" for v in values],
            textposition="middle right",
            textfont=dict(size=12, color=C["ink"], family=SANS),
            cliponaxis=False,
            showlegend=False,
            hovertemplate="%{y}<br>exam=%{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=soft["exam"], line=dict(color=C["ink"], width=1, dash="dot"))
    fig.add_annotation(
        x=soft["exam"],
        y=1.06,
        yref="paper",
        text=f"champ {soft['exam']:.3f}",
        showarrow=False,
        font=dict(size=11, color=C["soft"], family=SANS),
        xanchor="left",
        xshift=4,
    )
    fig.update_layout(
        **_layout(
            title=dict(
                text="Exam top-1 · Support & intent routing (n=200)",
                x=0.01,
                xanchor="left",
                font=dict(family=SERIF, size=22, color=C["ink"]),
            ),
            xaxis=_axis(title="Exam top-1 accuracy", range=[0, 1.12], tickformat=".0%"),
            yaxis=_axis(title="", showgrid=False, showline=False, ticks="", tickfont=dict(size=13, color=C["ink"])),
            showlegend=False,
            margin=dict(l=150, r=72, t=72, b=56),
        )
    )
    return fig


def chart_hardneg_ablation(runs: list[dict]) -> go.Figure:
    soft = next(r for r in runs if r["kind"] == "champ")
    hard = sorted([r for r in runs if r["kind"] == "hardneg"], key=lambda r: r["k"])
    ks = [r["k"] for r in hard]
    exam = [r["exam"] for r in hard]
    val = [r["val"] for r in hard]
    delta = [r["exam"] - soft["exam"] for r in hard]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        subplot_titles=("Exam vs val by k", "Δ exam vs soft-neg"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=exam,
            mode="lines+markers",
            name="Exam top-1",
            line=dict(color=C["ink"], width=2.2),
            marker=dict(size=10, color=C["ink"], symbol="circle"),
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
            line=dict(color=C["mute"], width=1.8, dash="dash"),
            marker=dict(size=9, color=C["mute"], symbol="diamond-open", line=dict(width=1.5, color=C["mute"])),
            hovertemplate="k=%{x}<br>val=%{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=soft["exam"], line=dict(color=C["ink"], width=1, dash="dot"), row=1, col=1)
    fig.add_annotation(
        x=ks[0],
        y=soft["exam"],
        text="soft-neg exam",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font=dict(size=11, color=C["soft"], family=SANS),
        xref="x",
        yref="y",
        xshift=6,
        yshift=3,
    )

    fig.add_trace(
        go.Bar(
            x=[f"k={k}" for k in ks],
            y=delta,
            marker=dict(color=C["delta"], line=dict(width=0)),
            text=[f"{d:+.1%}" for d in delta],
            textposition="outside",
            textfont=dict(size=12, color=C["ink"], family=SANS),
            cliponaxis=False,
            showlegend=False,
            width=0.5,
            hovertemplate="%{x}<br>Δ=%{y:+.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0, line=dict(color=C["mute"], width=1), row=1, col=2)

    fig.update_layout(
        **_layout(
            title=dict(
                text="Hard-neg k ablation · no k beats soft-neg on exam",
                x=0.01,
                xanchor="left",
                font=dict(family=SERIF, size=22, color=C["ink"]),
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=0.98,
                xanchor="right",
                x=0.58,
                bgcolor="rgba(243,241,236,0.85)",
                borderwidth=0,
                font=dict(size=11, color=C["soft"]),
            ),
            margin=dict(l=64, r=36, t=72, b=52),
        )
    )
    fig.update_annotations(font=dict(family=SANS, size=13, color=C["soft"]))
    fig.update_xaxes(
        _axis(title="k (hard negatives)", tickmode="array", tickvals=ks, showgrid=False),
        row=1,
        col=1,
    )
    fig.update_yaxes(_axis(title="Accuracy", tickformat=".1%", range=[0.925, 0.968]), row=1, col=1)
    fig.update_xaxes(_axis(title="", showgrid=False), row=1, col=2)
    fig.update_yaxes(
        _axis(title="Δ exam", tickformat="+.1%", range=[min(delta) - 0.006, 0.003]),
        row=1,
        col=2,
    )
    return fig


def chart_error_margins(margins: list[float]) -> go.Figure:
    """Sorted lollipops — quieter than fat red bars."""
    indexed = sorted(enumerate(margins, start=1), key=lambda t: t[1])
    labels = [f"miss {i}" for i, _ in indexed]
    values = [m for _, m in indexed]
    mean_m = sum(margins) / len(margins)

    fig = go.Figure()
    for label, value in zip(labels, values):
        fig.add_trace(
            go.Scatter(
                x=[label, label],
                y=[0, value],
                mode="lines",
                line=dict(color=C["miss"], width=1.6),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=values,
            mode="markers+text",
            marker=dict(size=11, color=C["miss"], line=dict(width=0)),
            text=[f"{m:.3f}" for m in values],
            textposition="top center",
            textfont=dict(size=11, color=C["ink"], family=SANS),
            cliponaxis=False,
            showlegend=False,
            hovertemplate="%{x}<br>pred−gold=%{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(y=mean_m, line=dict(color=C["soft"], width=1.2, dash="dash"))
    fig.add_annotation(
        x=1.0,
        xref="paper",
        y=mean_m,
        text=f"mean {mean_m:.3f}",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        yshift=4,
        font=dict(size=11, color=C["soft"], family=SANS),
    )
    fig.update_layout(
        **_layout(
            title=dict(
                text=f"Soft-neg exam misses · pred−gold margin (n={len(margins)})",
                x=0.01,
                xanchor="left",
                font=dict(family=SERIF, size=22, color=C["ink"]),
            ),
            yaxis=_axis(title="Margin (pred − gold)", rangemode="tozero", range=[0, max(values) * 1.18]),
            xaxis=_axis(title="Sorted by margin ↑", showgrid=False, tickfont=dict(size=12, color=C["soft"])),
            showlegend=False,
            margin=dict(l=64, r=36, t=72, b=64),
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
