#!/usr/bin/env python3
"""Compute figures (run experiment/compute/run_compute.py first).

  fig_compute_pareto   flagship: benchmark score vs tokens, one big marker
                       per system at (mean tokens/game, mean score), the
                       25-game cloud behind it, thin TWIN-EWM connectors
                       showing per-game dominance
  fig_tokens_pergame   per-game token bars, three systems, log scale
  fig_intensity        tokens per scored action + wall clock

Style mirrors paper/make_figures.py (vector PDF + PNG, editable fonts).
Palette (CVD-validated with the dataviz six-checks validator, light mode):
TWIN #2077B4 / EWM #e2a029 / ablation #7f5ab6.  In-figure text stays terse;
captions live in experiment/README.md.

Run:  uv run python experiment/compute/make_compute_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
PG = R["per_game"]
AGG = R["aggregate"]
GAMES = sorted(PG)

C_TWIN = "#2077B4"
C_EWM = "#e2a029"
C_PLAIN = "#7f5ab6"
INK = "#111111"
INK2 = "#4a4a4a"
GRID = "#e2e2e2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "TeX Gyre Heros", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def savefig(fig, name):
    for ext in ("pdf", "png"):
        p = HERE / f"{name}.{ext}"
        fig.savefig(p, dpi=220 if ext == "png" else None)
        print("wrote", p)
    plt.close(fig)


# =========================================================================
# FLAGSHIP -- score vs tokens
# =========================================================================
def fig_pareto():
    fig, ax = plt.subplots(figsize=(6.8, 3.6))

    sys_specs = [
        ("TWIN", C_TWIN, "twin_tokens", "twin_score",
         AGG["twin"]["total_tokens"], AGG["twin"]["mean_score"]),
        ("EWM", C_EWM, "ewm_tokens", "ewm_score",
         AGG["ewm"]["total_tokens"], AGG["ewm"]["mean_score"]),
        ("ablation", C_PLAIN, "plain_tokens", "plain_score",
         AGG["plain"]["total_tokens"], AGG["plain"]["mean_score_rescored"]),
    ]

    for label, color, tk, sk, tot, mean in sys_specs:
        xs = [PG[g][tk] for g in GAMES]
        ys = [PG[g][sk] for g in GAMES]
        ax.scatter(xs, ys, s=17, color=color, alpha=0.55, lw=0, zorder=3)
        mx = tot / len(GAMES)
        ax.scatter([mx], [mean], s=150, color=color, zorder=5,
                   edgecolor="white", linewidth=1.6)
        ha = "right" if label == "ablation" else "left"
        dx = 0.82 if label == "ablation" else 1.22
        ax.annotate(f"{label}  {mean:.1f}",
                    xy=(mx * dx, mean + (1.5 if label != "ablation" else -0.5)),
                    ha=ha, va="bottom", fontsize=10, fontweight="bold",
                    color=INK)
        tot_txt = f"{tot/1e9:.1f}B" if tot >= 1e10 else f"{tot/1e9:.2f}B"
        ax.annotate(f"{tot_txt} tokens total",
                    xy=(mx * dx, mean - 0.8), ha=ha, va="top",
                    fontsize=7.6, color=INK2)

    ax.set_xscale("log")
    ax.set_xlim(3e6, 4e9)
    ax.set_ylim(-4, 108)
    ax.set_xlabel("Tokens per game (log scale); large marker at the campaign mean",
                  fontsize=8.5)
    ax.set_ylabel("Benchmark score", fontsize=8.5)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=7.5)

    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6, label=l)
               for l, c, *_ in sys_specs]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=7.4,
              handlelength=1.2, handletextpad=0.5, borderpad=0.2)
    savefig(fig, "fig_compute_pareto")


# =========================================================================
# per-game token bars, log scale
# =========================================================================
def fig_tokens_pergame():
    order = sorted(GAMES, key=lambda g: PG[g]["twin_tokens"])
    y = np.arange(len(order))
    h = 0.26

    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    series = [("TWIN", C_TWIN, "twin_tokens", -h),
              ("ablation", C_PLAIN, "plain_tokens", 0.0),
              ("EWM", C_EWM, "ewm_tokens", h)]
    for label, color, key, off in series:
        vals = [PG[g][key] for g in order]
        ax.barh(y + off, vals, h * 0.92, color=color, label=label, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=7.2)
    ax.set_xscale("log")
    ax.set_xlim(1e6, 4e9)
    ax.set_xlabel("Tokens (log scale)", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.legend(loc="upper right", frameon=False, fontsize=7.6,
              handlelength=1.1, handletextpad=0.5)
    # direct label the one game where TWIN spends more than EWM
    exc = AGG["ratios"]["game_twin_more_tokens_than_ewm"]
    for g in exc:
        yi = order.index(g)
        ax.annotate("only game above EWM", xy=(PG[g]["twin_tokens"], yi - h),
                    xytext=(PG[g]["twin_tokens"] * 1.6, yi - 1.15),
                    fontsize=6.6, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    savefig(fig, "fig_tokens_pergame")


# =========================================================================
# intensity: tokens per scored action + wall clock
# =========================================================================
def fig_intensity():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7),
                                   gridspec_kw={"width_ratios": [1, 1.35]})

    # -- tokens per scored action -------------------------------------
    specs = [("TWIN", C_TWIN, "twin"), ("ablation", C_PLAIN, "plain"),
             ("EWM", C_EWM, "ewm")]
    x = np.arange(3)
    for i, (label, color, key) in enumerate(specs):
        v = AGG[key]["tokens_per_action"]
        ax1.bar(i, v, 0.55, color=color, zorder=3)
        ax1.annotate(f"{v/1000:.0f}k", xy=(i, v * 1.12), ha="center",
                     fontsize=8, color=INK)
        per = [PG[g][f"{key}_tokens"] / PG[g][f"{key}_actions"] for g in GAMES]
        ax1.scatter(np.full(len(per), i + 0.36), per, s=7, color=color,
                    alpha=0.45, lw=0, zorder=4)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in specs], fontsize=8)
    ax1.set_ylabel("Tokens per scored action", fontsize=8.5)
    ax1.tick_params(axis="y", labelsize=7.5)
    ax1.tick_params(axis="x", length=0)
    ax1.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax1.set_axisbelow(True)

    # -- wall clock per game, TWIN vs ablation ------------------------
    order = sorted(GAMES, key=lambda g: PG[g]["twin_wall_h"])
    xw = np.arange(len(order))
    tw = [PG[g]["twin_wall_h"] for g in order]
    pl = [PG[g]["plain_wall_h"] for g in order]
    ax2.bar(xw - 0.19, tw, 0.36, color=C_TWIN, label="TWIN", zorder=3)
    ax2.bar([i for i, v in zip(xw + 0.19, pl) if v is not None],
            [v for v in pl if v is not None],
            0.36, color=C_PLAIN, label="ablation", zorder=3)
    ax2.set_xticks(xw)
    ax2.set_xticklabels(order, fontsize=5.6, rotation=90)
    ax2.set_ylabel("Wall hours", fontsize=8.5)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.tick_params(axis="x", length=0)
    ax2.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.4,
               handlelength=1.1, handletextpad=0.5)

    fig.tight_layout(w_pad=2.0)
    savefig(fig, "fig_intensity")


if __name__ == "__main__":
    fig_pareto()
    fig_tokens_pergame()
    fig_intensity()
