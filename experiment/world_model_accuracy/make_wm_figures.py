#!/usr/bin/env python3
"""World-model accuracy figures (run run_world_model_accuracy.py first).

  fig_wm_accuracy   panel A: per game, the twin's on-log accuracy at acting
                    time (open marker, from committed receipts) vs the FINAL
                    twin's off-log exact-frame agreement with the real
                    engine (filled marker); one hue -- both are the same
                    entity measured at two times on two distributions.
                    panel B: the pooled agreement ladder.

Style mirrors paper/make_figures.py.  Terse in-figure text; captions and
claims live in experiment/README.md.

Run:  uv run python experiment/world_model_accuracy/make_wm_figures.py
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

C_TWIN = "#2077B4"
INK = "#111111"
INK2 = "#4a4a4a"
GRID = "#e2e2e2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "TeX Gyre Heros", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": INK2, "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def savefig(fig, name):
    for ext in ("pdf", "png"):
        p = HERE / f"{name}.{ext}"
        fig.savefig(p, dpi=220 if ext == "png" else None)
        print("wrote", p)
    plt.close(fig)


def main():
    games = [g for g in PG if PG[g]["sweep"].get("off_log_same_level", {}).get("n")]
    off = {g: PG[g]["sweep"]["off_log_same_level"]["exact_rate"] for g in games}
    onl = {g: PG[g]["online"]["model_exact"] / PG[g]["online"]["model_preds"]
           for g in games}
    order = sorted(games, key=lambda g: -off[g])
    sens = set(AGG.get("order_sensitive_games", []))
    y = np.arange(len(order))

    fig, (ax, axb) = plt.subplots(1, 2, figsize=(6.8, 4.6),
                                  gridspec_kw={"width_ratios": [1.9, 1.0]})

    # ---- panel A: per-game dumbbells ------------------------------------
    for i, g in enumerate(order):
        a, b = onl[g], off[g]
        ax.plot([a, b], [i, i], color="#c9c9c9", lw=1.1, zorder=2)
        ax.plot(a, i, "o", ms=5.4, markerfacecolor="white",
                markeredgecolor=C_TWIN, markeredgewidth=1.3, zorder=4)
        ax.plot(b, i, "o", ms=5.8, color=C_TWIN, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([g + (" *" if g in sens else "") for g in order],
                       fontsize=7.0)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Exact-frame rate", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="white",
                   markeredgecolor=C_TWIN, markeredgewidth=1.3, ms=5.4,
                   label="at acting time, actions taken"),
        plt.Line2D([], [], marker="o", ls="", color=C_TWIN, ms=5.8,
                   label="final twin, actions never taken"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.075),
              ncol=2, frameon=False, fontsize=7.2,
              handlelength=1.0, handletextpad=0.4, borderpad=0.2,
              columnspacing=1.4)

    # ---- panel B: pooled agreement ladder -------------------------------
    fid = AGG["replay_fidelity_pooled"]
    pool = AGG["off_log_pooled"]
    rows = [
        ("replay of logged transitions", fid["exact_rate"], fid["n"]),
        ("engine match, taken actions", pool["on_log_same_level"]["exact_rate"],
         pool["on_log_same_level"]["n"]),
        ("engine match, untaken actions", pool["off_log_same_level"]["exact_rate"],
         pool["off_log_same_level"]["n"]),
        ("cell match, untaken actions", pool["off_log_same_level"]["mean_cell"],
         pool["off_log_same_level"]["n"]),
    ]
    yb = np.arange(len(rows))
    vals = [r[1] for r in rows]
    axb.barh(yb, vals, 0.56, color=C_TWIN, zorder=3)
    for i, (label, v, n) in enumerate(rows):
        axb.annotate(f"{v*100:.1f}%", xy=(v - 0.02, i), ha="right",
                     va="center", fontsize=7.6, color="white",
                     fontweight="bold")
        axb.annotate(f"n={n:,}", xy=(0.02, i + 0.38), ha="left", va="center",
                     fontsize=6.0, color=INK2)
    axb.set_yticks(yb)
    axb.set_yticklabels([r[0] for r in rows], fontsize=7.4)
    axb.set_ylim(len(rows) - 0.5, -0.5)
    axb.set_xlim(0, 1.0)
    axb.set_xlabel("Pooled rate", fontsize=8.5)
    axb.tick_params(axis="x", labelsize=7.5)
    axb.tick_params(axis="y", length=0)
    axb.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    axb.set_axisbelow(True)

    fig.tight_layout(w_pad=2.4)
    savefig(fig, "fig_wm_accuracy")


if __name__ == "__main__":
    main()
