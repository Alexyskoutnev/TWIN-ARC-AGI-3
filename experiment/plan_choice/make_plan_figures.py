#!/usr/bin/env python3
"""Plan-choice figures + merged results.json.

Run run_plan_recovery.py and run_plan_choice.py first; this script merges
their outputs into plan_choice/results.json (single source for the README)
and renders:

  fig_plan_recovery   panel A: per-game BFS next-action recovery on
                      plan-following (MODEL) vs probing (PROBE) states;
                      panel B: recovery vs position within a level and
                      across a run's levels (aggregate, MODEL states).
  fig_plan_choice     panel A: what happened to the twin's chosen plan when
                      executed in the real engine (valid / invalid) and the
                      realized optimality gap vs the true-engine shortest;
                      panel B: rank agreement between twin-predicted and
                      engine-realized plan quality.

Style mirrors paper/make_figures.py; terse in-figure text.
Run:  uv run python experiment/plan_choice/make_plan_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REC = json.loads((HERE / "results_recovery.json").read_text())
CHO = json.loads((HERE / "results_choice.json").read_text())

C_TWIN = "#2077B4"
C_ALT = "#7f5ab6"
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


def fig_recovery():
    per = REC["per_game"]
    agg = REC["aggregate"]
    games = [g for g, b in per.items()
             if b.get("won") and b.get("summary", {}).get("states")]
    rows = [r for g in games for r in per[g]["rows"] if r["mode"] == "MODEL"
            and r["status"] != "timeout"]

    fig, (ax, axb, axc) = plt.subplots(1, 3, figsize=(7.0, 2.5),
                                       gridspec_kw={"width_ratios": [1, 1.1, 1.15]})

    # -- panel A: finding a plan depends on the horizon -------------------
    wh = agg["model_by_horizon"]["within_horizon_1_8"]
    bh = agg["model_by_horizon"]["beyond_horizon_9plus"]
    xa = np.arange(2)
    vals = [wh["plan_found_rate"], bh["plan_found_rate"]]
    ax.bar(xa, vals, 0.5, color=[C_TWIN, "#b9b9b9"], zorder=3)
    for i, (v, n, c) in enumerate(zip(vals, [wh["n"], bh["n"]],
                                      [C_TWIN, "#b9b9b9"])):
        ax.annotate(f"{v*100:.0f}%", xy=(i, v + 0.03), ha="center",
                    fontsize=8, color=INK)
        inside = v > 0.12 and c == C_TWIN
        ax.annotate(f"n={n}", xy=(i, 0.02 if inside else v + 0.115),
                    ha="center", va="bottom",
                    fontsize=6.4, color="white" if inside else INK2)
    ax.set_xticks(xa)
    ax.set_xticklabels(["goal within\n8 actions", "goal beyond\nhorizon"],
                       fontsize=7.2)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Plan found", fontsize=8.2)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    # -- panel B: when a plan exists, does it match the agent? ------------
    gp = agg["given_plan_model"]
    gpp = agg["given_plan_probe"]
    labels = ["first action\nmatches", "whole plan\nmatches", "probe states\n(contrast)"]
    valsb = [gp["recovery"], gp["full_suffix_match"], gpp["recovery"]]
    colb = [C_TWIN, C_TWIN, "#b9b9b9"]
    xb = np.arange(3)
    axb.bar(xb, valsb, 0.5, color=colb, zorder=3)
    for i, (v, n, c) in enumerate(zip(valsb, [gp["n"], gp["n"], gpp["n"]], colb)):
        axb.annotate(f"{v*100:.0f}%", xy=(i, v + 0.03), ha="center",
                     fontsize=8, color=INK)
        inside = v > 0.12 and c == C_TWIN
        axb.annotate(f"n={n}", xy=(i, 0.02 if inside else v + 0.115),
                     ha="center", va="bottom",
                     fontsize=6.4, color="white" if inside else INK2)
    axb.set_xticks(xb)
    axb.set_xticklabels(labels, fontsize=7.2)
    axb.set_ylim(0, 1.0)
    axb.set_ylabel("Agreement given a plan", fontsize=8.2)
    axb.tick_params(axis="y", labelsize=7.5)
    axb.tick_params(axis="x", length=0)
    axb.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    axb.set_axisbelow(True)

    # -- panel C: evolution (unconditional, horizon effect visible) -------
    def curve(key):
        thirds = [(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0001)]
        out = []
        for lo, hi in thirds:
            sel = [r for r in rows if lo <= r[key] < hi]
            out.append(sum(r["recovered"] for r in sel) / len(sel) if sel else np.nan)
        return out

    xc = np.arange(3)
    w = 0.36
    axc.bar(xc - w / 2, curve("pos_in_level"), w, color=C_TWIN,
            label="within a level", zorder=3)
    axc.bar(xc + w / 2, curve("level_frac"), w, color=C_ALT,
            label="across levels", zorder=3)
    axc.set_xticks(xc)
    axc.set_xticklabels(["early", "mid", "late"], fontsize=7.4)
    axc.set_ylim(0, 1.0)
    axc.set_ylabel("Recovery, all decided states", fontsize=8.2)
    axc.tick_params(axis="y", labelsize=7.5)
    axc.tick_params(axis="x", length=0)
    axc.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    axc.set_axisbelow(True)
    axc.legend(loc="upper left", frameon=False, fontsize=6.8,
               handlelength=1.0, handletextpad=0.4, borderpad=0.15)

    fig.tight_layout(w_pad=1.8)
    savefig(fig, "fig_plan_recovery")


def fig_choice():
    agg = CHO["aggregate"]
    levels = [l for g in CHO["per_game"].values() if isinstance(g, dict)
              for l in g.get("levels", []) if "chosen_valid" in l]
    gaps = [l["gap"] for l in levels if "gap" in l]
    taus = [l["kendall_tau_b"] for l in levels if l.get("kendall_tau_b") is not None]

    fig, (ax, axb) = plt.subplots(1, 2, figsize=(6.8, 2.7),
                                  gridspec_kw={"width_ratios": [1.25, 1.0]})

    # panel A: realized gap histogram (chosen plan vs true-engine shortest)
    n_invalid = sum(1 for l in levels if not l["chosen_valid"])
    cats = ["invalid", "0", "+1", "+2", "≥+3", "n.d."]
    n_nd = sum(1 for l in levels if l["chosen_valid"] and "gap" not in l)
    counts = [n_invalid,
              sum(1 for g in gaps if g <= 0),
              sum(1 for g in gaps if g == 1),
              sum(1 for g in gaps if g == 2),
              sum(1 for g in gaps if g >= 3),
              n_nd]
    colors = ["#b9b9b9", C_TWIN, C_TWIN, C_TWIN, C_TWIN, "#dddddd"]
    xa = np.arange(len(cats))
    ax.bar(xa, counts, 0.6, color=colors, zorder=3)
    for i, c in enumerate(counts):
        if c:
            ax.annotate(str(c), xy=(i, c + max(counts) * 0.02), ha="center",
                        fontsize=7.6, color=INK)
    ax.set_xticks(xa)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel("Levels", fontsize=8.2)
    ax.set_xlabel("Chosen plan: realized cost minus true shortest", fontsize=8.0)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    # panel B: among levels with >= 2 executed candidates, is the twin's
    # chosen plan also the best one in the real engine?
    n_multi = sum(1 for l in levels if "chosen_is_true_best" in l)
    n_best = sum(1 for l in levels if l.get("chosen_is_true_best"))
    xb = np.arange(2)
    axb.bar(xb, [n_best, n_multi - n_best], 0.5,
            color=[C_TWIN, "#b9b9b9"], zorder=3)
    for i, c in enumerate([n_best, n_multi - n_best]):
        axb.annotate(str(c), xy=(i, c + n_multi * 0.02), ha="center",
                     fontsize=7.8, color=INK)
    axb.set_xticks(xb)
    axb.set_xticklabels(["chosen is\nengine best", "a rival plan\nbeat it"],
                        fontsize=7.4)
    axb.set_ylim(0, max(n_best, n_multi - n_best) * 1.3)
    axb.set_ylabel("Levels with rival plans", fontsize=8.2)
    axb.tick_params(axis="y", labelsize=7.5)
    axb.tick_params(axis="x", length=0)
    axb.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    axb.set_axisbelow(True)
    # rank-correlation annotation removed: not used by the paper

    fig.tight_layout(w_pad=2.2)
    savefig(fig, "fig_plan_choice")


def merge_results():
    out = {"recovery": REC, "choice": CHO}
    p = HERE / "results.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", p)


if __name__ == "__main__":
    fig_recovery()
    fig_choice()
    merge_results()
