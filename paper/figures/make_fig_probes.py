#!/usr/bin/env python3
"""Probe anatomy: where TWIN spends its scored probes across a game.

Companion to the Results paragraph "Probes test physics, not the goal." Every
datum is recomputed at runtime from the 25 golden codex runs -- nothing is
hard-coded. For each submitted-action receipt in
    golden/runs/codex/<game>/<run>/state/model_receipts.jsonl
we read its mode (MODEL vs PROBE) and, for probes, whether it verified a
predicted goal (predicted_goal == true). Each receipt is mapped to its level
index by cumulating result.json per-level agent_steps against the receipt step;
truncated games (per-level steps that stop short of total_steps) get one extra
"stuck" level for the remainder. Level index is normalized to a position in
[0, 1] within its own game and binned into 5 equal-width bins; the bars show
probe rate = probes / scored actions in that bin, pooled over all 25 games,
split into dynamics probes (physics) and goal-verification probes.

Design language borrowed from make_opine_style_figs.py (OPINE-World grammar):
TWIN blue for the role in focus, an amber accent for the second series, thin
pale gridlines only, no top/right spines, single-column sizing.

Emits fig_probes.pdf (vector) and fig_probes.png (200-dpi proof) beside this
file, and prints the per-bin values the caption is written from. Recomputed
totals are asserted against the campaign facts (10,745 MODEL / 817 PROBE /
42 goal-verification probes); a mismatch aborts loudly.

Run:  python3 paper/figures/make_fig_probes.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir, "golden", "runs", "codex")
OUT = HERE

# ---------------------------------------------------------------------------
# Colour roles, following make_opine_style_figs.py. Dynamics probes carry the
# TWIN blue (the physics work that is the bulk of every bar); goal-verification
# probes take an amber accent so the thin cap reads against the blue.
# ---------------------------------------------------------------------------
C_DYN = "#3E7DE8"    # dynamics probes  (TWIN blue)
C_GOAL = "#EE8B33"   # goal-verification probes (amber accent slot)
GRID = "#E8EDF2"
INK = "#1A2230"
INK2 = "#4A5568"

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
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NBINS = 5


def _run_dir(game):
    dirs = [d for d in glob.glob(os.path.join(ROOT, game, "*")) if os.path.isdir(d)]
    assert len(dirs) == 1, (game, dirs)
    return dirs[0]


def load():
    """Return (positions, is_probe, is_goal) over every submitted receipt,
    plus the raw MODEL/PROBE/goal totals for the integrity assertion."""
    games = sorted(os.listdir(ROOT))
    assert len(games) == 25, len(games)

    pos, isprobe, isgoal = [], [], []
    n_model = n_probe = n_goal = 0
    for g in games:
        rd = _run_dir(g)
        res = json.load(open(os.path.join(rd, "result.json")))
        # cumulative per-level upper bounds (exclusive) on the scored-step index
        bounds, cum = [], 0
        for pl in res["per_level"]:
            cum += pl["agent_steps"]
            bounds.append(cum)

        def level_of(step):
            for i, b in enumerate(bounds):
                if step < b:
                    return i
            return len(bounds)  # remainder of a truncated game -> one stuck level

        recs = [json.loads(l) for l
                in open(os.path.join(rd, "state", "model_receipts.jsonl"))]
        sub = [r for r in recs if r.get("event") == "submitted"]
        nlev = max(level_of(r["step"]) for r in sub) + 1
        for r in sub:
            li = level_of(r["step"])
            p = r["mode"] == "PROBE"
            gl = p and bool(r.get("predicted_goal"))
            pos.append(li / (nlev - 1) if nlev > 1 else 0.0)
            isprobe.append(p)
            isgoal.append(gl)
            if not p:
                n_model += 1
            else:
                n_probe += 1
                n_goal += gl
    return (np.array(pos), np.array(isprobe), np.array(isgoal),
            n_model, n_probe, n_goal)


def binned(pos, isprobe, isgoal):
    edges = np.linspace(0.0, 1.0, NBINS + 1)
    idx = np.clip(np.digitize(pos, edges[1:-1], right=False), 0, NBINS - 1)
    actions = np.zeros(NBINS, int)
    dyn = np.zeros(NBINS, int)
    goal = np.zeros(NBINS, int)
    for b in range(NBINS):
        sel = idx == b
        actions[b] = sel.sum()
        dyn[b] = (sel & isprobe & ~isgoal).sum()
        goal[b] = (sel & isprobe & isgoal).sum()
    return edges, actions, dyn, goal


def main():
    pos, isprobe, isgoal, n_model, n_probe, n_goal = load()
    # Integrity: recomputation must match the campaign facts, or abort loudly.
    assert (n_model, n_probe, n_goal) == (10745, 817, 42), \
        f"recount {n_model}/{n_probe}/{n_goal} != 10745/817/42"

    edges, actions, dyn, goal = binned(pos, isprobe, isgoal)
    dyn_rate = 100.0 * dyn / actions
    goal_rate = 100.0 * goal / actions
    probe_rate = dyn_rate + goal_rate
    mid = 0.5 * (edges[:-1] + edges[1:])

    # ----------------------------------------------------------------- figure
    x = np.arange(NBINS)
    fig, ax = plt.subplots(figsize=(3.35, 1.82))
    ax.bar(x, dyn_rate, 0.72, color=C_DYN, zorder=3,
           label=f"dynamics ({dyn.sum()})")
    ax.bar(x, goal_rate, 0.72, bottom=dyn_rate, color=C_GOAL, zorder=3,
           label=f"goal ({goal.sum()})")

    # total probe-rate value on top of each bar
    for xi, r in zip(x, probe_rate):
        ax.text(xi, r + 0.35, f"{r:.1f}", ha="center", va="bottom",
                fontsize=6.4, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{m:.1f}" for m in mid], fontsize=7.2)
    ax.set_xlabel("level position within game", fontsize=7.8)
    ax.set_ylabel("probe rate (% of actions)", fontsize=7.8)
    ax.set_ylim(0, 14.6)
    ax.set_yticks([0, 5, 10])
    ax.set_yticklabels(["0", "5", "10"], fontsize=7.2)
    ax.tick_params(axis="both", length=0)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.62, NBINS - 0.38)

    # annotations: lowercase regime labels centered directly above their bars,
    # no arrows -- alignment is the pointer.
    ax.text(0, probe_rate[0] + 1.45, "learning\nthe physics", ha="center",
            va="bottom", fontsize=6.6, color=INK2, linespacing=0.95)
    ax.text(4, probe_rate[4] + 1.45, "hunting\nthe goal", ha="center",
            va="bottom", fontsize=6.6, color=INK2, linespacing=0.95)

    leg = ax.legend(loc="center", frameon=False, fontsize=6.6, ncol=1,
                    handlelength=0.9, handletextpad=0.45, borderpad=0.1,
                    labelspacing=0.35, bbox_to_anchor=(0.5, 0.56))

    pdf = os.path.join(OUT, "fig_probes.pdf")
    png = os.path.join(OUT, "fig_probes.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)

    # ----------------------------------------------------------- caption stats
    print("wrote", pdf, "and", png)
    print(f"\ntotals: MODEL {n_model}  PROBE {n_probe}  "
          f"goal-verification {n_goal}  (base {n_model + n_probe})")
    print(f"overall probe rate {100 * n_probe / (n_model + n_probe):.1f}%; "
          f"goal probes = {100 * n_goal / (n_model + n_probe):.2f}% of actions")
    print("\n=== 5-bin normalized-position probe anatomy ===")
    print("bin  pos-range      actions  probe%  dyn%  goal%  (dyn n / goal n)")
    for b in range(NBINS):
        print(f" {b}  [{edges[b]:.1f},{edges[b + 1]:.1f})     "
              f"{actions[b]:6d}   {probe_rate[b]:5.1f}  {dyn_rate[b]:4.1f}  "
              f"{goal_rate[b]:4.2f}   ({dyn[b]} / {goal[b]})")
    deep = isprobe & (pos >= 0.5)
    print(f"\ndeep-half share of probes (pos>=0.5): "
          f"{100 * deep.sum() / n_probe:.1f}%")


if __name__ == "__main__":
    main()
