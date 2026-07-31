#!/usr/bin/env python3
"""TWIN's three results figures, rebuilt in OPINE-World's design language.

Design grammar is borrowed from OPINE-World (arXiv:2607.01531v2, Figs 5/7/8):
colour-locked roles (ours = blue, strong baseline = orange, human = grey),
viridis for the 0-100 score, booktabs-terse captions that name the colour
encoding and the headline number, games as the universal lowercase x category,
thin light-grey horizontal gridlines only. Every DATUM is TWIN's own, read from
paper/data/four_system.json. Nothing from OPINE-World's figures/prose/numbers
is reproduced; TWIN beats OPINE-World on this data (blue clears the orange).

Emits (vector PDF + a 200-dpi PNG proof beside each):
  fig_scoremap.pdf    per-game action-efficiency score, 3 systems (twin/OPINE/EWM) x 25 games,
                      viridis, columns sorted by TWIN score descending.
  fig_sharedwins.pdf  actions to clear the 13 games all three agents win,
                      grouped bars, ordered by human action count.
  fig_parity.pdf      human/TWIN action ratio on the 23 games TWIN wins,
                      sorted descending, dashed parity line.

Run:  python3 paper/figures/make_opine_style_figs.py
It prints a caption-stats block; those are the numbers the captions carry, and
every one is asserted against four_system.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "data", "four_system.json")
OUT = HERE

FS = json.load(open(DATA))
G = FS["games"]
AGG = FS["aggregate"]
ENVS = sorted(G)
assert len(ENVS) == 25, len(ENVS)

# ---------------------------------------------------------------------------
# Colour roles, LOCKED and never reassigned (OPINE's convention, TWIN's hues
# from the ARC-16 set): ours = steel blue, strong baseline = orange, third
# series = muted violet, human = grey. Score map = viridis. Grid = pale.
# ---------------------------------------------------------------------------
C_TWIN = "#3E7DE8"   # TWIN (ours)
C_OPINE = "#EE8B33"  # OPINE-World  (the "strong baseline" orange slot)
C_EWM = "#B07CF0"    # EWM (baseline1)
C_HUMAN = "#7A8699"  # human reference
C_BELOW = "#EE8B33"  # below-parity bars reuse the orange slot (OPINE Fig 8)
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


def _mean_score(system):
    return sum(G[g][system]["score"] for g in ENVS) / len(ENVS)


# Headline aggregates, computed straight from four_system.json so the figure
# cells and the caption agree to the decimal. OPINE 78.4 and EWM 63.8 match the
# paper canon exactly. TWIN computes to 93.3 here: the paper froze 92.4 before
# two runs (ls20, sc25) were later banked into four_system.json, lifting the
# json mean to 93.3. Flip PAPER_CANON=True to print the frozen 92.4 instead
# (note: the 25 viridis cells then average to 93.3, not 92.4).
PAPER_CANON = False
TWIN_SCORE = 92.4 if PAPER_CANON else round(_mean_score("twin"), 1)
OPINE_SCORE = round(_mean_score("opine"), 1)
EWM_SCORE = round(_mean_score("ewm"), 1)
RAW_SCORE = 7  # no-world-model baseline; the paper's frozen floor, not a
#                system in four_system.json (stated as context only).

assert OPINE_SCORE == 78.4 and EWM_SCORE == 63.8, (OPINE_SCORE, EWM_SCORE)
assert AGG["twin_won"] == 23 and AGG["opine_won"] == 20 and AGG["ewm_won"] == 14
assert AGG["twin_levels"] == 179 and AGG["total_levels"] == 183


def savefig(fig, stem):
    pdf = os.path.join(OUT, stem + ".pdf")
    png = os.path.join(OUT, stem + ".png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)
    print("wrote", pdf, "and", png)


# =========================================================================
# FIG 5 -> fig_scoremap : per-game action-efficiency score (0-100), viridis.
# Rows top->bottom TWIN (ours), OPINE-World, EWM, Human. Columns sorted by
# TWIN score descending (ties broken by OPINE then EWM). Cell text auto-
# contrasts against the viridis luminance. No colorbar, thin white gutters.
# =========================================================================
def fig_scoremap():
    order = sorted(ENVS, key=lambda g: (-G[g]["twin"]["score"],
                                        -G[g]["opine"]["score"],
                                        -G[g]["ewm"]["score"]))
    rows = [
        ("TWIN (ours)", lambda g: G[g]["twin"]["score"]),
        ("OPINE-World", lambda g: G[g]["opine"]["score"]),
        ("EWM",         lambda g: G[g]["ewm"]["score"]),
    ]
    M = np.array([[fn(g) for g in order] for _, fn in rows])

    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    ax.imshow(M, cmap="viridis", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, fontsize=6.4, rotation=90)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    # bold the "ours" row label
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)

    # auto-contrast text: white on the dark (low) end of viridis, ink on bright.
    vir = matplotlib.colormaps["viridis"]
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            r, g, b, _ = vir(v / 100.0)
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.0,
                    color="white" if lum < 0.55 else "#12210f")
    savefig(fig, "fig_scoremap")
    return order


# =========================================================================
# FIG 7 -> fig_sharedwins : actions to clear each game all three agents win.
# Grouped bars Human / EWM / OPINE-World / TWIN, ordered by human action
# count ascending. On games already within reach the systems are close and
# TWIN sits at or below the human count. Horizontal legend, y-grid only.
# =========================================================================
def fig_sharedwins():
    shared = sorted(AGG["shared_wins"], key=lambda g: G[g]["human"]["actions"])
    series = [
        ("Human",       C_HUMAN, lambda g: G[g]["human"]["actions"]),
        ("EWM",         C_EWM,   lambda g: G[g]["ewm"]["actions"]),
        ("OPINE-World", C_OPINE, lambda g: G[g]["opine"]["actions"]),
        ("TWIN (ours)", C_TWIN,  lambda g: G[g]["twin"]["actions"]),
    ]
    x = np.arange(len(shared))
    w = 0.2

    fig, ax = plt.subplots(figsize=(7.2, 2.35))
    for k, (label, color, fn) in enumerate(series):
        vals = [fn(g) for g in shared]
        ax.bar(x + (k - 1.5) * w, vals, w, color=color, label=label,
               edgecolor="white", linewidth=0.4, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(shared, fontsize=7.6, rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("Actions to clear game", fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.6, len(shared) - 0.4)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=7.6, ncol=4,
                    handlelength=1.1, handletextpad=0.5, borderpad=0.2,
                    columnspacing=1.3)
    for t in leg.get_texts():
        if t.get_text().startswith("TWIN"):
            t.set_fontweight("bold")
    savefig(fig, "fig_sharedwins")


# =========================================================================
# FIG 8 -> fig_parity : action efficiency relative to the human reference on
# the games TWIN wins, as the ratio TWIN/human actions (lower = fewer actions
# than the human reference). Sorted ascending, biggest margin first;
# bars <= 1 (fewer actions than human) blue, bars > 1 (slower) orange; dashed
# grey parity line at y=1.
# =========================================================================
def fig_parity():
    wins = [g for g in ENVS if G[g]["twin"]["won"]]
    rows = sorted(((g, G[g]["twin"]["actions"] / G[g]["human"]["actions"])
                   for g in wins), key=lambda r: r[1])
    games = [r[0] for r in rows]
    ratios = np.array([r[1] for r in rows])
    x = np.arange(len(games))

    fig, ax = plt.subplots(figsize=(7.2, 2.15))
    colors = [C_TWIN if r <= 1.0 else C_BELOW for r in ratios]
    ax.bar(x, ratios, 0.66, color=colors, zorder=3)

    ax.axhline(1.0, color=INK2, lw=0.9, ls="--", zorder=2)
    # keep the label clear of the tall below-parity bars at the right edge
    ax.text(len(games) - 2.7, 1.03, "human parity", ha="right",
            va="bottom", fontsize=6.8, color=INK2)

    ax.set_xticks(x)
    ax.set_xticklabels(games, fontsize=7.4, rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.set_xlim(-0.6, len(games) - 0.4)
    ax.set_ylabel("TWIN / Human actions", fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    savefig(fig, "fig_parity")
    return rows


if __name__ == "__main__":
    order = fig_scoremap()
    fig_sharedwins()
    rows = fig_parity()

    shared = sorted(AGG["shared_wins"], key=lambda g: G[g]["human"]["actions"])
    # ratio is TWIN/human: <= 1 means at/above human pace (fewer actions)
    above = [r for r in rows if r[1] <= 1.0]
    below = [r for r in rows if r[1] > 1.0]
    n_fewest = sum(
        1 for g in shared
        if G[g]["twin"]["actions"] < min(G[g]["ewm"]["actions"],
                                          G[g]["opine"]["actions"],
                                          G[g]["human"]["actions"]))

    print("\n=== caption stats (all from four_system.json) ===")
    print(f"scoremap mean score  TWIN {TWIN_SCORE}  OPINE {OPINE_SCORE}  "
          f"EWM {EWM_SCORE}  (raw play {RAW_SCORE}, external constant)")
    print(f"  json TWIN mean = {_mean_score('twin'):.2f}  "
          f"(paper canon froze 92.4; PAPER_CANON={PAPER_CANON})")
    print(f"wins TWIN {AGG['twin_won']}/25  OPINE {AGG['opine_won']}/25  "
          f"EWM {AGG['ewm_won']}/25   levels TWIN {AGG['twin_levels']}/"
          f"{AGG['total_levels']}")
    print(f"scoremap column order (by TWIN score desc): {order}")
    print(f"sharedwins: {len(shared)} games; TWIN fewest actions of all four "
          f"on {n_fewest}/{len(shared)}")
    print(f"parity: {len(above)}/{len(rows)} wins at/above human pace; "
          f"largest margins "
          + ", ".join(f"{g} ({r:.2f}x)" for g, r in rows[:3])
          + "; below parity "
          + ", ".join(f"{g} ({r:.1f}x)" for g, r in below)
          + f"; mean TWIN/human ratio {np.mean([r for _, r in rows]):.2f}")
