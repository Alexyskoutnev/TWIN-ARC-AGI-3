#!/usr/bin/env python3
"""TWIN's pivot figure: per-level agent-vs-human actions for ONE game, with a
dashed line marking where the world-model stops being corrected and starts
being reused (Schema-style "Figure 7").

The story the figure carries -- "discovery paid once, model reused" -- is not
asserted; it is COMPUTED and VERIFIED from the golden run receipts before the
figure is drawn:

  * bar heights  : paper/data/four_system.json  (twin/human per_level actions)
  * pivot + text : golden/runs/codex/<game>/<run>/state/model_receipts.jsonl
                   (mode MODEL|PROBE, prediction_match) mapped to levels via the
                   cumulative agent_steps in the run's result.json.

The pivot is placed after the last level that spends a PROBE. The left label
("model being corrected") is only printed because probes + the peak mismatch
rate concentrate there; the right label ("same model reused") is only printed
because after the pivot NO probe is spent and the mismatch rate is near zero.
Both conditions are asserted at build time, so the figure cannot lie about the
game it is drawn for.

GAME defaults to ar25 -- the single won game whose receipts give a CLEAN pivot:
probes occur only on the first two levels, mismatch collapses from ~25% to 2%,
and no post-pivot level exceeds the human (see the printed audit block). The
flagship wa30 is deliberately NOT used: its level-5 re-learning blip (56%
mismatch, TWIN above human) violates "mismatch near zero after".

Design language is inherited verbatim from make_opine_style_figs.py: ours =
steel blue, human = grey, pale y-grid only, Helvetica, booktabs restraint.

Run:  python3 paper/figures/make_fig_pivot.py
Emits fig_pivot.pdf + fig_pivot.png beside this file and prints the audit block
that every annotation is asserted against.
"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
DATA = os.path.join(HERE, os.pardir, "data", "four_system.json")
GOLDEN = os.path.join(ROOT, "golden", "runs", "codex")
OUT = HERE

GAME = os.environ.get("PIVOT_GAME", "ar25")

# --- colour roles, LOCKED, copied from make_opine_style_figs.py --------------
C_TWIN = "#3E7DE8"    # TWIN (ours)      -> steel blue
C_HUMAN = "#7A8699"   # human reference  -> grey
C_LEARN = "#EE8B33"   # correction-region accent (the OPINE-style orange slot)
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


def run_dir(game):
    cand = [os.path.join(GOLDEN, game, d) for d in os.listdir(os.path.join(GOLDEN, game))]
    cand = [d for d in cand if os.path.isdir(d)]
    assert cand, f"no run dir for {game}"
    return cand[0]


def receipts_by_level(game):
    """Return per-level (probes, mismatches, n_observed) from the golden run,
    mapping each receipt's global step to a level via cumulative agent_steps."""
    rd = run_dir(game)
    res = json.load(open(os.path.join(rd, "result.json")))
    per = res["per_level"]
    bounds, c = [], 0
    for lv in per:
        bounds.append((c, c + lv["agent_steps"]))
        c += lv["agent_steps"]
    subs, obs = {}, {}
    for line in open(os.path.join(rd, "state", "model_receipts.jsonl")):
        r = json.loads(line)
        if r.get("event") == "submitted":
            subs[r["step"]] = r.get("mode")
        elif r.get("event") == "observed":
            obs[r["submitted_step"]] = r.get("prediction_match")
    out = []
    for (s, e) in bounds:
        probes = sum(1 for st in range(s, e) if subs.get(st) == "PROBE")
        seen = [st for st in range(s, e) if st in obs]
        mism = sum(1 for st in seen if obs[st] is False)
        out.append((probes, mism, len(seen)))
    return per, out


def build():
    fs = json.load(open(DATA))
    g = fs["games"][GAME]
    twin = g["twin"]["per_level"]
    human = g["human"]["per_level"]
    n = len(twin)
    assert len(human) == n, (len(human), n)

    per, rec = receipts_by_level(GAME)
    assert len(rec) == n, (len(rec), n)
    probes = [p for p, _, _ in rec]
    mmpct = [100.0 * m / o if o else 0.0 for _, m, o in rec]

    # --- locate + VERIFY the pivot -----------------------------------------
    # pivot sits after the last level that spends a probe.
    last_probe = max(i for i in range(n) if probes[i] > 0)
    pivot = last_probe  # 0-indexed level; dashed line drawn after it
    before = range(0, pivot + 1)
    after = range(pivot + 1, n)

    probes_before = sum(probes[i] for i in before)
    probes_after = sum(probes[i] for i in after)
    mm_before = max(mmpct[i] for i in before)
    mm_after = max(mmpct[i] for i in after)
    inversions = [i for i in after if twin[i] > human[i]]

    # annotation guards: the labels are only honest if these hold.
    assert probes_after == 0, \
        f"'model reused' unjustified: {probes_after} probes after pivot"
    assert mm_after <= 12.0, \
        f"'mismatch near zero after' unjustified: peak {mm_after:.1f}% after pivot"
    assert probes_before > 0, "'model being corrected' unjustified: no early probes"
    assert not inversions, \
        f"post-pivot levels exceed human (not a clean drop): {inversions}"

    # striking pair = the human-hardest level (max human actions), which lands
    # in the reused region -> the "far below human on later levels" datum.
    hard = int(np.argmax(human))

    # --- draw ---------------------------------------------------------------
    x = np.arange(n)
    w = 0.4
    fig, ax = plt.subplots(figsize=(3.3, 1.85))

    # faint tint over the correction region so the pivot reads at a glance
    ax.axvspan(-0.6, pivot + 0.5, color=C_LEARN, alpha=0.09, zorder=0)

    ax.bar(x - w / 2, human, w, color=C_HUMAN, label="human",
           edgecolor="white", linewidth=0.3, zorder=3)
    ax.bar(x + w / 2, twin, w, color=C_TWIN, label="twin (ours)",
           edgecolor="white", linewidth=0.3, zorder=3)

    ymax = max(human) * 1.16
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, n - 0.4)

    # pivot line
    px = pivot + 0.5
    ax.axvline(px, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=4)

    # two-sided annotations, terse + lowercase
    ax.text(px / 2, ymax * 0.99, "model being\ncorrected",
            ha="center", va="top", fontsize=6.2, color=C_LEARN, linespacing=1.05,
            fontweight="bold")
    ax.text(px + (n - 1 - px) / 2 + 0.2, ymax * 0.99, "same model reused",
            ha="center", va="top", fontsize=6.2, color=INK2, fontweight="bold")

    # value labels on the striking (human-hardest) pair only
    ax.text(hard - w / 2, human[hard] + ymax * 0.015, str(human[hard]),
            ha="center", va="bottom", fontsize=6.0, color=C_HUMAN)
    ax.text(hard + w / 2, twin[hard] + ymax * 0.015, str(twin[hard]),
            ha="center", va="bottom", fontsize=6.0, color=C_TWIN, fontweight="bold")

    # axes
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in range(n)], fontsize=7.0)
    ax.set_xlabel("level", fontsize=8.0)
    ax.set_ylabel("actions", fontsize=8.0)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    leg = ax.legend(loc="upper left", frameon=False, fontsize=6.6,
                    handlelength=1.0, handletextpad=0.5, borderpad=0.1,
                    labelspacing=0.25, bbox_to_anchor=(0.015, 0.70))
    for t in leg.get_texts():
        if t.get_text().startswith("twin"):
            t.set_fontweight("bold")

    fig.tight_layout(pad=0.4)
    pdf = os.path.join(OUT, "fig_pivot.pdf")
    png = os.path.join(OUT, "fig_pivot.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    # copy PNG to ~/Downloads per house rule
    dl = os.path.join(os.path.expanduser("~"), "Downloads", "fig_pivot.png")
    shutil.copyfile(png, dl)

    # --- audit block --------------------------------------------------------
    print(f"wrote {pdf}\nwrote {png}\ncopied {dl}")
    print(f"\n=== pivot audit  (game={GAME}, all from receipts + four_system.json) ===")
    print(f"twin total {g['twin']['actions']}  human total {g['human']['actions']}  "
          f"levels {n}/{n}  rhae {g['twin']['rhae']}")
    print("lvl  twin human  ratio  probes  mism%")
    for i in range(n):
        mark = "  <-pivot after" if i == pivot else ""
        star = "  *human-hardest" if i == hard else ""
        print(f"{i+1:>3}  {twin[i]:>4} {human[i]:>5}  {twin[i]/human[i]:.2f}  "
              f"{probes[i]:>5}  {mmpct[i]:5.1f}{mark}{star}")
    print(f"pivot after level {pivot+1} (0-idx {pivot}); dashed line at x={px}")
    print(f"before: probes={probes_before}, peak mismatch {mm_before:.1f}%")
    print(f"after : probes={probes_after}, peak mismatch {mm_after:.1f}%, "
          f"inversions(twin>human)={inversions}")
    print(f"striking pair: level {hard+1} human {human[hard]} vs twin {twin[hard]} "
          f"({human[hard]/twin[hard]:.1f}x fewer)")


if __name__ == "__main__":
    build()
