#!/usr/bin/env python3
"""The campaign genome: every scored action of all 25 golden runs in one image.

One row per game, actions left to right (normalized within the run). Color says
what each scored action was: a validated plan step whose prediction held (quiet
blue), a deliberate probe (amber), or a plan step whose prediction broke and
returned a repair counterexample (red). Rows sorted by rhae_total descending,
matching the score-map ordering. Recomputed totals asserted against the
campaign facts (10,745 MODEL / 817 PROBE); a mismatch aborts loudly.

Run:  python3 paper/figures/make_fig_actions.py
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir, "golden", "runs", "codex")

C_OK    = "#BBD2F2"   # validated plan step, prediction held (quiet)
C_MISS  = "#D9483B"   # plan step mispredicted -> counterexample
C_PROBE = "#EE8B33"   # deliberate probe
INK, INK2, GRID = "#1A2230", "#4A5568", "#E8EDF2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "TeX Gyre Heros", "DejaVu Sans"],
    "font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

def run_dir(g):
    d = [x for x in glob.glob(os.path.join(ROOT, g, "*")) if os.path.isdir(x)]
    assert len(d) == 1, (g, d)
    return d[0]

games = sorted(os.listdir(ROOT))
assert len(games) == 25
rows, n_model, n_probe = [], 0, 0
for g in games:
    rd = run_dir(g)
    res = json.load(open(os.path.join(rd, "result.json")))
    subs, match = [], {}
    for line in open(os.path.join(rd, "state", "model_receipts.jsonl")):
        r = json.loads(line)
        if r.get("event") == "submitted":
            subs.append(r)
        elif r.get("event") == "observed":
            m = r.get("prediction_match")
            match[int(r["submitted_step"])] = (m is True or m == "True")
    kinds = []
    for r in subs:
        if r["mode"] == "PROBE":
            kinds.append(2); n_probe += 1
        else:
            n_model += 1
            kinds.append(0 if match.get(int(r["step"]), True) else 1)
    rows.append((g, res.get("rhae_total", 0.0), kinds))
assert n_model == 10745 and n_probe == 817, (n_model, n_probe)
n_miss = sum(1 for _, _, ks in rows for k in ks if k == 1)
print("mismatched plan steps:", n_miss)
rows.sort(key=lambda t: -t[1])

fig, ax = plt.subplots(figsize=(3.35, 2.75))
for y, (g, score, kinds) in enumerate(rows):
    n = len(kinds)
    for cls, color, lw in ((0, C_OK, 0.55), (2, C_PROBE, 0.8), (1, C_MISS, 0.8)):
        xs = [(i + 0.5) / n for i, k in enumerate(kinds) if k == cls]
        if xs:
            ax.vlines(xs, y - 0.34, y + 0.34, colors=color, lw=lw, zorder=2 + cls)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([g for g, _, _ in rows], fontsize=5.2, family="monospace")
ax.set_ylim(len(rows) - 0.5, -2.4)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1])
ax.set_xticklabels(["start", "run time", "end"], fontsize=6.8)
ax.tick_params(axis="both", length=0)
handles = [Line2D([], [], color=C_OK, lw=3, label="validated plan step"),
           Line2D([], [], color=C_PROBE, lw=3, label="probe"),
           Line2D([], [], color=C_MISS, lw=3, label="counterexample")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
          ncol=3, frameon=False, fontsize=6.0, handlelength=1.0,
          handletextpad=0.4, columnspacing=0.9)
ax.annotate("mirror rule learned", xy=(0.075, -0.42), xytext=(0.26, -1.55),
            fontsize=5.8, color=INK2, va="center", ha="left",
            arrowprops=dict(arrowstyle="->", color=INK2, lw=0.6,
                            shrinkA=2, shrinkB=1))

fig.savefig(os.path.join(HERE, "fig_actions.pdf"))
fig.savefig(os.path.join(HERE, "fig_actions.png"), dpi=340)
print("rows:", len(rows), "model:", n_model, "probe:", n_probe)
