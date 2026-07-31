#!/usr/bin/env python3
"""Supplement control-flow figures for the TWIN paper.

Four flowcharts at the fidelity of the loop-v4 reference diagram, one per core
component, sharing the paper's design tokens (make_fig_loop_v4.py):

    fig_flow_overview.pdf   the full control flow (Algorithm 1 with all loops)
    fig_flow_validate.pdf   Validate + Repair (the model wall)
    fig_flow_plan.pdf       Plan + ExecuteChecked (the only paid path)
    fig_flow_goal.pdf       Goal discovery (the goal wall, with consistency gate)

Node grammar: white rounded cards, 2.2px colored border keyed by actor —
harness/free (blue), LLM/free (violet), wall/decision (amber), scored (red),
consistency gate (green). Arrows: gray SVG polylines with white-backed labels.

Output: figures/fig_flow_*.html / .pdf (vector, Chrome print-to-pdf) / .png
Run:    python3 paper/figures/make_supp_flow_figs.py [--no-render]
"""
from __future__ import annotations
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# --------------------------------------------------------------------------- tokens
INK, SUB, FAINT = "#1e2732", "#5c6875", "#93a0ad"
ARROW = "#6f7b88"
PANEL = "#f5f8fb"
BORDER = "#d5dce4"
KIND = {  # accent, tint (card background)
    "harness": ("#2f6fe0", "#ffffff"),
    "harness_t": ("#2f6fe0", "#eef4fe"),
    "llm": ("#6b52c0", "#ffffff"),
    "llm_t": ("#6b52c0", "#f3effc"),
    "wall": ("#cf7a24", "#ffffff"),
    "wall_t": ("#cf7a24", "#fdf6ec"),
    "scored": ("#d1453b", "#ffffff"),
    "scored_t": ("#d1453b", "#fdeeec"),
    "gate": ("#159169", "#e9f6f0"),
    "start": (INK, "#ffffff"),
    "good": ("#159169", "#ffffff"),
}

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Fig:
    """One flowchart: absolutely positioned cards + an SVG arrow layer."""

    def __init__(self, name, w, h):
        self.name, self.W, self.H = name, w, h
        self.cards = {}          # id -> (x, y, w, h)
        self.parts = []
        self.svg = []
        self.markers = {}

    # ---------------------------------------------------------------- cards
    def card(self, cid, x, y, w, h, kind, title, sub="", *, dash=False,
             title_size=25, sub_size=17.5, tcol=None):
        self.cards[cid] = (x, y, w, h)
        ac, bg = KIND[kind]
        bstyle = "dashed" if dash else "solid"
        subh = (f'<div class="csub" style="font-size:{sub_size}px">{sub}</div>'
                if sub else "")
        if tcol is None:
            tcol = ac if kind in ("gate", "scored", "scored_t", "good") else INK
        self.parts.append(
            f'<div class="node" style="left:{x}px;top:{y}px;width:{w}px;'
            f'height:{h}px;border:2.4px {bstyle} {ac};background:{bg}">'
            f'<div class="cti" style="color:{tcol};'
            f'font-size:{title_size}px">{title}</div>{subh}</div>')

    # ---------------------------------------------------------------- arrows
    def _marker(self, color):
        if color not in self.markers:
            mid = f"m{len(self.markers)}"
            self.markers[color] = mid
            self.svg.append(
                f'<marker id="{mid}" markerWidth="10" markerHeight="10" '
                f'refX="6.6" refY="4.4" orient="auto" markerUnits="userSpaceOnUse">'
                f'<path d="M0 0 L9 4.4 L0 8.8 Z" fill="{color}"/></marker>')
        return self.markers[color]

    def anchor(self, cid, side, off=0.5):
        x, y, w, h = self.cards[cid]
        return {"r": (x + w, y + h * off), "l": (x, y + h * off),
                "t": (x + w * off, y), "b": (x + w * off, y + h)}[side]

    def edge(self, pts, color=ARROW, w=2.8, dash=None, label=None, lp=None,
             lcol=None, lsize=17, arrow=True):
        m = self._marker(color)
        d = f'stroke-dasharray="{dash}"' if dash else ""
        pp = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        me = f'marker-end="url(#{m})"' if arrow else ""
        self.svg.append(
            f'<polyline points="{pp}" fill="none" stroke="{color}" '
            f'stroke-width="{w}" {d} {me} stroke-linecap="round" '
            f'stroke-linejoin="round"/>')
        if label:
            lx, ly = lp if lp else ((pts[0][0] + pts[-1][0]) / 2,
                                    (pts[0][1] + pts[-1][1]) / 2)
            self.lbl(lx, ly, label, lcol or color, lsize)

    def lbl(self, x, y, text, color, size=17, weight=650):
        self.svg.append(
            f'<rect x="{x - len(text) * size * 0.285 - 7:.1f}" '
            f'y="{y - size * 0.82:.1f}" '
            f'width="{len(text) * size * 0.57 + 14:.1f}" '
            f'height="{size * 1.6:.1f}" rx="7" fill="{PANEL}"/>')
        self.svg.append(
            f'<text x="{x:.1f}" y="{y + size * 0.34:.1f}" text-anchor="middle" '
            f'font-family="Helvetica,Arial" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{esc(text)}</text>')

    # ---------------------------------------------------------------- legend
    def legend(self, x, y, items, cols=2, cell_w=290, cell_h=42):
        for i, (kind, dash, text) in enumerate(items):
            ac, bg = KIND[kind]
            cx = x + (i % cols) * cell_w
            cy = y + (i // cols) * cell_h
            bstyle = "dashed" if dash else "solid"
            self.parts.append(
                f'<div class="lgsw" style="left:{cx}px;top:{cy}px;'
                f'border:2.2px {bstyle} {ac};background:'
                f'{bg if bg != "#ffffff" else "#fff"}"></div>')
            self.parts.append(
                f'<div class="lgtx" style="left:{cx + 42}px;top:{cy + 1}px">'
                f'{esc(text)}</div>')

    # ---------------------------------------------------------------- output
    def html(self):
        style = f'''
* {{ margin:0; padding:0; box-sizing:border-box; }}
html,body {{ width:{self.W}px; height:{self.H}px; background:#ffffff; }}
body {{ font-family:Helvetica,Arial,"Helvetica Neue",sans-serif; color:{INK};
        position:relative; -webkit-font-smoothing:antialiased; }}
@page {{ size: {self.W}px {self.H}px; margin: 0; }}
.panel {{ position:absolute; left:14px; top:14px; width:{self.W - 28}px;
          height:{self.H - 28}px; background:{PANEL}; border-radius:22px; }}
.node {{ position:absolute; border-radius:14px; z-index:3; display:flex;
         flex-direction:column; align-items:center; justify-content:center;
         text-align:center; padding:10px 16px; gap:6px;
         box-shadow:0 2px 9px rgba(20,30,45,.05); }}
.cti {{ font-weight:800; letter-spacing:-.2px; line-height:1.15; }}
.csub {{ color:{SUB}; font-weight:500; line-height:1.3; }}
.csub .mono {{ font-family:"SF Mono",Menlo,Consolas,monospace; font-size:.92em; }}
.csub .mathd {{ font-family:"Times New Roman",Georgia,serif; font-style:italic;
                font-weight:700; }}
.cti .mathd {{ font-family:"Times New Roman",Georgia,serif; font-style:italic; }}
.arrows {{ position:absolute; left:0; top:0; z-index:2; pointer-events:none; }}
.lgsw {{ position:absolute; width:30px; height:26px; border-radius:8px; z-index:3; }}
.lgtx {{ position:absolute; font-size:16.5px; font-weight:600; color:{SUB};
         z-index:3; line-height:26px; }}
'''
        return (f'<!doctype html><html><head><meta charset="utf-8">'
                f'<style>{style}</style></head><body>'
                f'<div class="panel"></div>{"".join(self.parts)}'
                f'<svg class="arrows" viewBox="0 0 {self.W} {self.H}" '
                f'width="{self.W}" height="{self.H}">{"".join(self.svg)}</svg>'
                f'</body></html>')

    def write(self, render=True):
        hp = os.path.join(HERE, f"{self.name}.html")
        with open(hp, "w") as f:
            f.write(self.html())
        print("wrote", hp)
        if render:
            pdf = os.path.join(HERE, f"{self.name}.pdf")
            png = os.path.join(HERE, f"{self.name}.png")
            subprocess.run(
                [CHROME, "--headless", "--disable-gpu",
                 f"--print-to-pdf={pdf}", "--no-pdf-header-footer",
                 f"file://{hp}"], check=True, capture_output=True)
            subprocess.run(
                [CHROME, "--headless", "--disable-gpu", "--hide-scrollbars",
                 f"--screenshot={png}",
                 f"--window-size={self.W},{self.H}",
                 "--force-device-scale-factor=2", f"file://{hp}"],
                check=True, capture_output=True)
            print("wrote", pdf, "and", png)


RHAT = '<span class="mathd">R&#770;</span>'
DSET = '<span class="mathd">D</span>'
GREEN = KIND["gate"][0]
RED = KIND["scored"][0]

LEGEND5 = [("harness", False, "harness, free"),
           ("llm", False, "LLM, free"),
           ("wall", False, "wall / decision"),
           ("scored", False, "scored (real actions)"),
           ("gate", False, "goal-consistency check, free")]


# =========================================================================== overview
def fig_overview(render=True):
    f = Fig("fig_flow_overview", 2000, 1470)
    f.card("start", 70, 70, 560, 72, "start",
           "PER GAME: twin &larr; identity, " + DSET + " &larr; &empty;",
           title_size=24)
    f.card("perceive", 70, 205, 410, 84, "harness", "Perceive",
           "read the real grid <span class='mathd'>s</span>")
    f.card("validate", 70, 360, 410, 100, "wall", "Validate",
           "twin replays all of " + DSET + "?")
    f.card("arm1", 620, 360, 470, 100, "harness_t",
           "Explore arm 1 (dynamics wall)",
           "rank broken (action &times; color) rules<br>"
           "by misses / effect variety / support", title_size=22)
    f.card("repair", 1420, 372, 300, 76, "llm", "Repair twin",
           "LLM edits <span class='mono'>model.py</span>", title_size=23)
    f.card("plan", 70, 555, 410, 95, "harness", "Plan",
           "BFS in twin, " + RHAT + " as stopping rule")
    f.card("arm2", 620, 545, 470, 115, "wall_t", "Explore arm 2 (goal wall)",
           "BFS enumerates all reachable states,<br>"
           "champions: gone &gt; new &gt; burst &gt; shift &gt; frontier",
           title_size=22)
    f.card("propose", 620, 745, 470, 84, "llm", "ProposeGoal (LLM)",
           "champion state &rarr; tentative predicate " + RHAT, title_size=22)
    f.card("gate", 1220, 715, 500, 135, "gate", "Consistency check (free)",
           "run " + RHAT + " over every logged frame:<br>"
           "any frame satisfies it &rarr; already refuted<br>"
           "(the level did not end there)", title_size=22, sub_size=16.5)
    f.card("planagain", 620, 915, 470, 84, "harness", "Plan again",
           "cheapest route to any state satisfying " + RHAT, title_size=22)
    f.card("probe", 1220, 915, 340, 84, "harness", "Probe",
           "one informative move", title_size=22)
    f.card("exec", 70, 1090, 520, 110, "scored",
           "ExecuteChecked &mdash; SCORED",
           "one move at a time,<br>predicted grid vs real grid",
           title_size=23)
    f.card("mismatch", 700, 1080, 440, 84, "scored",
           "Mismatch (physics evidence)",
           "counterexample &rarr; " + DSET + ", twin invalid", title_size=20)
    f.card("boundary", 700, 1205, 440, 84, "good",
           "Level boundary (first reward)",
           "UpdateGoal: boundary = pos, log = negs", title_size=20)
    f.card("nongoal", 700, 1330, 440, 84, "wall",
           "Exact non-goal (objective evidence)",
           "RejectCandidate: retire hypothesis", title_size=19,
           tcol=KIND["wall"][0])

    # forward edges
    f.edge([(350, 142), (350, 205)])
    f.edge([(275, 289), (275, 360)])
    f.edge([f.anchor("validate", "r"), f.anchor("arm1", "l")],
           label="no: gaps", lcol=SUB)
    f.edge([f.anchor("arm1", "r"), (1420, 410)])
    f.edge([(1570, 372), (1570, 336), (300, 336), (300, 360)],
           label="revalidate (loop until clean)", lp=(950, 336), lcol=SUB)
    f.edge([(275, 460), (275, 555)], label="yes: clean", lcol=SUB, lsize=16)
    f.edge([f.anchor("plan", "r"), (620, 600)], label="no route", lcol=SUB)
    f.edge([(275, 650), (275, 1090)],
           label="route found (only paid path)", lp=(275, 880), lcol=SUB)
    f.edge([(855, 660), (855, 745)])
    f.edge([f.anchor("propose", "r"), (1220, 787)],
           label="new " + "R̂", lcol=SUB, lsize=16)
    # gate outcomes
    f.edge([(1470, 715), (1470, 505), (1005, 505), (1005, 545)],
           color=GREEN, label="refuted: reject, free", lp=(1245, 505))
    f.edge([(1470, 850), (1470, 882), (860, 882), (860, 915)],
           label="consistent → test it", lp=(1165, 882), lcol=SUB)
    f.edge([f.anchor("planagain", "r"), (1220, 957)],
           label="still none", lcol=SUB, lsize=16)
    f.edge([(855, 999), (855, 1042), (460, 1042), (460, 1090)])
    f.edge([(1390, 999), (1390, 1060), (520, 1060), (520, 1090)])
    # execute outcomes
    f.edge([(590, 1120), (700, 1120)])
    f.edge([(590, 1162), (650, 1162), (650, 1247), (700, 1247)])
    f.edge([(590, 1192), (665, 1192), (665, 1372), (700, 1372)])
    # returns
    f.edge([(1140, 1120), (1852, 1120), (1852, 312), (430, 312), (430, 360)],
           label="repair loop → back to Validate", lp=(1490, 1120),
           lcol=SUB)
    f.edge([(1140, 1247), (1905, 1247), (1905, 178), (455, 178), (455, 205)],
           label="next level → back to Perceive", lp=(1520, 1247),
           lcol=SUB)
    f.edge([(1140, 1372), (1790, 1372), (1790, 620), (1090, 620)],
           label="try next candidate → goal wall", lp=(1480, 1372),
           lcol=SUB)

    f.legend(95, 1252, LEGEND5, cols=2, cell_w=270, cell_h=44)
    f.write(render)


# =========================================================================== validate + repair
def fig_validate(render=True):
    f = Fig("fig_flow_validate", 1760, 1150)
    f.card("repair", 110, 120, 470, 110, "llm", "Repair twin (LLM)",
           "writes / edits <span class='mono'>model.py</span>:<br>"
           "candidate twin <span class='mathd'>T&#770;</span> &isin; "
           "<span class='mathd'>H</span>")
    f.card("validate", 860, 120, 540, 120, "harness",
           "au.validate (free)",
           "replay <span class='mathd'>T&#770;</span> over every triple in "
           + DSET + "<br><span class='mono'>[]</span> &hArr; "
           "<span class='mathd'>T&#770;</span> &isin; "
           "<span class='mathd'>V(D)</span>")
    f.card("queue", 860, 400, 540, 120, "wall_t",
           "Ranked repair queue (dynamics wall)",
           "broken (action &times; color) contexts, ranked by<br>"
           "miss rate / effect diversity / support count", title_size=22)
    f.card("gate", 900, 640, 460, 130, "gate", "submit.py &mdash; the enforced check",
           "<span class='mono'>MODEL:</span>/<span class='mono'>PROBE:</span> "
           "intent &middot; <span class='mono'>model.py</span> non-empty<br>"
           "<span class='mono'>au.validate(step) == []</span> &middot; "
           "well-formed grid<br>receipt committed before the outcome",
           title_size=22, sub_size=16.5)
    f.card("exec", 240, 640, 480, 130, "scored",
           "ExecuteChecked &mdash; SCORED",
           "one move at a time, committed prediction<br>"
           "vs real grid; match &rarr; plan continues", title_size=23)
    f.card("cex", 240, 880, 480, 100, "scored",
           "Fresh counterexample (reality)",
           "surprising transition appended to " + DSET + ",<br>twin invalid",
           title_size=21)

    f.edge([f.anchor("repair", "r"), (860, 175)], label="candidate", lcol=SUB)
    f.edge([(1130, 240), (1130, 400)],
           label="non-empty: failing transitions + cells", lcol=SUB, lsize=16)
    f.edge([(860, 460), (345, 460), (345, 230)],
           label="Top: context + failing examples", lp=(600, 460), lcol=SUB,
           lsize=16)
    f.edge([(1400, 180), (1620, 180), (1620, 705), (1360, 705)],
           color=GREEN, label="[] : clean, twin ∈ V(D)", lp=(1620, 420),
           lsize=16)
    f.edge([(900, 705), (720, 705)], label="issue the move", lcol=SUB,
           lsize=15)
    f.edge([(480, 770), (480, 880)], color=RED,
           label="first mismatch: halt", lsize=16)
    f.edge([(240, 930), (70, 930), (70, 60), (1130, 60), (1130, 120)],
           color=RED, label="append to D → revalidate the whole log",
           lp=(620, 60))
    f.lbl(345, 98, "CEGIS: synthesizer", KIND["llm"][0], 15)
    f.lbl(1130, 98, "CEGIS: verifier", KIND["harness"][0], 15)
    f.lbl(890, 930, "CEGIS: counterexample set = D, append-only",
          RED, 15)
    f.legend(110, 1030, LEGEND5[:4] + [("gate", False, "enforced check, free")],
             cols=3, cell_w=300, cell_h=44)
    f.write(render)


# =========================================================================== planner
def fig_plan(render=True):
    f = Fig("fig_flow_plan", 1760, 1010)
    f.card("input", 110, 110, 520, 110, "start",
           "Clean twin + current grid <span class='mathd'>s</span>",
           "<span class='mono'>au.validate(step) == []</span> &middot; "
           "goal predicate " + RHAT, title_size=23)
    f.card("bfs", 860, 110, 560, 130, "harness",
           "au.plan &mdash; BFS inside the twin (free)",
           "FIFO frontier &middot; seen-set de-dup &middot; unit cost<br>"
           "depth 8 &middot; 20,000 nodes &middot; first goal hit = shortest",
           title_size=22)
    f.card("goalwall", 110, 400, 520, 110, "wall",
           "None &rarr; the goal wall",
           "no route within budget, physics fine:<br>"
           "hand control to goal discovery", title_size=22,
           tcol=KIND["wall"][0])
    f.card("plan", 860, 400, 560, 110, "harness",
           "Shortest plan [a&#8321; &hellip; a&#8342;]",
           "shortest within action set, depth, node budget<br>"
           "free rollouts only: 0 scored actions", title_size=22)
    f.card("exec", 860, 660, 560, 130, "scored",
           "ExecuteChecked &mdash; SCORED",
           "submit one move; predicted "
           "<span class='mathd'>g&#770;<sub>i</sub> = "
           "T&#770;(g&#770;<sub>i&minus;1</sub>, a<sub>i</sub>)</span><br>"
           "halt at <span class='mathd'>i&#9733;</span>, the first mismatch",
           title_size=23)
    f.card("replan", 110, 660, 520, 110, "harness",
           "Replan from the true state",
           "plan &middot; act &middot; observe &middot; replan (MPC)",
           title_size=22)
    f.card("cex", 860, 860, 560, 100, "scored",
           "Halt: counterexample &rarr; " + DSET,
           "surprising transition appended; twin invalid &rarr; repair loop",
           title_size=21)

    f.edge([f.anchor("input", "r"), (860, 165)])
    f.edge([(1280, 240), (1280, 400)], label="route found", lcol=SUB,
           lsize=16)
    f.edge([(940, 240), (940, 300), (370, 300), (370, 400)],
           label="None: no route in budget", lp=(655, 300), lcol=SUB,
           lsize=16)
    f.edge([(1140, 510), (1140, 660)], color=RED,
           label="one move at a time", lsize=16)
    f.edge([(860, 700), (630, 700)], label="match", lcol=SUB, lsize=16)
    f.edge([(110, 715), (48, 715), (48, 58), (1000, 58), (1000, 110)],
           label="replan from the true state (MPC)", lp=(560, 58), lcol=SUB)
    f.edge([(1140, 790), (1140, 860)], color=RED,
           label="mismatch at i★  (halt)", lsize=16)
    f.legend(110, 900, [("harness", False, "harness, free"),
                        ("wall", False, "wall / decision"),
                        ("scored", False, "scored (real actions)")],
             cols=3, cell_w=240, cell_h=44)
    f.write(render)


# =========================================================================== goal discovery
def fig_goal(render=True):
    f = Fig("fig_flow_goal", 1900, 1560)
    f.card("entry", 90, 100, 500, 110, "wall", "The goal wall",
           "validate clean &middot; Plan returns None:<br>accurate but stuck",
           tcol=KIND["wall"][0], title_size=24)
    f.card("scout", 90, 330, 500, 130, "harness_t",
           "Goal scout &mdash; BFS under <span class='mathd'>T&#770;</span>, "
           "without " + RHAT + " (free)",
           "depth 14 &middot; 30,000 nodes<br>"
           "scores every reachable state vs the start frame",
           title_size=21)
    f.card("champ", 90, 580, 500, 130, "harness",
           "Champion per signal",
           "gone &gt; new &gt; burst &gt; shift &gt; frontier<br>"
           "strongest first, ties &rarr; shortest path", title_size=22)
    f.card("propose", 90, 830, 500, 110, "llm", "ProposeGoal (LLM)",
           "edit <span class='mono'>goal_reached</span>: tentative predicate "
           + RHAT + "<br>for the champion's salient change", title_size=22)
    f.card("gate", 780, 790, 560, 160, "gate",
           "Goal-consistency check (free, enforced)",
           "require " + RHAT + "(<span class='mathd'>f</span>) = 0 for every "
           "logged frame <span class='mathd'>f</span> &isin; " + DSET + "<br>"
           "every logged frame is a certified negative:<br>"
           "the level did not end there", title_size=22, sub_size=16.5)
    f.card("planagain", 780, 1050, 560, 110, "harness", "Plan again",
           "cheapest route to any state satisfying " + RHAT + ":<br>"
           "the cheapest real test of the hypothesis", title_size=22)
    f.card("probe", 1480, 1050, 330, 110, "harness", "Probe",
           "one informative move: untried<br>action or unexplored click",
           title_size=22)
    f.card("exec", 900, 1280, 560, 120, "scored",
           "ExecuteChecked &mdash; SCORED",
           "halt-on-mismatch guard, one move at a time", title_size=23)
    f.card("boundary", 90, 1100, 560, 110, "good",
           "Level boundary &mdash; first reward",
           "UpdateGoal: boundary = positive, log = negatives<br>"
           "clear <i>tentative</i>: the goal is now believed", title_size=21)
    f.card("nongoal", 90, 1250, 560, 100, "wall", "Exact non-goal",
           "RejectCandidate: retire hypothesis &mdash; evidence<br>"
           "about the objective, not the physics", title_size=21,
           tcol=KIND["wall"][0])
    f.card("mismatch", 90, 1390, 560, 110, "scored",
           "Mismatch before the candidate",
           "evidence about physics, not the goal: candidate<br>"
           "stays tentative &rarr; repair <span class='mathd'>T&#770;</span>",
           title_size=21)

    f.edge([(340, 210), (340, 330)])
    f.edge([(340, 460), (340, 580)])
    f.edge([(340, 710), (340, 830)])
    f.edge([f.anchor("propose", "r"), (780, 885)], label="new R̂", lcol=SUB,
           lsize=16)
    f.edge([(1060, 790), (1060, 645), (590, 645)], color=GREEN,
           label="refuted: reject, free — no action spent", lp=(825, 645),
           lsize=16)
    f.edge([(1060, 950), (1060, 1050)], label="consistent", lcol=SUB,
           lsize=16)
    f.edge([(1340, 1105), (1480, 1105)], label="still none", lcol=SUB,
           lsize=15)
    f.edge([(1060, 1160), (1060, 1280)], color=RED,
           label="cheapest test", lsize=16)
    f.edge([(1645, 1160), (1645, 1220), (1180, 1220), (1180, 1280)],
           color=RED)
    f.edge([(900, 1310), (720, 1310), (720, 1155), (650, 1155)])
    f.edge([(900, 1340), (775, 1340), (775, 1300), (650, 1300)])
    f.edge([(900, 1370), (830, 1370), (830, 1445), (650, 1445)])
    f.edge([(90, 1300), (45, 1300), (45, 760), (240, 760), (240, 710)],
           label="try next candidate", lp=(150, 760), lcol=SUB, lsize=15)
    f.legend(1480, 1280, LEGEND5, cols=1, cell_w=300, cell_h=44)
    f.write(render)


if __name__ == "__main__":
    render = "--no-render" not in sys.argv
    fig_overview(render)
    fig_validate(render)
    fig_plan(render)
    fig_goal(render)
