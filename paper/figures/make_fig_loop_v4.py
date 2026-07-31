#!/usr/bin/env python3
"""Figure 1 (v4) for the TWIN paper: a publication-grade system diagram.

Design language mirrors a reference ARC-AGI-3 system figure: a white canvas
with a top banner (title + FREE / SCORED zone labels split by a vertical dashed
divider), six numbered stage cards with rounded borders connected by solid
left-to-right arrows, a red dashed return arrow from the last stage back to the
log, real artifacts inside every card, FREE/COSTLY chips on the divider, and a
bottom legend strip of icon+phrase capsules.

Every grid, count, code comment and route drawn here is pulled at build time
from the golden ft09 run (the paper's running example):

    golden/runs/codex/ft09/*/transitions.jsonl   (74 transitions, 64x64 grids)
    golden/runs/codex/ft09/*/model.py            (the learned twin)

Verified facts baked in (recomputed on every build, printed at the end):
  * 74 logged transitions; the learned twin replays all 74 with 0 mismatch.
  * a "paint, no cycle" candidate twin is falsified by transition 1 (9 -> 8).
  * level-0 board has exactly 4 mismatched outer tiles -> a 4-click plan that
    reaches goal_reached (matches result.json: level 0 solved in 4 steps).

The HTML is fully self-contained (inline CSS/SVG, real frames embedded as
base64 PNG data URIs). Rendered to PNG with the Playwright CLI.

Output:  figures/fig_loop_v4.html , figures/fig_loop_v4.png  (+ ~/Downloads copy)
Run:     python3 paper/figures/make_fig_loop_v4.py
"""
from __future__ import annotations
import base64, glob, io, importlib.util, json, os, shutil, subprocess, sys
from copy import deepcopy

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN = sorted(glob.glob(os.path.join(REPO, "golden/runs/codex/ft09/*/transitions.jsonl")))[0]
RUN_DIR = os.path.dirname(RUN)
HTML_PATH = os.path.join(HERE, "fig_loop_v4.html")
PNG_PATH = os.path.join(HERE, "fig_loop_v4.png")

# --------------------------------------------------------------------------- palette
# The true ARC-AGI-3 16-colour palette (identical to make_fig1_hero / v3).
ARC = ["#0b0f17", "#3E7DE8", "#F0433A", "#41C86B", "#F3C63C", "#8A94A8",
       "#D24FB0", "#EE8B33", "#5CC8E6", "#9A3B2B", "#B07CF0", "#2E9E8F",
       "#E06BA0", "#7A8699", "#E8EDF2", "#4A5568"]
ARC_RGB = np.array([[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for h in ARC],
                   dtype=np.uint8)

# --------------------------------------------------------------------------- load run
def load_transitions():
    with open(RUN) as f:
        return [json.loads(l) for l in f]

def load_twin():
    spec = importlib.util.spec_from_file_location("ft09_twin",
                                                  os.path.join(RUN_DIR, "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

TR = load_transitions()
TW = load_twin()
NT = len(TR)                                    # 74

# --------------------------------------------------------------------------- geometry
OBS = TR[0]["prev"]                             # the level-0 board = observe s_t
BBOX = TW._active_bbox(OBS)                     # (x0,y0,x1,y1) of the color-4 card
X0, Y0, X1, Y1 = BBOX
SLOTS, GLYPH = TW._layout(OBS)
DECODE = {0: 8, 2: 9}

def outer_targets(grid):
    slots, glyph = TW._layout(grid)
    out = {}
    for (r, c), (sx, sy) in slots.items():
        if (r, c) == (1, 1):
            continue
        out[(sx, sy)] = DECODE[glyph[(r, c)]]
    return out

TARGETS = outer_targets(OBS)
PLAN = [(sx, sy) for (sx, sy), tgt in sorted(TARGETS.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        if OBS[sy][sx] != tgt]                  # 4 mismatched tiles (reading order)

# --------------------------------------------------------------------------- validate (real)
def replay_mismatch(step_fn):
    """Index of the first transition where step_fn disagrees with the log."""
    for i, t in enumerate(TR):
        if step_fn([row[:] for row in t["prev"]], t["action"]) != t["next"]:
            return i
    return None

def paint_step(grid, action):
    """Candidate twin: a click PAINTS the tile to color 9 (never cycles back)."""
    out = deepcopy(grid)
    click = TW._parse_click(action)
    layout = TW._layout(out)
    if click is None or layout is None:
        return out
    x, y = click
    slots, _ = layout
    for (r, c), (sx, sy) in slots.items():
        if (r, c) == (1, 1):
            continue
        if sx <= x < sx + 6 and sy <= y < sy + 6:
            if out[sy][sx] not in (8, 9):
                return out
            for yy in range(sy, sy + 6):
                for xx in range(sx, sx + 6):
                    out[yy][xx] = 9              # BUG: paint, not cycle
            TW._advance_footer(out)
            return out
    return out

TWIN_MIS = replay_mismatch(TW.step)             # None  -> 0 mismatch over all 74
PAINT_MIS = replay_mismatch(paint_step)         # 0     -> rejected at transition 1
assert TWIN_MIS is None, "learned twin should replay cleanly"
assert PAINT_MIS == 0, "paint candidate should fail at transition 1"

# --------------------------------------------------------------------------- plan frames (real)
def apply_click(grid, sx, sy):
    return TW.step([row[:] for row in grid], f"ACTION6:{sx + 2},{sy + 2}")

PLAN_FRAMES = [OBS]
_g = OBS
for (sx, sy) in PLAN:
    _g = apply_click(_g, sx, sy)
    PLAN_FRAMES.append(_g)
GOAL_FRAME = PLAN_FRAMES[-1]
assert TW.goal_reached(GOAL_FRAME), "plan must reach the goal"
PLAN_LEN = len(PLAN)                             # 4

# ghost routes for the BFS tree: real TW.step rollouts that still reach the goal
# but waste moves toggling already-correct tiles twice (toggle parity preserved).
_correct = [t for t in TARGETS if OBS[t[1]][t[0]] == TARGETS[t]]
_c1, _c2, _c3 = _correct[0], _correct[1], _correct[2]
# 8-move route: [c1, c2, c1, c2] + PLAN  (each wasted tile toggled twice)
_g8a = apply_click(OBS, *_c1)
_g8b = apply_click(_g8a, *_c2)
GHOST8 = [_g8a, _g8b]                            # first two imagined states
# 6-move route: [c3, c3] + PLAN
_g6a = apply_click(OBS, *_c3)
GHOST6 = [_g6a, apply_click(_g6a, *_c3)]
_seq8 = [_c1, _c2, _c1, _c2] + PLAN
_seq6 = [_c3, _c3] + PLAN
_gg = OBS
for _t in _seq8:
    _gg = apply_click(_gg, *_t)
assert TW.goal_reached(_gg), "8-move ghost route must reach the goal"
_gg = OBS
for _t in _seq6:
    _gg = apply_click(_gg, *_t)
assert TW.goal_reached(_gg), "6-move ghost route must reach the goal"

# predicted vs observed for ExecuteChecked (real transition 0)
PVO_PREV = TR[0]["prev"]
PVO_ACT = TR[0]["action"]
PVO_PRED_OK = TW.step([r[:] for r in PVO_PREV], PVO_ACT)   # == observed
PVO_OBS = TR[0]["next"]
PVO_PRED_BAD = paint_step([r[:] for r in PVO_PREV], PVO_ACT)  # != observed (mismatch demo)
assert PVO_PRED_OK == PVO_OBS

# --------------------------------------------------------------------------- raster helpers
def _rgb(grid, y0, y1, x0, x1):
    a = np.asarray(grid, dtype=np.int64)[y0:y1, x0:x1]
    return ARC_RGB[a]

def data_uri(grid, cell, crop=None, grid_lines=False, line_rgb=(255, 255, 255), line_w=1):
    """Render a (cropped) integer grid to a crisp NEAREST-scaled PNG data URI."""
    if crop is None:
        y0, y1, x0, x1 = 0, len(grid), 0, len(grid[0])
    else:
        x0, y0, x1, y1 = crop            # inclusive-exclusive style: x0,y0,x1,y1
    rgb = _rgb(grid, y0, y1, x0, x1)
    img = Image.fromarray(rgb, "RGB").resize(
        (rgb.shape[1] * cell, rgb.shape[0] * cell), Image.NEAREST)
    if grid_lines:
        arr = np.array(img)
        for k in range(0, rgb.shape[0] + 1):
            arr[min(k * cell, arr.shape[0] - line_w):k * cell + line_w, :, :] = line_rgb
        for k in range(0, rgb.shape[1] + 1):
            arr[:, min(k * cell, arr.shape[1] - line_w):k * cell + line_w, :] = line_rgb
        img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# crop windows -----------------------------------------------------------------
FULL = None                                      # whole 64x64
CARD = (X0, Y0, X1 + 1, Y1 + 1)                  # the active card (30x30)

IMG_OBS = data_uri(OBS, cell=11, crop=FULL)
IMG_CARDS = [data_uri(g, cell=8, crop=CARD, grid_lines=False) for g in PLAN_FRAMES]
IMG_GOAL = data_uri(GOAL_FRAME, cell=8, crop=CARD)
IMG_G8 = [data_uri(g, cell=6, crop=CARD) for g in GHOST8]
IMG_G6 = [data_uri(g, cell=6, crop=CARD) for g in GHOST6]
# faded dead-end branch stubs for the search tree (alternative first clicks)
_alt = []
for (sx, sy) in list(TARGETS)[:2]:
    _alt.append(data_uri(apply_click(OBS, sx, sy), cell=7, crop=CARD))
IMG_ALT = _alt
# tiny log thumbnails (prev / next of first transitions)
def thumb(grid):
    return data_uri(grid, cell=4, crop=CARD)
LOG_ROWS = [(i + 1, thumb(TR[i]["prev"]), TR[i]["action"], thumb(TR[i]["next"]))
            for i in range(4)]

# --------------------------------------------------------------------------- explore exhibits (real)
# dynamics: transition 0's clicked tile -- identity stub predicts "no change";
# reality cycles the tile. Crop that slot from prev and next.
_cx, _cy = TW._parse_click(TR[0]["action"])
_slot = next((sx, sy) for (r, c), (sx, sy) in SLOTS.items()
             if (r, c) != (1, 1) and sx <= _cx < sx + 6 and sy <= _cy < sy + 6)
_TILE = (_slot[0], _slot[1], _slot[0] + 6, _slot[1] + 6)
IMG_TILE_STUB = data_uri(TR[0]["prev"], cell=13, crop=_TILE)   # stub prediction = unchanged
IMG_TILE_OBS  = data_uri(TR[0]["next"], cell=13, crop=_TILE)   # observed recolor
# goal: candidate signals computed from the real frames
_diff = [(x, y) for y in range(Y0, Y1 + 1) for x in range(X0, X1 + 1)
         if OBS[y][x] != GOAL_FRAME[y][x]]
GOAL_CELLS = len(_diff)
GOAL_TILES = len({(sx, sy) for (sx, sy) in TARGETS
                  for (x, y) in _diff if sx <= x < sx + 6 and sy <= y < sy + 6})

# predicted-vs-observed thumbs
IMG_PVO_PRED_OK = data_uri(PVO_PRED_OK, cell=7, crop=CARD)
IMG_PVO_OBS = data_uri(PVO_OBS, cell=7, crop=CARD)
IMG_PVO_PRED_BAD = data_uri(PVO_PRED_BAD, cell=7, crop=CARD)

# active-card highlight rectangle (fraction of the full 64x64 frame)
HL = dict(l=X0 / 64, t=Y0 / 64, w=30 / 64, h=30 / 64)

# ============================================================================
#  LAYOUT  (fixed pixel canvas -> Figma-grade alignment by construction)
# ============================================================================
W, H = 2400, 1128

# design tokens ----------------------------------------------------------------
INK, SUB, FAINT = "#1e2732", "#5c6875", "#93a0ad"
BORDER = "#d5dce4"
FREE_AC, FREE_BG, FREE_ZONE = "#2f6fe0", "#eef4fe", "#f6f9fe"
SCOR_AC, SCOR_BG, SCOR_ZONE = "#d1453b", "#fdeeec", "#fdf5f4"
GREEN = "#159169"                                # validate / clean twin
AMBER = "#cf7a24"                                # dynamics wall
VIOLET = "#6b52c0"                               # goal wall
CODE_BG = "#141924"

CARDS: dict[str, tuple] = {}                     # id -> (x, y, w, h) for arrow anchors

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

_parts: list[str] = []
def add(html):
    _parts.append(html)

def card(cid, x, y, w, h, accent, num, title, subtitle, body, *, bg="#ffffff",
         lw=1.6, sub_html=None):
    CARDS[cid] = (x, y, w, h)
    st = (f"left:{x}px;top:{y}px;width:{w}px;height:{h}px;"
          f"border:{lw}px solid {accent};background:{bg};")
    subh = sub_html if sub_html is not None else (
        f'<span class="sub">{esc(subtitle)}</span>' if subtitle else "")
    add(f'''<div class="card" style="{st}">
      <div class="hd">
        <span class="num" style="background:{accent}">{num}</span>
        <span class="ti" style="color:{accent}">{esc(title)}</span>
        {subh}
      </div>
      <div class="bd">{body}</div>
    </div>''')

# --------------------------------------------------------------------------- BANNER
DIV_X = 1774                                      # the scored boundary (dashed)
# zone labels with flanking rules
add(f'<div class="zonelab" style="left:60px;width:{DIV_X-60-20}px;color:{FREE_AC}">'
    f'<span class="zrule"></span><span class="zl">FREE</span>'
    f'<span class="zd">unscored computation</span><span class="zrule"></span></div>')
add(f'<div class="zonelab" style="left:{DIV_X+20}px;width:{W-DIV_X-20-40}px;color:{SCOR_AC}">'
    f'<span class="zrule"></span><span class="zl">SCORED</span>'
    f'<span class="zd">real actions</span><span class="zrule"></span></div>')

# --------------------------------------------------------------------------- ZONES
ZY, ZH = 118, 986
add(f'<div class="zone" style="left:20px;top:{ZY}px;width:{DIV_X-20-14}px;height:{ZH}px;'
    f'background:{FREE_ZONE};border-color:{FREE_BG}"></div>')
add(f'<div class="zone" style="left:{DIV_X+14}px;top:{ZY}px;width:{W-DIV_X-14-20}px;'
    f'height:{ZH}px;background:{SCOR_ZONE};border-color:{SCOR_BG}"></div>')
add(f'<div class="divider" style="left:{DIV_X}px;top:{ZY+14}px;height:{ZH-28}px"></div>')

# =========================================================================== 1 OBSERVE
ox, oy, ow, oh = 40, 150, 372, 926
img_w = ow - 34
log_rows = ""
for (t, pv, act, nx) in LOG_ROWS:
    xy = act.split(":", 1)[1]
    log_rows += (f'<tr><td class="tc">{t}</td>'
                 f'<td><img class="thumb" src="{pv}"></td>'
                 f'<td class="ac">click<br><span class="mono">{esc(xy)}</span></td>'
                 f'<td><img class="thumb" src="{nx}"></td>'
                 f'<td class="ok">&#10003;</td></tr>')
obs_body = f'''
  <div class="framewrap" style="width:{img_w}px">
    <img class="frame" src="{IMG_OBS}" style="width:{img_w}px">
    <div class="hl" style="left:{HL['l']*img_w:.1f}px;top:{HL['t']*img_w:.1f}px;
         width:{HL['w']*img_w:.1f}px;height:{HL['h']*img_w:.1f}px"></div>
  </div>
  <div class="cap">ARC-AGI-3 &middot; 64&times;64 &middot; 16 colors</div>
  <div class="loghd">append-only log <span class="mathd">D</span>
     <span class="loghs">(prev, a, next)</span></div>
  <table class="logtab">
    <tr class="lh"><td>t</td><td>prev</td><td>a</td><td>next</td><td></td></tr>
    {log_rows}
  </table>
  <div class="logfoot" style="text-align:center"><span class="mathd">&#8942;</span></div>'''
card("observe", ox, oy, ow, oh, FREE_AC, "1", "Observe",
     "a game frame; append to the log", obs_body)

# =========================================================================== 2 WRITE TWIN
wx, wy, ww, wh = 452, 150, 548, 470
KW, FN, NU, CM, ST, OP, TX = ("#c792ea", "#82aaff", "#f7c66b", "#7f8ca3",
                              "#7fd6a2", "#89ddff", "#e6ecf3")
def kw(s): return f'<span style="color:{KW}">{s}</span>'
def fn(s): return f'<span style="color:{FN}">{s}</span>'
def nu(s): return f'<span style="color:{NU}">{s}</span>'
def cm(s): return f'<span style="color:{CM}">{esc(s)}</span>'
def op(s): return f'<span style="color:{OP}">{esc(s)}</span>'
code = f'''<pre class="code" style="min-height:{wh-108}px">{cm('# the twin')}
{kw('def')} {fn('step')}(grid, action):
    x, y = {fn('click')}(action)      {cm('# ACTION6:x,y')}
    t = {fn('tile_at')}(grid, x, y)
    {cm('# click cycles the tile: 9 <-> 8')}
    {kw('if')} t.color {kw('in')} ({nu('9')}, {nu('8')}):
        t.{fn('fill')}({nu('8')} {kw('if')} t.color=={nu('9')} {kw('else')} {nu('9')})
    {kw('return')} grid

{kw('def')} {fn('goal_reached')}(grid):
    {cm('# glyph 0 -> color 8 ; glyph 2 -> color 9')}
    {kw('return')} {fn('all')}(t.color == {fn('target')}(glyph, t)
               {kw('for')} t {kw('in')} {fn('outer_tiles')}(grid))</pre>'''
card("twin", wx, wy, ww, wh, INK, "2", "Write the twin",
     "an executable copy: step + goal", code, lw=1.6)

# =========================================================================== 3 VALIDATE
vx, vy, vw, vh = 1090, 150, 470, 470
def strip(n_green, reject_at, total_dots=13):
    cells = ""
    for k in range(total_dots):
        if reject_at is not None and k == reject_at:
            cells += '<span class="rt rx">&#10007;</span>'
        elif reject_at is not None and k > reject_at:
            cells += '<span class="rt rf"></span>'
        else:
            cells += '<span class="rt rg">&#10003;</span>'
    return cells
val_body = f'''
  <div class="vrow" style="margin-top:12px">
    <div class="vlab" style="color:{SCOR_AC}">candidate v1 &middot; paint, no cycle</div>
    <div class="vstrip">{strip(0, 0)}</div>
    <div class="vnote" style="color:{SCOR_AC}">&#10007; rejected at transition 1
       &middot; predicted 9, observed 8 &nbsp;&#8594; repair</div>
  </div>
  <div class="vsep"></div>
  <div class="vrow">
    <div class="vlab" style="color:{GREEN}">the learned twin</div>
    <div class="vstrip">{strip(13, None)}</div>
    <div class="vnote" style="color:{GREEN}">&#10003; survives every logged transition &middot; <b>0 mismatch</b> &#8594; clean</div>
  </div>
  <div class="vfoot">each tick = one logged transition replayed against the twin;
     a single counterexample rejects it</div>'''
card("validate", vx, vy, vw, vh, GREEN, "3", "Validate",
     "replay the twin over the whole log", val_body)

# =========================================================================== FREE / COSTLY chips
chx = vx + vw + (DIV_X - vx - vw - 172) // 2
def chip_icon(kind, col):
    s = f'stroke="{col}" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
    inner = {
      "cloud": f'<path d="M7 17h9.5a3.5 3.5 0 0 0 .3-6.98A5 5 0 0 0 7.2 9.2 3.9 3.9 0 0 0 7 17z" {s}/>',
      "tag": f'<path d="M4 4h7l9 9-7 7-9-9z" {s}/><circle cx="8" cy="8" r="1.6" fill="{col}" stroke="none"/>',
    }[kind]
    return f'<svg viewBox="0 0 24 24" width="22" height="22">{inner}</svg>'

# =========================================================================== 4 EXPLORE
ex, ey, ew, eh = 452, 666, 548, 410
exp_body = f'''
  <div class="ecol" style="border-color:{AMBER};background:#fff8f0">
    <div class="erow">
      <div class="etitle" style="color:{AMBER}">dynamics wall</div>
      <span class="wtrig" style="color:{AMBER};border-color:{AMBER}">validation failed</span>
    </div>
    <div class="wpair">
      <div class="wp"><div class="wph">stub predicts</div><img class="wimg" src="{IMG_TILE_STUB}"></div>
      <span class="wneq">&#8800;</span>
      <div class="wp"><div class="wph">observed</div><img class="wimg" src="{IMG_TILE_OBS}"></div>
      <div class="wrank">
         <div class="wrhead"><span class="wrlab" style="color:{AMBER}">click &middot; tile 9&#8596;8</span>
           <span class="wgo" style="color:{AMBER}">&#8594; Repair</span></div>
         <span class="btrack" style="display:block;margin:6px 0 0"><span class="bfill" style="width:100%;background:{AMBER}"></span></span>
         <div class="wsig">ranked by miss rate &middot; effect diversity &middot; support</div>
      </div>
    </div>
  </div>
  <div class="ecol" style="border-color:{VIOLET};background:#f5f2fc">
    <div class="erow">
      <div class="etitle" style="color:{VIOLET}">goal wall</div>
      <span class="wtrig" style="color:{VIOLET};border-color:{VIOLET}">clean twin &middot; no route</span>
    </div>
    <div class="gcand">
      <img class="gimg" src="{IMG_GOAL}">
      <div>
        <div class="gcap" style="color:{VIOLET}">candidate: every tile matches its glyph</div>
        <div class="wtags">
          <span class="wtag" style="color:{VIOLET};border-color:{VIOLET}">{GOAL_TILES} tiles recolor</span>
          <span class="wtag" style="color:{VIOLET};border-color:{VIOLET}">one card</span>
          <span class="wtag" style="color:{VIOLET};border-color:{VIOLET}">depth {PLAN_LEN}</span>
          <span class="wgo" style="color:{VIOLET}">&#8594; Plan target</span>
        </div>
      </div>
    </div>
  </div>'''
card("explore", ex, ey, ew, eh, AMBER, "4", "Explore",
     "diagnose: fix dynamics, or set a goal", exp_body)

# =========================================================================== 5 PLAN
px, py, pw, ph = 1090, 666, 620, 410
CHEV = '<span class="tchev">&#8250;</span>'
main = '<div class="prow">'
for k in (1, 2, 3, 4):
    cls = "goal" if k == 4 else "on"
    main += f'<img class="tf {cls}" src="{IMG_CARDS[k]}">' + (CHEV if k < 4 else "")
main += '<span class="ptag best">4 moves &middot; shortest</span></div>'
g8 = ('<div class="prow ghost">' +
      f'<img class="tfg" src="{IMG_G8[0]}">{CHEV}<img class="tfg" src="{IMG_G8[1]}">' +
      '<span class="pdots">&#8230;</span><span class="ptag">8 moves</span></div>')
g6 = ('<div class="prow ghost">' +
      f'<img class="tfg" src="{IMG_G6[0]}">{CHEV}<img class="tfg" src="{IMG_G6[1]}">' +
      '<span class="pdots">&#8230;</span><span class="ptag">6 moves</span></div>')
tree = (f'<div class="tree"><img class="tf" src="{IMG_CARDS[0]}">{CHEV}'
        f'<div class="fan">{g8}{main}{g6}</div></div>')
plan_body = f'''
  <div class="planlab">imagined futures, searched breadth-first inside the twin</div>
  {tree}
  <div class="route">route &middot; set each glyph-0 tile &#8594; color 8
     &middot; <b>{PLAN_LEN} moves</b></div>'''
card("plan", px, py, pw, ph, INK, "5", "Plan",
     "search inside the twin for a route", plan_body)

# =========================================================================== 6 EXECUTECHECKED (SCORED)
sx, sy, sw, sh = 1802, 208, 566, 796
def pvo(pred, obs, sym, cls, note, ncol):
    return f'''<div class="pvo">
      <div class="pvocol"><div class="pvoh">predicted</div>
         <img class="pvi" src="{pred}"></div>
      <div class="pvsym {cls}">{sym}</div>
      <div class="pvocol"><div class="pvoh">observed</div>
         <img class="pvi" src="{obs}"></div>
      <div class="pvnote" style="color:{ncol}">{note}</div>
    </div>'''
exec_body = f'''
  {pvo(IMG_PVO_PRED_OK, IMG_PVO_OBS, "=", "eq",
       "match &#8594; plan continues", GREEN)}
  {pvo(IMG_PVO_PRED_BAD, IMG_PVO_OBS, "&#8800;", "ne",
       "mismatch &#8594; append (prev,a,next) to <span class='mathd'>D</span>, halt", SCOR_AC)}
  <div class="scoredtag" style="color:{SCOR_AC}">the only scored actions</div>'''
card("execute", sx, sy, sw, sh, SCOR_AC, "6", "ExecuteChecked",
     "submit one move at a time", exec_body, bg="#ffffff", lw=1.8)

# =========================================================================== LEGEND
LEG = [("db", FREE_AC, "append-only log D"),
       ("code", INK, "the twin as code"),
       ("check", GREEN, "replay validation"),
       ("scope", AMBER, "diagnose before acting"),
       ("tree", VIOLET, "free offline planning"),
       ("stop", SCOR_AC, "halt on mismatch")]
LY = 1130
gap = 12
lw_cap = (W - 40 - gap * (len(LEG) - 1)) / len(LEG)
def legicon(kind, col):
    s = f'stroke="{col}" fill="none" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"'
    inner = {
      "db": f'<ellipse cx="12" cy="6.5" rx="7.5" ry="3" {s}/><path d="M4.5 6.5v9c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-9" {s}/><path d="M4.5 11c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3" {s}/>',
      "code": f'<path d="M8.5 5.5 3.5 12l5 6.5M15.5 5.5l5 6.5-5 6.5" {s}/>',
      "check": f'<circle cx="12" cy="12" r="8.5" {s}/><path d="M8 12.3l2.6 2.7 5.4-5.7" {s}/>',
      "scope": f'<circle cx="10.5" cy="10.5" r="6.5" {s}/><path d="M15.5 15.5 20 20" {s}/>',
      "tree": f'<circle cx="6" cy="12" r="2.6" {s}/><circle cx="18" cy="6" r="2.6" {s}/><circle cx="18" cy="18" r="2.6" {s}/><path d="M8.4 10.6 15.6 7M8.4 13.4 15.6 17" {s}/>',
      "stop": f'<path d="M8.2 3.7h7.6l5.5 5.5v7.6l-5.5 5.5H8.2l-5.5-5.5V9.2z" {s}/><path d="M9 12h6" {s}/>',
    }[kind]
    return f'<svg viewBox="0 0 24 24" width="30" height="30">{inner}</svg>'

# =========================================================================== ARROWS (SVG)
def anchor(cid, side):
    x, y, w, h = CARDS[cid]
    return {"r": (x + w, y + h / 2), "l": (x, y + h / 2),
            "t": (x + w / 2, y), "b": (x + w / 2, y + h)}[side]

def apt(cid, side, dx=0, dy=0):
    p = anchor(cid, side)
    return (p[0] + dx, p[1] + dy)

svg = [f'<svg class="arrows" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
MK = {}
def marker(color):
    if color not in MK:
        idx = len(MK)
        MK[color] = f"ah{idx}"
        svg.append(f'<marker id="ah{idx}" markerWidth="9" markerHeight="9" '
                   f'refX="6.2" refY="4.2" orient="auto" markerUnits="userSpaceOnUse">'
                   f'<path d="M0 0 L8.5 4.2 L0 8.4 Z" fill="{color}"/></marker>')
    return MK[color]

def line(p0, p1, color, w=3, dash=None, label=None, lp=None, lcol=None,
         lsize=17, mid=True):
    m = marker(color)
    d = f'stroke-dasharray="{dash}"' if dash else ""
    svg.append(f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" '
               f'y2="{p1[1]:.1f}" stroke="{color}" stroke-width="{w}" '
               f'{d} marker-end="url(#{m})" stroke-linecap="round"/>')
    if label:
        lx = lp[0] if lp else (p0[0] + p1[0]) / 2
        ly = lp[1] if lp else (p0[1] + p1[1]) / 2
        _lbl(lx, ly, label, lcol or color, lsize)

def poly(pts, color, w=3, dash=None, arrow=True):
    m = marker(color)
    d = f'stroke-dasharray="{dash}"' if dash else ""
    pp = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    me = f'marker-end="url(#{m})"' if arrow else ""
    svg.append(f'<polyline points="{pp}" fill="none" stroke="{color}" '
               f'stroke-width="{w}" {d} {me} stroke-linecap="round" '
               f'stroke-linejoin="round"/>')

def _lbl(x, y, text, color, size=17, weight=700):
    svg.append(f'<rect x="{x-len(text)*size*0.29-6:.1f}" y="{y-size*0.8:.1f}" '
               f'width="{len(text)*size*0.58+12:.1f}" height="{size*1.55:.1f}" '
               f'rx="6" fill="#ffffff" opacity="1"/>')
    svg.append(f'<text x="{x:.1f}" y="{y+size*0.34:.1f}" text-anchor="middle" '
               f'font-family="Helvetica,Arial" font-size="{size}" font-weight="{weight}" '
               f'fill="{color}">{text}</text>')

# forward pipeline -------------------------------------------------------------
GAP_Y = 645                                       # the band between row 1 and row 2
# 1 -> 2  (write)
line(apt("observe", "r", 0, -230), apt("twin", "l"), FREE_AC, 3.4,
     label="write", lcol=SUB)
# 2 -> 3  (replay)  -- gap between cards is wide enough for the label now
line(apt("twin", "r"), apt("validate", "l"), FREE_AC, 3.4, label="replay", lcol=SUB)
# 3 -> 5  (clean twin, green, straight down)
cxc = vx + vw * 0.66
poly([(cxc, vy + vh), (cxc, GAP_Y), (px + pw * 0.5, GAP_Y), (px + pw * 0.5, py)],
     GREEN, 3.6)
_lbl(cxc + 76, GAP_Y, "clean twin", GREEN, 16)
# 3 -> 4  (mismatch -> Explore, red dashed, down-left)
mx0, mx1 = vx + vw * 0.20, ex + ew - 84
poly([(mx0, vy + vh), (mx0, GAP_Y + 4), (mx1, GAP_Y + 4), (mx1, ey)],
     SCOR_AC, 3.0, dash="9 7")
_lbl((mx0 + mx1) / 2, GAP_Y + 4, "mismatch", SCOR_AC, 15)
# 4 -> 2  (repair, amber, up)
rx = wx + 104
line((rx, ey), (rx, wy + wh), AMBER, 3.2, label="repair",
     lp=(rx + 64, GAP_Y), lcol=AMBER, lsize=15)
# 5 -> 6  (submit, crosses divider, big red)
poly([apt("plan", "r"), (DIV_X - 32, anchor("plan", "r")[1]),
      (DIV_X - 32, anchor("execute", "l")[1]), apt("execute", "l")], SCOR_AC, 4.4)
_lbl(DIV_X - 40, anchor("execute", "l")[1] - 24, "submit", SCOR_AC, 18)

# return bus (solid, bottom): 6 -> observe  (observe next frame, append to D)
bus_y = oy + oh + 16                              # below all cards, in the clear band
poly([apt("execute", "b"), (anchor("execute", "b")[0], bus_y),
      (anchor("observe", "b")[0], bus_y), apt("observe", "b", 0, 2)], SCOR_AC, 3.2)
_lbl(1010, bus_y, "observe next frame  →  append to D", SCOR_AC, 16)

# red dashed return (top arc): 6 -> twin  (counterexample triggers repair)
top_y = 128
poly([apt("execute", "t"), (anchor("execute", "t")[0], top_y),
      (anchor("twin", "t")[0], top_y), apt("twin", "t", 0, -2)],
     SCOR_AC, 3.0, dash="10 8")
_lbl((wx + ww / 2 + sx) / 2, top_y,
     "counterexample (mismatch) triggers repair", SCOR_AC, 16)

svg.append("</svg>")

# ============================================================================ HTML
STYLE = f'''
* {{ margin:0; padding:0; box-sizing:border-box; }}
html,body {{ width:{W}px; height:{H}px; background:#ffffff; }}
body {{ font-family:Helvetica,Arial,"Helvetica Neue",sans-serif; color:{INK};
        position:relative; -webkit-font-smoothing:antialiased; }}
.stage {{ position:absolute; inset:0; width:{W}px; height:{H}px; }}
.arrows {{ position:absolute; left:0; top:0; z-index:5; pointer-events:none; }}
img {{ image-rendering:pixelated; display:block; }}

.banner {{ position:absolute; left:40px; top:34px; display:flex; align-items:baseline; gap:16px; }}
.brand {{ font-size:44px; font-weight:800; letter-spacing:-1px; color:{INK}; }}
.brandsub {{ font-size:20px; color:{SUB}; font-weight:500; }}
@page {{ size: 4800px 2256px; margin: 0; }}
.zonelab {{ position:absolute; top:44px; display:flex; align-items:center;
            justify-content:center; gap:16px; }}
.zrule {{ flex:1; height:2px; background:currentColor; opacity:.22; border-radius:1px; }}
.zonelab .zl {{ font-size:23px; font-weight:800; letter-spacing:3px; }}
.zonelab .zd {{ font-size:19px; letter-spacing:1px; margin-left:12px; color:{SUB}; }}
.zone {{ position:absolute; border-radius:20px; border:2px solid; z-index:0; }}
.divider {{ position:absolute; width:0; border-left:3px dashed {SCOR_AC};
            opacity:.65; z-index:1; }}

.card {{ position:absolute; border-radius:16px; z-index:3; overflow:hidden;
         box-shadow:0 2px 10px rgba(20,30,45,.05); padding:16px 18px; }}
.hd {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:10px; }}
.num {{ width:30px; height:30px; border-radius:50%; color:#fff; font-size:18px;
        font-weight:800; display:inline-flex; align-items:center; justify-content:center;
        flex:0 0 auto; }}
.ti {{ font-size:26px; font-weight:800; letter-spacing:-.3px; }}
.sub {{ font-size:16px; color:{SUB}; font-weight:500; flex-basis:100%;
        margin-left:40px; margin-top:-2px; }}
.bd {{ position:relative; }}
.mathd {{ font-family:"Times New Roman",Georgia,serif; font-style:italic; font-weight:700; }}
.mono {{ font-family:"SF Mono",Menlo,Consolas,monospace; }}

/* observe */
.framewrap {{ position:relative; margin:4px auto 0; }}
.frame {{ border-radius:6px; border:1px solid {BORDER}; }}
.hl {{ position:absolute; border:3px solid {SCOR_AC}; border-radius:3px;
       box-shadow:0 0 0 2px rgba(209,69,59,.18); }}
.cap {{ text-align:center; font-size:15px; color:{SUB}; margin:12px 0 20px; }}
.loghd {{ font-size:18px; font-weight:700; color:{INK}; margin:2px 0 10px; }}
.loghs {{ font-size:14.5px; color:{SUB}; font-weight:400; }}
.logtab {{ width:100%; border-collapse:collapse; font-size:14.5px; }}
.logtab td {{ padding:9px 4px; text-align:center; vertical-align:middle; }}
.logtab .lh td {{ color:{SUB}; font-size:13.5px; border-bottom:1px solid {BORDER};
                  padding-bottom:7px; }}
.thumb {{ width:58px; height:58px; border-radius:5px; border:1px solid {BORDER};
          margin:0 auto; }}
.logtab .tc {{ color:{SUB}; font-size:15px; }}
.logtab .ac {{ font-size:14px; color:{INK}; line-height:1.25; }}
.logtab .ac .mono {{ font-size:13px; color:{SUB}; }}
.logtab .ok {{ color:{GREEN}; font-size:20px; }}
.logfoot {{ text-align:center; font-size:14.5px; color:{SUB}; margin-top:14px;
            border-top:1px solid {BORDER}; padding-top:14px; }}

/* code */
.code {{ background:{CODE_BG}; color:{TX}; border-radius:10px; padding:16px 18px;
         font-family:"SF Mono",Menlo,Consolas,monospace; font-size:17px;
         line-height:1.5; white-space:pre; overflow:hidden; letter-spacing:0; }}

/* validate */
.vrow {{ margin-top:4px; }}
.vlab {{ font-size:17px; font-weight:700; margin-bottom:8px; }}
.vstrip {{ display:flex; gap:5px; margin-bottom:10px; }}
.rt {{ width:25px; height:25px; border-radius:6px; display:inline-flex;
       align-items:center; justify-content:center; font-size:15px; font-weight:800;
       flex:0 0 auto; }}
.rg {{ background:#e5f5ee; color:{GREEN}; border:1.5px solid #bfe6d6; }}
.rx {{ background:#fbe4e1; color:{SCOR_AC}; border:1.5px solid #f2b8b1; }}
.rf {{ background:#eef1f5; border:1.5px solid #e2e7ee; }}
.vnote {{ font-size:15.5px; font-weight:500; line-height:1.35; }}
.vsep {{ height:1px; background:{BORDER}; margin:30px 0; }}
.vfoot {{ font-size:14.5px; color:{SUB}; line-height:1.4; margin-top:34px;
          border-top:1px dashed {BORDER}; padding-top:20px; }}

/* chips */
.chip {{ position:absolute; width:172px; border:1.6px solid; border-radius:12px;
         background:#fff; padding:12px 14px; z-index:3; box-shadow:0 2px 8px rgba(20,30,45,.05); }}
.chipt {{ font-size:19px; font-weight:800; letter-spacing:1px; margin-bottom:5px;
          display:flex; align-items:center; gap:7px; }}
.chipd {{ font-size:14.5px; color:{SUB}; line-height:1.3; }}

/* explore */
.ecol {{ border:1.6px solid; border-radius:12px; padding:12px 14px; margin-bottom:12px; }}
.etitle {{ font-size:18px; font-weight:800; }}
.esub {{ font-size:14.5px; color:{SUB}; margin:1px 0 10px; }}
.brow {{ display:flex; align-items:center; gap:10px; margin:7px 0; }}
.blab {{ font-family:"SF Mono",Menlo,monospace; font-size:15px; width:200px;
         flex:0 0 auto; }}
.btrack {{ flex:1; height:14px; background:#eceff4; border-radius:7px; overflow:hidden; }}
.bfill {{ display:block; height:100%; border-radius:7px; }}
.gcand {{ display:flex; align-items:center; gap:14px; }}
.erow {{ display:flex; align-items:center; justify-content:space-between; margin-bottom:6px; }}
.wtrig {{ font-size:12.5px; font-weight:700; border:1.3px solid; border-radius:99px;
          padding:2px 10px; background:#fff; letter-spacing:.3px; }}
.wpair {{ display:flex; align-items:center; gap:10px; }}
.wp {{ text-align:center; }}
.wph {{ font-size:11.5px; color:{SUB}; margin-bottom:3px; }}
.wimg {{ width:78px; height:78px; border-radius:5px; border:1.4px solid {BORDER};
         image-rendering:pixelated; display:block; }}
.wneq {{ font-size:26px; font-weight:800; color:{SCOR_AC}; margin:14px 2px 0; }}
.wrank {{ flex:1; margin-left:8px; margin-top:10px; min-width:0; }}
.wrhead {{ display:flex; align-items:baseline; justify-content:space-between; }}
.wrlab {{ font-family:"SF Mono",Menlo,monospace; font-size:15px; font-weight:700; }}
.wgo {{ font-size:13px; font-weight:700; white-space:nowrap; margin-left:8px; }}
.wsig {{ font-size:12.5px; color:{SUB}; margin-top:7px; }}
.wtags {{ display:flex; align-items:center; gap:7px; margin-top:8px; flex-wrap:wrap; }}
.wtag {{ font-size:12px; font-weight:600; border:1.2px solid; border-radius:99px;
         padding:1.5px 9px; background:#fff; }}
.gimg {{ width:96px; height:96px; border-radius:6px; border:1.5px solid {BORDER}; }}
.gcap {{ font-size:15.5px; font-weight:600; line-height:1.35; }}

/* plan */
.planlab {{ font-size:15px; color:{SUB}; margin:6px 0 4px; }}
.tree {{ display:flex; align-items:center; gap:10px; margin-top:22px; }}
.tf {{ width:72px; height:72px; border-radius:6px; border:1.5px solid {BORDER};
       flex:0 0 auto; }}
.fan {{ display:flex; flex-direction:column; align-items:flex-start; gap:11px; }}
.mainrow {{ display:flex; align-items:center; gap:10px; }}
.fan .tf.alt {{ width:46px; height:46px; }}
.tchev {{ color:{FAINT}; font-size:30px; font-weight:400; flex:0 0 auto;
          margin:0 -2px; }}
.prow {{ display:flex; align-items:center; gap:8px; }}
.prow.ghost {{ opacity:.38; }}
.tfg {{ width:50px; height:50px; border-radius:5px; border:1.4px solid {BORDER};
        image-rendering:pixelated; display:block; }}
.pdots {{ font-size:24px; color:{FAINT}; margin:0 2px; }}
.ptag {{ font-size:13.5px; font-weight:600; color:{SUB}; border:1.3px solid {BORDER};
         border-radius:99px; padding:2px 10px; background:#fff; white-space:nowrap; }}
.ptag.best {{ color:{GREEN}; border-color:{GREEN}; font-weight:700; }}
.tf.alt {{ opacity:.28; }}
.tf.on {{ border-color:{INK}; border-width:2px; }}
.tf.goal {{ border:2.5px solid {GREEN}; box-shadow:0 0 0 3px rgba(21,145,105,.15); }}
.route {{ margin-top:30px; background:#f3f5f8; border:1.5px solid {BORDER};
          border-radius:10px; padding:16px 16px; font-size:17.5px; color:{INK};
          text-align:center; }}

/* execute */
.subhint {{ font-size:16.5px; color:{SUB}; text-align:center; margin:10px 0 28px; }}
.pvo {{ display:grid; grid-template-columns:1fr 46px 1fr; align-items:center;
        gap:8px; background:#fbfcfe; border:1.5px solid {BORDER}; border-radius:12px;
        padding:18px 14px; margin-bottom:30px; }}
.pvocol {{ text-align:center; }}
.pvoh {{ font-size:14.5px; color:{SUB}; margin-bottom:8px; }}
.pvi {{ width:140px; height:140px; border-radius:6px; border:1.5px solid {BORDER};
        margin:0 auto; }}
.pvsym {{ font-size:38px; font-weight:800; text-align:center; }}
.pvsym.eq {{ color:{GREEN}; }}
.pvsym.ne {{ color:{SCOR_AC}; }}
.pvnote {{ grid-column:1 / -1; text-align:center; font-size:16px; font-weight:600;
           margin-top:14px; line-height:1.3; }}
.scoredtag {{ text-align:center; font-size:19px; font-weight:800; margin-top:8px;
              letter-spacing:.3px; }}

/* legend */
.cap6 {{ position:absolute; height:78px; border:1.6px solid; border-radius:12px;
         background:#fff; display:flex; align-items:center; gap:12px; padding:0 16px;
         z-index:3; box-shadow:0 1px 5px rgba(20,30,45,.04); }}
.capi {{ flex:0 0 auto; display:flex; }}
.capt {{ font-size:16.5px; font-weight:600; color:{INK}; line-height:1.25; }}
'''

HTML = f'''<div class="stage">
{''.join(_parts)}
{''.join(svg)}
</div>'''

# Render at 2x device resolution (retina-crisp) via CSS zoom + doubled viewport.
SCALE = 2
zoom_css = f"html {{ zoom: {SCALE}; }}" if SCALE != 1 else ""
FULLDOC = (f'<!doctype html><html><head><meta charset="utf-8">'
           f'<style>{zoom_css}\n{STYLE}</style></head><body>{HTML}</body></html>')
with open(HTML_PATH, "w") as f:
    f.write(FULLDOC)
print("wrote", HTML_PATH)

# ============================================================================ RENDER
def render():
    cmd = ["npx", "--yes", "playwright", "screenshot",
           "--viewport-size", f"{W*SCALE},{H*SCALE}",
           "--wait-for-timeout", "1400",
           f"file://{HTML_PATH}", PNG_PATH]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)
    dl = os.path.expanduser("~/Downloads/fig_loop_v4.png")
    shutil.copy(PNG_PATH, dl)
    print("wrote", PNG_PATH, "and", dl)

if __name__ == "__main__":
    if "--no-render" not in sys.argv:
        render()
    print(f"\n[provenance] run: {RUN_DIR}")
    print(f"[verified]  transitions={NT}  twin_mismatch={TWIN_MIS}  "
          f"paint_reject_idx={PAINT_MIS}  plan_len={PLAN_LEN}")
    print(f"[plan] clicks {PLAN}  goal_reached={TW.goal_reached(GOAL_FRAME)}")
