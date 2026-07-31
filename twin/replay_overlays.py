"""Visual replay — the four TWIN primitives, recomputed on the real env.

For a finished Codex run this reconstructs ``model.py`` at each action from
codex's session rollout (its ``apply_patch`` history), then recomputes and
renders, per action:

  * validate      cells the twin mispredicted vs reality (the counterexamples)
  * plan          the shortest action path the twin plots (MPC)
  * explore       dynamics-uncertainty hotspots (active learning)
  * goal-belief   the win the twin imagines (a reachable goal_reached==True state)

plus the headline figure: the ``goal_reached`` predicate EVOLVING across the run
— the reward model learning itself. Writes ``<ws>/visual_replay.html``.

Best-effort and self-contained: if the codex rollout can't be found (e.g. a
non-codex run) it returns None and writes nothing, so it never breaks a run.
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os
import re
import types
from collections import deque

from .render import to_image

SCALE = 8
PRIM = [
    ("v", "validate", "mispredicted cells — the counterexamples that refine the model", "#c8452f", "consistency"),
    ("p", "plan", "shortest action path inside the twin (MPC)", "#2f6fd0", "control"),
    ("e", "explore", "dynamics-uncertainty hotspots — where to probe next", "#c1901a", "active learning"),
    ("g", "goal-belief", "the win the twin imagines: a reachable goal_reached==True state", "#2f9e5f", "reward model"),
]
# ARC-AGI-3 action space -> a glyph, so a step reads as a command not a bare "ACTION4".
GLYPH = {"ACTION1": "↑", "ACTION2": "↓", "ACTION3": "←", "ACTION4": "→",
         "ACTION5": "⏹", "ACTION6": "🖱", "ACTION7": "⎋"}


def _glyph(action: str) -> str:
    return GLYPH.get(action.split(":", 1)[0], "•")


def _tag(reason: str) -> str:
    r = (reason or "").lstrip()
    if r.upper().startswith("MODEL"):
        return "MODEL"
    if r.upper().startswith("PROBE"):
        return "PROBE"
    return ""


# --------------------------------------------------------------------------- reconstruction
def _find_rollout(run_dir: str) -> str | None:
    run_abs = os.path.abspath(run_dir).rstrip("/")
    for f in glob.glob(os.path.expanduser("~/.codex/sessions/**/*.jsonl"), recursive=True):
        try:
            first = json.loads(open(f).readline())
        except Exception:
            continue
        if first.get("type") == "session_meta":
            cwd = (first.get("payload") or {}).get("cwd", "").rstrip("/")
            if os.path.abspath(cwd) == run_abs:
                return f
    return None


def _find_block(lines: list[str], block: list[str], start: int = 0) -> int:
    if not block:
        return -1
    for i in range(start, len(lines) - len(block) + 1):
        if lines[i:i + len(block)] == block:
            return i
    return -1


def _apply_patch(cur: str, patch: str) -> str:
    """Apply one codex ``*** Begin Patch`` to model.py content (Add File = full
    replace; Update File = context hunks)."""
    body = patch.split("*** Begin Patch", 1)[-1].split("*** End Patch", 1)[0].splitlines()
    i = 0
    while i < len(body):
        line = body[i]
        if line.startswith("*** Add File:") and line.rstrip().endswith("model.py"):
            i += 1
            add = []
            while i < len(body) and not body[i].startswith("*** "):
                add.append(body[i][1:] if body[i].startswith("+") else body[i])
                i += 1
            return "\n".join(add)
        if line.startswith("*** Delete File:") and line.rstrip().endswith("model.py"):
            cur = ""; i += 1; continue
        if line.startswith("*** Update File:") and line.rstrip().endswith("model.py"):
            i += 1
            hunk = []
            while i < len(body) and not body[i].startswith("*** "):
                hunk.append(body[i]); i += 1
            lines = cur.split("\n")
            seg, segs = [], []
            for l in hunk:
                if l.startswith("@@"):
                    if seg:
                        segs.append(seg); seg = []
                else:
                    seg.append(l)
            if seg:
                segs.append(seg)
            pos = 0
            for s in segs:
                before = [l[1:] for l in s if l[:1] in (" ", "-")]
                after = [l[1:] for l in s if l[:1] in (" ", "+")]
                idx = _find_block(lines, before, pos) if before else -1
                if idx >= 0:
                    lines[idx:idx + len(before)] = after
                    pos = idx + len(after)
            cur = "\n".join(lines)
            continue
        i += 1
    return cur


def _reconstruct(run_dir: str) -> list[tuple[int, str]]:
    """Return [(action_index_at_edit, model_py_src)] from the codex rollout."""
    R = _find_rollout(run_dir)
    if not R:
        return []
    cur, action, versions = "", 0, []
    for l in open(R):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if d.get("type") != "response_item":
            continue
        inp = (d.get("payload") or {}).get("input", "") or ""
        if "submit.py" in inp and "ACTION" in inp:
            action += inp.count("submit.py")
        patch = None
        m = re.search(r'const patch = ("(?:[^"\\]|\\.)*")', inp, re.S)
        if m:
            try:
                patch = json.loads(m.group(1))
            except Exception:
                patch = None
        elif "*** Begin Patch" in inp:
            patch = inp
        if patch and "*** Begin Patch" in patch and "model.py" in patch:
            cur = _apply_patch(cur, patch)
            versions.append((action, cur))
    return versions


# --------------------------------------------------------------------------- overlays
def _exec_twin(src: str, run_dir: str):
    m = types.ModuleType("twin_v")
    m.__dict__["__file__"] = os.path.join(run_dir, "model.py")
    try:
        exec(compile(src, "model.py", "exec"), m.__dict__)
        return m if hasattr(m, "step") and hasattr(m, "goal_reached") else None
    except Exception:
        return None


def _mismatch(pred, real):
    H = min(len(pred), len(real))
    return [(x, y) for y in range(H) for x in range(min(len(pred[y]), len(real[y])))
            if pred[y][x] != real[y][x]]


def _hotspots(mod, trans_prefix, window=40):
    hot: set = set()
    for t in trans_prefix[-window:]:
        try:
            pred = mod.step([r[:] for r in t["prev"]], t["action"])
        except Exception:
            continue
        nxt = t["next"]
        for y in range(min(len(pred), len(nxt))):
            for x in range(min(len(pred[y]), len(nxt[y]))):
                if pred[y][x] != nxt[y][x]:
                    hot.add((x, y))
    return hot


def _candidate_actions(grid):
    acts = ["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5"]
    cells: dict = {}
    for y, row in enumerate(grid):
        for x, c in enumerate(row):
            if c:
                cells.setdefault(c, []).append((x, y))
    for _, pts in cells.items():
        xs = sorted(p[0] for p in pts); ys = sorted(p[1] for p in pts)
        for p in {(xs[0], ys[0]), (xs[-1], ys[-1]), (xs[len(xs) // 2], ys[len(ys) // 2])}:
            acts.append("ACTION6:%d,%d" % p)
    return acts


def _plan_path(mod, grid, acts=None, budget=4000, depth=8):
    """BFS inside the twin to a goal_reached state; return the shortest action
    path (list of action strings), or [] if none within the horizon. This is the
    plan the twin would execute (MPC) — for directional games it's a sequence of
    ACTION1..5, for click games it may contain ACTION6:x,y."""
    key = lambda g: tuple(tuple(r) for r in g)
    try:
        if mod.goal_reached([r[:] for r in grid]):
            return []
    except Exception:
        return []
    acts = acts or _candidate_actions(grid)
    seen, q, nodes = {key(grid)}, deque([(grid, [])]), 0
    while q and nodes < budget:
        g, pth = q.popleft()
        if len(pth) >= depth:
            continue
        for a in acts:
            try:
                ng = mod.step([r[:] for r in g], a)
            except Exception:
                continue
            nodes += 1
            k = key(ng)
            if k in seen:
                continue
            seen.add(k)
            try:
                if mod.goal_reached(ng):
                    return pth + [a]
            except Exception:
                pass
            q.append((ng, pth + [a]))
    return []


def _plan_overlay(mod, grid, path):
    """Draw the plan ON the real board: roll the plan forward inside the twin and
    paint the cells it changes at each step (opacity ramps along the path), then
    connect the waypoints and number them — the MPC plan made visible on the env."""
    from collections import Counter
    from PIL import Image, ImageDraw
    base = to_image(grid, scale=SCALE).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    flat = [c for row in grid for c in row]
    bg = Counter(flat).most_common(1)[0][0] if flat else 0
    cur, waypoints, n = [r[:] for r in grid], [], max(1, len(path))
    LOCAL = 12  # <= this many non-bg cells changed => a localized piece/token, safe to paint
    for k, a in enumerate(path):
        try:
            nxt = mod.step([r[:] for r in cur], a)
        except Exception:
            break
        changed, arrival = [], []
        for y in range(min(len(nxt), len(cur))):
            for x in range(min(len(nxt[y]), len(cur[y]))):
                if nxt[y][x] != cur[y][x]:
                    changed.append((x, y))
                    if nxt[y][x] != bg:
                        arrival.append((x, y))
        pts = arrival or changed
        if not pts:
            cur = nxt
            continue
        # fade FORWARD along the plan: step 1 boldest, later steps fainter.
        frac = k / n
        alpha_box = int(150 - 95 * frac)
        if arrival and len(arrival) <= LOCAL:
            # localized move: paint the piece that arrived (one faded box per step)
            for (x, y) in arrival:
                d.rectangle([x * SCALE, y * SCALE, x * SCALE + SCALE - 1, y * SCALE + SCALE - 1],
                            fill=(45, 120, 240, alpha_box))
            mark = arrival
        else:
            # diffuse / whole-board change: DO NOT flood the env; just place the
            # numbered waypoint at the change centroid so the plan still reads.
            mark = pts
        cx = sum(p[0] for p in mark) / len(mark) * SCALE + SCALE / 2
        cy = sum(p[1] for p in mark) / len(mark) * SCALE + SCALE / 2
        waypoints.append((cx, cy, k + 1, alpha_box))
        cur = nxt
    if len(waypoints) >= 2:
        d.line([(w[0], w[1]) for w in waypoints], fill=(20, 78, 200, 165), width=2)
    for (cx, cy, num, a) in waypoints:
        r = SCALE * 0.85
        mA = min(240, a + 70)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(20, 78, 200, mA), outline=(255, 255, 255, 235))
        d.text((cx - 2 - (2 if num > 9 else 0), cy - 4), str(num), fill=(255, 255, 255, 255))
    return _b64(Image.alpha_composite(base, lay))


def _region_cap(grid):
    """The most cells an overlay may fill before it counts as a whole-board flood
    rather than a localized piece/region. Scales with board area, capped absolute."""
    W = len(grid[0]) if grid else 0
    return max(24, min(120, (W * len(grid)) // 8))


def _paint_region(d, pts, fill, outline_rgba):
    """Paint a set of cells honestly: box each cell if the region is localized;
    if it is a broad divergence, outline its bounding box and paint a sparse
    sample instead of recolouring the whole env."""
    pts = sorted(pts)
    if not pts:
        return
    for (x, y) in pts:
        d.rectangle([x * SCALE, y * SCALE, x * SCALE + SCALE - 1, y * SCALE + SCALE - 1],
                    fill=fill, outline=outline_rgba)


def _paint_diffuse(d, pts, box_fill, outline_rgba, cap):
    """A broad region: outline its bounding box, then paint only a sparse sample
    so the env stays readable (never a solid whole-board flood)."""
    pts = sorted(pts)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    d.rectangle([min(xs) * SCALE, min(ys) * SCALE, (max(xs) + 1) * SCALE - 1, (max(ys) + 1) * SCALE - 1],
                outline=outline_rgba, width=3)
    step = max(1, len(pts) // cap)
    for (x, y) in pts[::step]:
        d.rectangle([x * SCALE, y * SCALE, x * SCALE + SCALE - 1, y * SCALE + SCALE - 1], fill=box_fill)


def _explore_overlay(mod, grid, hot, seen, acts):
    """Explore made visual (active learning / value of information).
    Priority 1 — DYNAMICS GAPS: cells the twin recently mispredicted, painted
    red-hot; that is where a probe refines the model. Priority 2 (twin already
    consistent here) — the NOVELTY FRONTIER: where an untried action would move
    the board into a not-yet-seen state. For click games the frontier is the
    click POINT (a dot); for token games it is the few cells that would change.
    Never floods: a diffuse / whole-board effect is shown by its bounding box or
    a compact centroid marker, not by recolouring the env.
    Returns (b64, n_cells, kind) with kind in {gap, frontier, none}."""
    from PIL import Image, ImageDraw
    base = to_image(grid, scale=SCALE).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cap = _region_cap(grid)
    DOT = SCALE * 0.7

    # ---- Priority 1: dynamics gaps (red-hot uncertainty) ----
    if hot:
        pts = sorted(hot)
        if len(pts) <= cap:
            _paint_region(d, pts, (235, 120, 40, 165), (255, 235, 210, 150))
        else:
            _paint_diffuse(d, pts, (235, 120, 40, 110), (235, 120, 40, 225), cap)
        return _b64(Image.alpha_composite(base, lay)), len(pts), "gap"

    # ---- Priority 2: novelty frontier (value of a probe) ----
    key = lambda g: tuple(tuple(r) for r in g)
    acts = acts or _candidate_actions(grid)
    marked, dots, novel = set(), [], 0
    for a in acts:
        try:
            nxt = mod.step([r[:] for r in grid], a)
        except Exception:
            continue
        if nxt == grid or key(nxt) in seen:
            continue
        novel += 1
        changed = [(x, y) for y in range(min(len(nxt), len(grid)))
                   for x in range(min(len(nxt[y]), len(grid[y])))
                   if nxt[y][x] != grid[y][x]]
        clk = _click(a)
        if clk is not None:
            dots.append(clk)                       # click game: mark WHERE to probe
        elif 0 < len(changed) <= cap:
            marked.update(changed)                 # localized move: the cells a probe reveals
        elif changed:                              # diffuse effect: one centroid marker, no flood
            cx = sum(p[0] for p in changed) / len(changed)
            cy = sum(p[1] for p in changed) / len(changed)
            dots.append((int(round(cx)), int(round(cy))))
    if len(marked) > cap:                          # overlapping localized frontiers can't blob out
        marked = set(sorted(marked)[:cap])
    for (x, y) in marked:
        d.rectangle([x * SCALE, y * SCALE, x * SCALE + SCALE - 1, y * SCALE + SCALE - 1],
                    fill=(240, 190, 30, 120))
    seen_dot = set()
    for (x, y) in dots:
        if (x, y) in seen_dot:
            continue
        seen_dot.add((x, y))
        cx, cy = x * SCALE + SCALE / 2, y * SCALE + SCALE / 2
        d.ellipse([cx - DOT, cy - DOT, cx + DOT, cy + DOT], fill=(240, 190, 30, 150),
                  outline=(255, 255, 255, 220))
    n = len(marked) + len(seen_dot)
    return _b64(Image.alpha_composite(base, lay)), n, ("frontier" if novel else "none")


def _validate_overlay(grid, mis):
    """The consistency check made visual: the cells where the twin's prediction
    differed from what the env actually did — the counterexamples that refine the
    model. Localized mismatches are boxed in red; a broad divergence is shown by
    its bounding box plus a sparse sample, never a whole-board flood. An empty
    mismatch (the twin was exactly right) returns the clean board."""
    from PIL import Image, ImageDraw
    base = to_image(grid, scale=SCALE).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    if mis:
        cap = _region_cap(grid)
        if len(mis) <= cap:
            _paint_region(d, mis, (210, 45, 45, 175), (255, 230, 230, 160))
        else:
            _paint_diffuse(d, mis, (210, 45, 45, 110), (210, 45, 45, 230), cap)
    return _b64(Image.alpha_composite(base, lay))


def _imagined_goal(mod, grid, budget=2500):
    key = lambda g: tuple(tuple(r) for r in g)
    try:
        if mod.goal_reached([r[:] for r in grid]):
            return grid
    except Exception:
        return None
    acts = _candidate_actions(grid)
    seen, q, nodes = {key(grid)}, deque([grid]), 0
    while q and nodes < budget:
        g = q.popleft()
        for a in acts:
            try:
                ng = mod.step([r[:] for r in g], a)
            except Exception:
                continue
            nodes += 1
            k = key(ng)
            if k in seen:
                continue
            seen.add(k)
            try:
                if mod.goal_reached(ng):
                    return ng
            except Exception:
                pass
            q.append(ng)
    return None


def _click(a):
    if a.startswith("ACTION6:"):
        try:
            x, y = (int(v) for v in a.split(":", 1)[1].split(","))
            return (x, y)
        except Exception:
            return None
    return None


def _b64(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _overlay(grid, cells, rgba):
    from PIL import Image, ImageDraw
    base = to_image(grid, scale=SCALE).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for (x, y) in cells:
        d.rectangle([x * SCALE, y * SCALE, x * SCALE + SCALE - 1, y * SCALE + SCALE - 1], fill=rgba)
    return _b64(Image.alpha_composite(base, lay))


def _markers(grid, pts, rgba):
    from PIL import ImageDraw
    base = to_image(grid, scale=SCALE).convert("RGBA")
    d = ImageDraw.Draw(base)
    for i, (x, y) in enumerate(pts):
        cx, cy = x * SCALE + SCALE // 2, y * SCALE + SCALE // 2
        d.ellipse([cx - SCALE, cy - SCALE, cx + SCALE, cy + SCALE], outline=rgba, width=2)
        d.text((cx - 2, cy - 4), str(i + 1), fill=rgba)
    return _b64(base)


def _goal_img(state):
    if state is None:
        return None
    from PIL import ImageDraw
    img = to_image(state, scale=SCALE).convert("RGBA")
    d = ImageDraw.Draw(img)
    W, Hh = img.size
    for w in range(3):
        d.rectangle([w, w, W - 1 - w, Hh - 1 - w], outline=(60, 200, 90, 255))
    return _b64(img)


def _goal_body(src):
    m = re.search(r"def goal_reached\(.*?\n(.*?)(\n\ndef |\Z)", src, re.S)
    return (m.group(0) if m else "").strip()


# --------------------------------------------------------------------------- build
def build_visual_replay(ws: str, scale: int = SCALE, max_frames: int | None = None,
                        out_path: str | None = None, plan_budget: int = 4000, plan_depth: int = 8,
                        goal_budget: int = 2500, hot_window: int = 40) -> tuple[int, int] | None:
    """Build ``<ws>/visual_replay.html``. Returns (n_frames, n_goal_versions), or
    None if transitions are unavailable.

    If the codex rollout is missing (e.g. a golden run whose session was pruned)
    it falls back to the run's final ``model.py`` for every frame — the four
    primitives still render on the real env, only the ``goal_reached`` rewrite
    history is unavailable. ``max_frames`` evenly samples long runs (keeping the
    first and last); ``scale`` sets the board render resolution."""
    global SCALE
    SCALE = scale
    tpath = os.path.join(ws, "transitions.jsonl")
    if not os.path.exists(tpath):
        return None
    versions = _reconstruct(ws)
    reconstructed = bool(versions)
    if not versions:
        mp = os.path.join(ws, "model.py")
        if not os.path.exists(mp):
            return None
        versions = [(0, open(mp).read())]
    trans_all = [json.loads(l) for l in open(tpath) if l.strip()]
    if max_frames and len(trans_all) > max_frames:
        stepf = len(trans_all) / max_frames
        keep = sorted(set([int(k * stepf) for k in range(max_frames)] + [0, len(trans_all) - 1]))
    else:
        keep = list(range(len(trans_all)))
    trans = trans_all
    # the agent's own submitted command per step: action + MODEL/PROBE + reason
    reasons: dict = {}
    apath = os.path.join(ws, "state", "actions.jsonl")
    if os.path.exists(apath):
        for l in open(apath):
            try:
                d = json.loads(l)
                reasons[int(d.get("step", -1))] = d.get("reason", "") or ""
            except Exception:
                pass
    act_space = sorted({t["action"] for t in trans if t.get("action", "").startswith("ACTION")}) or None

    def src_at(i):
        s = ""
        for a, v in versions:
            if a <= i + 1:
                s = v
        return s

    _k = lambda g: tuple(tuple(r) for r in g)
    seen: set = set()
    mod_cache: dict = {}
    rows, last_goal = [], None
    for i in keep:
        t = trans[i]
        prev, action, nxt = t["prev"], t["action"], t["next"]
        before = _b64(to_image(prev, scale=SCALE))   # the real env, this action's input
        after = _b64(to_image(nxt, scale=SCALE))      # the real env, this action's result
        src = src_at(i)
        if src not in mod_cache:
            mod_cache[src] = _exec_twin(src, ws)
        mod = mod_cache[src]
        v = p = e = g = None
        nv = ne = 0
        ekind = "none"
        plan_glyphs, goal_now = [], None
        if mod:
            try:
                pred = mod.step([r[:] for r in prev], action)
                mis = _mismatch(pred, nxt)
                nv = len(mis)
                v = _validate_overlay(nxt, mis)
            except Exception:
                v = _validate_overlay(nxt, [])
            path = _plan_path(mod, prev, acts=act_space, budget=plan_budget, depth=plan_depth)
            plan_glyphs = [_glyph(a) for a in path]
            p = _plan_overlay(mod, prev, path) if path else _overlay(prev, [], (0, 0, 0, 0))
            hot = _hotspots(mod, trans[: i + 1], window=hot_window)
            e, ne, ekind = _explore_overlay(mod, prev, hot, seen, act_space)
            g = _goal_img(_imagined_goal(mod, nxt, budget=goal_budget))
            try:
                goal_now = bool(mod.goal_reached([r[:] for r in nxt]))
            except Exception:
                goal_now = None
        seen.add(_k(prev)); seen.add(_k(nxt))
        gb = _goal_body(src_at(i))
        changed = bool(gb) and gb != last_goal
        if changed:
            last_goal = gb
        reason = reasons.get(i, "")
        rows.append(dict(i=i, action=action, glyph=_glyph(action), tag=_tag(reason),
                         reason=reason, before=before, after=after,
                         v=v, p=p, e=e, g=g, nv=nv, ne=ne, ekind=ekind,
                         plan=plan_glyphs, goal_now=goal_now,
                         changed=changed, code=gb if changed else None,
                         goal_full=_goal_body(src_at(i))))

    html = _render_html(rows, reconstructed)
    dest = out_path or os.path.join(ws, "visual_replay.html")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "w") as f:
        f.write(html)
    return len(rows), sum(1 for r in rows if r["changed"])


def _esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _render_html(rows, reconstructed=True):
    evo = [r for r in rows if r["changed"]]

    def evo_cell(r, idx):
        thumb = (f'<div class="evimg"><img src="{r["g"]}"><span class="vtag">imagined&nbsp;win</span></div>'
                 if r["g"] else "")
        code = (r["code"] or "").strip()[:1200]
        return (f'<div class="gver"><div class="ghead"><span class="gnum">rewrite&nbsp;{idx + 1}</span>'
                f'<span>@ action {r["i"]:02d}</span></div>'
                f'<div class="gbody">{thumb}<pre>{_esc(code)}</pre></div></div>')

    evo_html = ('<div class="gtimeline">' + "".join(evo_cell(r, i) for i, r in enumerate(evo)) + "</div>") \
        if evo else '<p class="sub">(no goal rewrites captured)</p>'

    frames = [dict(i=r["i"], action=r["action"], glyph=r["glyph"], tag=r["tag"],
                   reason=r["reason"], before=r["before"], after=r["after"],
                   v=r["v"], p=r["p"], e=r["e"], g=r["g"],
                   nv=r["nv"], ne=r["ne"], ekind=r["ekind"], plan=r["plan"], goal_now=r["goal_now"],
                   changed=r["changed"], code=(r["goal_full"] or "")) for r in rows]
    data = json.dumps(frames).replace("<", "\\u003c")
    total = len(rows)
    if reconstructed:
        lede = ("Click through every action on the <b>real</b> game. Each step shows the agent's actual "
                "command, and the four primitives recomputed on the board — the twin's "
                "<code>goal_reached</code> reward sharpening as it goes.")
        evo_head = (f'The agent rewrote <code>goal_reached</code> <b>{len(evo)}</b> times — from a trivial '
                    f'<code>return False</code> toward the true win condition. The '
                    f'<span style="color:#2f9e5f;font-weight:600">imagined win</span> is shown where the '
                    f'twin can reach a state its predicate accepts.')
    else:
        lede = ("Click through the recorded run on the <b>real</b> game. Each step shows the agent's actual "
                "command and the four primitives recomputed on the board by the twin's final "
                "<code>model.py</code>.")
        evo_head = ("The twin's final <code>goal_reached</code> — the reward it learned for this game. "
                    "(This run's rewrite history was not recorded, so only the final predicate is shown.)")

    return '<meta charset="utf-8">\n' + _CSS + f'''<div class="wrap">
<header>
  <div class="eyebrow">TWIN · visual replay</div>
  <h1>Step through a world model as it plays</h1>
  <p class="lede">{lede}</p>
  <div class="legend"><span>🟥 <b>validate</b> consistency</span><span>🟦 <b>plan</b> control</span><span>🟨 <b>explore</b> active learning</span><span>🟩 <b>goal-belief</b> reward model</span></div>
</header>

<section class="player">
  <div class="cmd" id="cmd"></div>
  <div class="transition" id="transition"></div>
  <div class="planbar"><span class="pslabel">twin&#39;s plan · MPC</span><div class="planstrip" id="planstrip"></div></div>
  <div class="tiles" id="tiles"></div>
  <div class="goalcode" id="goalcode"></div>
  <div class="controls">
    <button id="prev" class="nav" title="previous (←)">◀</button>
    <button id="play" class="play">▶ Play</button>
    <button id="next" class="nav" title="next (→)">▶</button>
    <span class="counter" id="counter">00 / 00</span>
    <input type="range" id="scrub" min="0" value="0">
  </div>
  <div class="dots" id="dots"></div>
  <p class="hint">← → to step · space to play/pause · click a tick to jump · a red tick = the twin rewrote its reward there</p>
</section>

<section class="evo">
  <h2>The reward model{', learning itself' if reconstructed else ''}</h2>
  <p class="sub">{evo_head}</p>
  {evo_html}
</section>
</div>
<script>const FRAMES={data};const TOTAL={total};{_JS}</script>'''


_JS = r"""
const $=id=>document.getElementById(id);
let cur=0, playing=false, timer=null;
function esc(s){const d=document.createElement('div');d.textContent=s||'';return d.innerHTML;}
function tile(src,label,prin,color,status,empty){
  const body = src ? `<img src="${src}">` : `<div class="ph">—</div>`;
  return `<figure${empty?' class="empty"':''}>${body}<figcaption><span class="dot" style="background:${color}"></span><b>${label}</b> <span class="prin">${prin}</span><em>${status}</em></figcaption></figure>`;
}
function render(){
  const f=FRAMES[cur];
  const badge = f.tag ? `<span class="badge ${f.tag}">${f.tag}</span>` : '';
  const won = f.goal_now ? '<span class="win">goal ✓</span>' : '';
  $('cmd').innerHTML =
    `<div class="cmdhead"><span class="glyph">${f.glyph}</span><span class="acode">${f.action}</span>${badge}${won}</div>`+
    `<p class="reason">${esc(f.reason)||'<span class=\"muted\">(no reason recorded for this step)</span>'}</p>`;
  $('transition').innerHTML =
    `<figure class="tframe"><img src="${f.before}"><figcaption>before</figcaption></figure>`+
    `<div class="tarrow"><span class="tg">${f.glyph}</span><span class="ta">${f.action}</span></div>`+
    `<figure class="tframe"><img src="${f.after}"><figcaption>now${f.goal_now?' · goal ✓':''}</figcaption></figure>`;
  const vstat = f.nv>0 ? `${f.nv} mispredicted cell${f.nv>1?'s':''} — the counterexamples that refine the twin` : 'twin matched reality — 0 counterexamples';
  const pstat = f.plan.length ? `${f.plan.length}-step path painted on the board — the twin's MPC route to a goal` : 'no plan reaches a goal within the horizon';
  const estat = f.ekind==='gap' ? `${f.ne} dynamics-uncertainty cell${f.ne>1?'s':''} — the twin is wrong here, probe to fix`
              : f.ekind==='frontier' ? `${f.ne} cells on the novelty frontier — untried outcomes worth probing`
              : 'nothing to explore — twin is exact and every outcome here is already seen';
  const gstat = f.g ? 'a reachable goal_reached==True state the twin imagines' : 'no win reachable under the current reward yet';
  let t='';
  t+=tile(f.v,'validate','consistency','#c8452f',vstat,false);
  t+=tile(f.p,'plan','control','#2f6fd0',pstat,false);
  t+=tile(f.e,'explore','active learning','#c1901a',estat,false);
  t+=tile(f.g,'goal-belief','reward model','#2f9e5f',gstat,!f.g);
  $('tiles').innerHTML=t;
  $('planstrip').innerHTML = f.plan.length
    ? f.plan.map(g=>`<span class="pg">${g}</span>`).join('<span class="parr">›</span>')
    : '<span class="pg none">— no plan within horizon —</span>';
  $('goalcode').className='goalcode'+(f.changed?' changed':'');
  $('goalcode').innerHTML =
    `<div class="gclabel">${f.changed?'▸ the twin rewrote <code>goal_reached</code> at this step':'current reward hypothesis · <code>goal_reached</code>'}</div>`+
    `<pre>${esc(f.code)}</pre>`;
  $('counter').textContent = String(f.i).padStart(2,'0')+' / '+String(TOTAL-1).padStart(2,'0');
  $('scrub').value=cur;
  document.querySelectorAll('#dots .tick').forEach((d,idx)=>{d.className='tick'+(idx===cur?' on':'')+(FRAMES[idx].changed?' rw':'');});
}
function go(n){cur=Math.max(0,Math.min(TOTAL-1,n));render();}
function play(){
  playing=!playing;$('play').innerHTML=playing?'⏸ Pause':'▶ Play';
  if(playing){timer=setInterval(()=>{cur>=TOTAL-1?go(0):go(cur+1);},950);}else{clearInterval(timer);}
}
document.addEventListener('keydown',e=>{
  if(e.key==='ArrowRight'){go(cur+1);}
  else if(e.key==='ArrowLeft'){go(cur-1);}
  else if(e.key===' '){e.preventDefault();play();}
});
$('dots').innerHTML=FRAMES.map((f,idx)=>`<span class="tick${f.changed?' rw':''}" data-i="${idx}"></span>`).join('');
$('dots').querySelectorAll('.tick').forEach(d=>d.addEventListener('click',()=>go(+d.dataset.i)));
$('scrub').max=TOTAL-1;
$('prev').onclick=()=>go(cur-1);$('next').onclick=()=>go(cur+1);$('play').onclick=play;
$('scrub').oninput=e=>go(+e.target.value);
render();
"""


_CSS = """<style>
:root{--ink:#1a1f26;--ink2:#5b6572;--line:#e5e8ec;--bg:#fbfcfd;--card:#fff;--accent:#17607d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:0 24px 80px}
header{padding:52px 0 8px}
.eyebrow{font-size:12px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:var(--accent)}
h1{font-size:clamp(26px,3.6vw,38px);line-height:1.08;letter-spacing:-.02em;margin:14px 0 0;font-weight:680}
.lede{font-size:17px;color:var(--ink2);max-width:700px;margin:14px 0 0}
.lede b,.lede code{color:var(--ink)}
h2{font-size:22px;letter-spacing:-.01em;margin:12px 0 4px;font-weight:660}
.sub{color:var(--ink2);margin:2px 0 18px}
code{font-family:"SF Mono",ui-monospace,Menlo,monospace;font-size:.85em;background:#eef1f4;color:#17506a;padding:.1em .4em;border-radius:4px}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:16px 0 0;font-size:13px;color:var(--ink2)}
.legend b{color:var(--ink)}

/* ---- interactive player ---- */
.player{margin:26px 0 8px;border:1px solid var(--line);border-radius:16px;background:var(--card);padding:22px 22px 18px;box-shadow:0 2px 10px rgba(20,30,45,.05)}
.cmd{display:flex;flex-direction:column;gap:6px;padding-bottom:14px;border-bottom:1px solid var(--line)}
.cmdhead{display:flex;align-items:center;gap:12px}
.glyph{font-size:34px;line-height:1;width:52px;height:52px;display:flex;align-items:center;justify-content:center;background:#f1f4f7;border:1px solid var(--line);border-radius:12px}
.acode{font:700 20px/1 "SF Mono",ui-monospace,Menlo,monospace;letter-spacing:.02em;color:var(--ink)}
.badge{font-size:11px;font-weight:800;letter-spacing:.08em;padding:4px 9px;border-radius:20px}
.badge.MODEL{background:#e5eefc;color:#1c4f9c}
.badge.PROBE{background:#fbf0d9;color:#95651a}
.win{background:#e6f4ec;color:#1c7a45;font-size:12px;font-weight:700;padding:4px 10px;border-radius:20px}
.reason{margin:0;color:var(--ink2);font-size:14.5px;max-width:820px}
.reason .muted{color:#aeb6c0}

.transition{display:flex;align-items:center;justify-content:center;gap:18px;margin:18px 0 4px;flex-wrap:wrap}
.tframe{margin:0;text-align:center}
.tframe img{width:230px;height:230px;image-rendering:pixelated;border:1px solid var(--line);border-radius:12px;background:#f4f6f8}
.tframe figcaption{font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2);margin-top:8px}
.tarrow{display:flex;flex-direction:column;align-items:center;gap:2px;color:var(--accent)}
.tarrow .tg{font-size:30px;line-height:1}
.tarrow .ta{font:600 11px/1 "SF Mono",ui-monospace,Menlo,monospace;color:var(--ink2)}
.planbar{display:flex;align-items:center;gap:12px;margin:16px 0 4px;flex-wrap:wrap}
.pslabel{font-size:10px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:#2f6fd0}
.planstrip{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.pg{min-width:30px;height:30px;padding:0 6px;display:inline-flex;align-items:center;justify-content:center;font-size:17px;background:#eaf1fd;border:1px solid #cbdcf6;border-radius:8px;color:#1c4f9c}
.pg.none{color:#9aa3ad;background:#f4f6f8;border-color:var(--line);font-size:12px;letter-spacing:.03em}
.parr{color:#b7c4d6;font-size:14px}

.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0 4px}
.tiles figure{margin:0;display:flex;flex-direction:column}
.tiles img,.tiles .ph{width:100%;aspect-ratio:1/1;image-rendering:pixelated;border:1px solid var(--line);border-radius:10px;background:#f4f6f8}
.tiles .ph{display:flex;align-items:center;justify-content:center;color:#c3cad3;font-size:26px}
.tiles figure.empty img,.tiles figure.empty .ph{opacity:.55}
.tiles figcaption{font-size:11.5px;margin-top:8px;line-height:1.35}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;vertical-align:middle;margin-right:5px}
.tiles b{font-size:12.5px}
.prin{font-size:9.5px;color:#8a94a1;text-transform:uppercase;letter-spacing:.05em}
.tiles figcaption em{display:block;color:var(--ink2);font-style:normal;margin-top:3px}

.goalcode{margin-top:16px;border:1px solid var(--line);border-radius:10px;overflow:hidden}
.goalcode.changed{border-color:#8fd3ab;box-shadow:0 0 0 1px #8fd3ab}
.gclabel{font-size:12px;color:var(--ink2);padding:8px 12px;background:#f5f7f9}
.goalcode.changed .gclabel{background:#eef8f2;color:#1c7a45;font-weight:600}
.goalcode pre{margin:0;border-radius:0}

.controls{display:flex;align-items:center;gap:12px;margin:20px 0 0}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--card);border-radius:9px;padding:8px 12px;color:var(--ink)}
button:hover{background:#f1f4f7}
button.play{background:var(--ink);color:#fff;border-color:var(--ink);font-weight:600;min-width:96px}
button.play:hover{background:#000}
.nav{min-width:44px;font-size:13px}
.counter{font:600 13px/1 "SF Mono",ui-monospace,Menlo,monospace;color:var(--ink2);font-variant-numeric:tabular-nums}
#scrub{flex:1;accent-color:var(--accent)}
.dots{display:flex;gap:3px;margin-top:14px;flex-wrap:wrap}
.tick{width:12px;height:12px;border-radius:3px;background:#e3e7ec;cursor:pointer;transition:transform .1s}
.tick:hover{transform:scale(1.25)}
.tick.on{background:var(--accent)}
.tick.rw{background:#5cbf8a}
.tick.rw.on{background:#1c7a45}
.hint{font-size:12px;color:#9aa3ad;margin:12px 0 0}

/* ---- reward-model evolution ---- */
.evo{margin-top:44px}
.gtimeline{display:flex;flex-direction:column;gap:14px;margin-top:8px}
.gver{border:1px solid var(--line);border-left:3px solid #2f9e5f;border-radius:10px;background:var(--card);overflow:hidden;box-shadow:0 1px 2px rgba(20,30,45,.04)}
.ghead{display:flex;gap:12px;align-items:center;padding:9px 14px;background:#f2f8f4;font-size:13px;color:var(--ink2)}
.gnum{font-weight:700;color:#1c7a45}
.gbody{display:flex;gap:14px;padding:12px 14px;align-items:flex-start}
.gbody .evimg{line-height:0;text-align:center;flex:0 0 auto}
.gbody .evimg img{width:104px;height:104px;image-rendering:pixelated;border-radius:6px;box-shadow:0 0 0 2px #2f9e5f}
.gbody .vtag{display:block;font-size:10px;color:#2f9e5f;margin-top:4px}
.gbody pre{flex:1;margin:0;max-height:240px}
pre{overflow:auto;font:12px/1.5 ui-monospace,Menlo,monospace;background:#0f1720;color:#cfe0ec;padding:12px 14px;border-radius:8px;white-space:pre}

@media(max-width:680px){.tiles{grid-template-columns:repeat(2,1fr)}}
</style>"""
