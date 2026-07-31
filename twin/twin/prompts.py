"""Prompts/templates for TWIN — the world-model-as-code agent.

TWIN builds a *twin*: a learned, executable copy of the game (``model.py``) it
validates for free against observed transitions and plans against offline, so it
spends the fewest real game actions.

--------------------------------------------------------------------------------
THE METHOD — three primitives, each a named RL principle
--------------------------------------------------------------------------------
TWIN is model-based RL (Dyna): learn a world model as code, then plan in it. The
model is ``model.py`` — the transition T-hat (``step``) and the goal G-hat
(``goal_reached``) — learned by EXACT, ACTIVE learning at test time. ``ARC_UTILS``
(written into every run as ``arc_utils.py``) is perception + three verbs:

  perception   au.load_latest / au.load_prev / au.diff / au.find
  1. VALIDATE  au.validate(step)          # consistency: [] <=> twin reproduces ALL data
                                          #   == version-space membership (Mitchell / Angluin)
  2. PLAN      au.plan(grid,step,goal)    # control: shortest path in the model (Dyna / MPC)
  3. EXPLORE   au.explore(grid,step,goal) # the value-of-information query (active learning)

WHY exactly three, and why EXPLORE is one primitive. A scored action is only ever
worth spending to (a) EXECUTE knowledge you already have (a validated ``plan`` ->
``MODEL:``) or (b) BUY the one fact you cannot deduce for free (a probe chosen by
``explore`` -> ``PROBE:``). That is the exploit/explore split. ``explore`` is the
active-learning query — "what is the single most informative thing to probe next?"
— and it ROUTES by the bottleneck the twin itself reveals, so the agent never
guesses which wall it faces:
  * validate dirty  -> the wall is the DYNAMICS: return the (action x object)
    contexts the model is most wrong/uncertain about (active learning over T-hat;
    the old ``gaps``).
  * validate clean but no plan reaches a goal -> the wall is the GOAL: return
    novelty-scored reachable states as goal candidates, to drive-and-watch for a
    level-up = one-shot reward inference (sparse-reward exploration over G-hat; the
    old ``goal_scout``).
This folds the two strategies into ONE value-of-information primitive. ``critic``
and ``verify_goal`` stay cut (1 loss / 0 uses; archived, recoverable via git).

Evidence: ``validate`` 20,220x and ``plan`` 2,114x across the golden campaign; the
dynamics half of ``explore`` was re-validated when a wa30 re-run without it overran
Level 0 (95 actions vs 26 with it). See docs/what-really-works.html.

INTEGRITY (we are NOT cheating): the twin starts as an EMPTY ``model.py`` — zero
game knowledge — so everything it ever encodes is *learned from observed
transitions*. ``au.validate`` only ever replays ``transitions.jsonl`` (states the
agent itself caused); no helper reads the game source. The sandbox denylist
(``agent/workspace.py``) blocks reads of ``environment_files``/``ground_truth``,
and every run is leak-audited afterwards (``integrity.py``): a run whose
transcript contains a ground-truth source line is marked invalid.
"""

from ..agent.prompts import ARC_UTILS as _BASE_ARC_UTILS

ARC_UTILS = (
    _BASE_ARC_UTILS
    + '''

def load_transitions() -> list[dict]:
    """All observed transitions, oldest first: [{"prev": grid, "action": str, "next": grid}]."""
    out = []
    p = os.path.join(_D, "transitions.jsonl")
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def validate(step_fn: Callable[[Grid, str], Grid]) -> list[dict]:
    """Run step_fn on every observed transition; return mismatches
    [{"i", "action", "wrong_cells"}]. Empty list => your twin reproduces all data.
    FREE — test the simulator without spending a game action."""
    bad = []
    for i, t in enumerate(load_transitions()):
        pred = step_fn([r[:] for r in t["prev"]], t["action"])
        nxt = t["next"]
        wrong = 0
        for y in range(min(len(pred), len(nxt))):
            for x in range(min(len(pred[y]), len(nxt[y]))):
                if pred[y][x] != nxt[y][x]:
                    wrong += 1
        if wrong:
            bad.append({"i": i, "action": t["action"], "wrong_cells": wrong})
    return bad


def frames(scope: str = "level") -> list[dict]:
    """The CERTIFIED-NEGATIVE frames: every state you acted from where the level
    did NOT end. Entries are {"grid", "i", "action", "level"}, oldest first.

    Why they are certified: the harness logs a transition only when the action
    stayed inside the same level (a level-up drops the crossing pair), so every
    logged transition is the game telling you "prev was not solved". The frame
    the level DID end on is never logged, so no positive can hide in this set.

    scope="level" (default) keeps the level currently in play; "all" keeps the
    whole run."""
    trans = load_transitions()
    start = 0
    if scope == "level":
        for i in range(1, len(trans)):
            # Inside a level the log chains: next[i-1] IS prev[i]. The chain
            # breaks exactly where the harness dropped a crossing pair — a
            # level-up or a restart — so the last break opens the current level.
            if trans[i]["prev"] != trans[i - 1]["next"]:
                start = i
    return [{"grid": t["prev"], "i": i, "action": t["action"], "level": t.get("level")}
            for i, t in enumerate(trans) if i >= start]


def validate_goal(goal_fn: Callable[[Grid], bool], scope: str = "level") -> list[dict]:
    """Run goal_fn on every certified-negative frame; return the ones it wrongly
    accepts [{"i", "action", "why"}]. Empty list => your win-test agrees with
    every state you have actually seen. FREE — the goal-side twin of validate():
    validate() pins step to the data, this pins goal_reached to it.

    A hit is a proof of a bug, never a false alarm: goal_fn called a state
    "solved" that you acted from and the level went on. Planning against it makes
    plan() stop at a state that solves nothing, so every action on that route is
    wasted."""
    bad = []
    for f in frames(scope):
        try:
            hit = bool(goal_fn([r[:] for r in f["grid"]]))
        except Exception as exc:
            return [{"i": f["i"], "action": f["action"],
                     "why": f"goal_reached raised {type(exc).__name__}: {exc}"}]
        if hit:
            bad.append({"i": f["i"], "action": f["action"],
                        "why": f"goal_reached is True on the prev frame of transition "
                               f"{f['i']}, but the level did not end there"})
    return bad


def plan(grid: Grid, step_fn: Callable[[Grid, str], Grid], goal_fn: Callable[[Grid], bool], actions: list[str] | None = None, max_depth: int = 8, max_nodes: int = 20000) -> list[str] | None:
    """Offline breadth-first search over your twin to a goal_reached state.
    Returns the SHORTEST action list (e.g. ["ACTION2", "ACTION6:3,4"]) or None.
    FREE — searches the simulator only; spends no real game action. This is the
    fixed planner: you supply the learned model (step_fn, goal_fn); it searches.
    For click games, pass candidate clicks in `actions`
    (e.g. ["ACTION6:%d,%d" % (x, y) for (x, y) in candidates])."""
    from collections import deque
    if actions is None:
        actions = ["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION6"]

    def key(g):
        return tuple(tuple(r) for r in g)

    if goal_fn(grid):
        return []
    seen = {key(grid)}
    q = deque([(grid, [])])
    nodes = 0
    while q and nodes < max_nodes:
        g, path = q.popleft()
        if len(path) >= max_depth:
            continue
        for a in actions:
            ng = step_fn([r[:] for r in g], a)
            nodes += 1
            k = key(ng)
            if k in seen:
                continue
            seen.add(k)
            npath = path + [a]
            if goal_fn(ng):
                return npath
            q.append((ng, npath))
    return None


def _dynamics_gaps(step_fn: Callable[[Grid, str], Grid], top: int = 8) -> list[dict]:
    """Rank the (action x object-color) contexts your twin models WORST — a fast
    exploration/repair guide (validate() stays the exact gate). FREE — no game action.
    Each entry names where the twin MISPREDICTS (repair that color's rule first) or a
    rule confirmed by a single observation (worth one PROBE). Empty => nothing to chase;
    steer exploration and repairs by the top entry, fixing ONE object-color at a time."""
    from collections import defaultdict
    rows = defaultdict(lambda: {"total": 0, "mis": 0, "sigs": set(), "ex": None})
    for t in load_transitions():
        prev, action, nxt = t["prev"], t["action"], t["next"]
        abtn = action.split(":", 1)[0]   # aggregate clicks by button; coords are context
        try:
            pred = step_fn([r[:] for r in prev], action)
            ok = isinstance(pred, list) and len(pred) == len(nxt)
        except Exception:
            pred, ok = None, False
        changed = defaultdict(list)
        mis = set()
        for y in range(len(nxt)):
            rn = nxt[y]
            rp = prev[y] if y < len(prev) else []
            rpred = pred[y] if (ok and y < len(pred)) else None
            for x in range(len(rn)):
                pv = rp[x] if x < len(rp) else 0
                nv = rn[x]
                if pv != nv:
                    changed[pv].append((x, y)); changed[nv].append((x, y))
                predv = rpred[x] if (rpred is not None and x < len(rpred)) else None
                if rpred is None or predv != nv:
                    mis.add(pv); mis.add(nv)
        for c, cells in changed.items():
            if c == 0:                    # background is not an object
                continue
            r = rows[(abtn, c)]
            r["total"] += 1
            if c in mis:
                r["mis"] += 1
            xs = [p[0] for p in cells]; ys = [p[1] for p in cells]
            r["sigs"].add((min(8, len(cells)), max(xs) - min(xs), max(ys) - min(ys)))
            if r["ex"] is None:
                r["ex"] = (min(xs), min(ys))
    out = []
    for (action, c), r in rows.items():
        incon = len(r["sigs"])
        score = (r["mis"] / max(r["total"], 1)) * 2.0
        if r["mis"] and incon > 1:
            score += 0.6                   # mispredicts AND effects vary: needs a context split
        if r["mis"] == 0 and r["total"] == 1:
            score += 0.3                   # once-seen rule: confirm it generalizes
        if r["mis"] == 0 and incon > 1 and r["total"] >= 3:
            score += 0.4                   # mixed row: outcomes vary though the twin fits
        if score <= 0:
            continue
        if r["mis"] and incon > 1:
            hint = (f"twin MISPREDICTS color {c} under {action} ({r['mis']}/{r['total']}) with "
                    f"{incon} differing effects -> add a local-context feature to SPLIT its rule")
        elif r["mis"]:
            hint = f"twin MISPREDICTS color {c} under {action} ({r['mis']}/{r['total']}) -> its rule is wrong; repair it first"
        elif incon > 1 and r["total"] >= 3:
            hint = (f"color {c} under {action} shows {incon} differing effects over {r['total']} obs; "
                    "if your rule covers this with per-state cases, refactor to ONE rule "
                    "conditioned on a before-state feature that explains the split")
        else:
            hint = f"color {c} under {action} confirmed by only 1 obs -> PROBE once to check it generalizes"
        out.append({"action": action, "color": c, "at": r["ex"], "score": round(score, 2), "hint": hint})
    out.sort(key=lambda d: -d["score"])
    return out[:top]


def _goal_candidates(grid: Grid, step_fn: Callable[[Grid, str], Grid], actions: list[str] | None = None, max_depth: int = 14, max_nodes: int = 30000, top: int = 6) -> list[dict]:
    """When your twin VALIDATES but you cannot find the goal: search the twin for
    reachable states that look like PROGRESS, then go visit them. FREE — simulator only.
    BFS from `grid`; every reachable state is scored on goal-likeness signals:
      color_gone   an object color vanishes entirely (consumed / completed)
      color_new    a color appears (unlock / reveal / door)
      local_burst  many cells change inside one compact region while the rest
                   of the grid stays static (a localized event)
      big_change   a large fraction of cells change at once (scene shift)
      frontier     the most-different reachable state from here (explore edge)
    Returns [{"path": [...], "why": str, "cells_changed": int}] — diverse, cheapest
    first. Each is a GOAL PROBE: drive the path with your validated plan (submit.py) and watch for a
    level-up. A level-up = your first reward example (now write goal_reached from
    it); no level-up = that goal hypothesis is falsified, try the next. For click
    games pass candidate clicks in `actions` like plan(); by default clicks are
    auto-derived from the visible objects (one per corner/center of each color)."""
    from collections import deque
    if actions is None:
        actions = ["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5"]
        cells = {}
        for y, row in enumerate(grid):
            for x, c in enumerate(row):
                if c != 0:
                    cells.setdefault(c, []).append((x, y))
        for c, pts in sorted(cells.items()):
            xs = sorted(p[0] for p in pts); ys = sorted(p[1] for p in pts)
            picks = {(xs[0], ys[0]), (xs[-1], ys[-1]),
                     (xs[len(xs) // 2], ys[len(ys) // 2])}
            actions += ["ACTION6:%d,%d" % p for p in sorted(picks)]

    def key(g):
        return tuple(tuple(r) for r in g)

    h = len(grid)
    start_colors = {c for row in grid for c in row if c != 0}
    ncells = sum(len(r) for r in grid) or 1

    def signals(g):
        cols = {c for row in g for c in row if c != 0}
        diff = 0
        x0 = y0 = 10**9; x1 = y1 = -1
        for y in range(min(h, len(g))):
            r0, r1 = grid[y], g[y]
            for x in range(min(len(r0), len(r1))):
                if r0[x] != r1[x]:
                    diff += 1
                    if x < x0: x0 = x
                    if x > x1: x1 = x
                    if y < y0: y0 = y
                    if y > y1: y1 = y
        # localized event: several cells change but all inside one compact
        # bounding box while the rest of the grid is static (region-agnostic)
        loc = 0
        if diff >= 5 and x1 >= 0:
            bbox = (x1 - x0 + 1) * (y1 - y0 + 1)
            if bbox <= max(ncells // 16, 16):
                loc = diff
        return {"gone": sorted(start_colors - cols), "new": sorted(cols - start_colors),
                "loc": loc, "diff": diff}

    best = {}   # signal kind -> (sort_key, entry); keep the cheapest strong example of each
    def offer(kind, strength, path, why, diff):
        cur = best.get(kind)
        cand = (-strength, len(path))
        if cur is None or cand < cur[0]:
            best[kind] = (cand, {"path": list(path), "why": why, "cells_changed": diff})

    seen = {key(grid)}
    q = deque([(grid, [])])
    nodes = 0
    while q and nodes < max_nodes:
        g, path = q.popleft()
        if len(path) >= max_depth:
            continue
        for a in actions:
            try:
                ng = step_fn([r[:] for r in g], a)
            except Exception:
                continue
            nodes += 1
            k = key(ng)
            if k in seen:
                continue
            seen.add(k)
            npath = path + [a]
            s = signals(ng)
            if s["gone"]:
                offer("color_gone", 3 + len(s["gone"]), npath,
                      "color(s) %s vanish entirely -> consumed/completed?" % s["gone"], s["diff"])
            if s["new"]:
                offer("color_new", 2 + len(s["new"]), npath,
                      "new color(s) %s appear -> unlock/reveal?" % s["new"], s["diff"])
            if s["loc"]:
                offer("local_burst", s["loc"], npath,
                      "%d cells change inside one compact region -> localized event?" % s["loc"], s["diff"])
            if s["diff"] > ncells // 4:
                offer("big_change", s["diff"], npath,
                      "%d cells change at once -> scene shift/level event?" % s["diff"], s["diff"])
            offer("frontier", s["diff"] / 1e6, npath,
                  "most-different reachable state (frontier of the twin)", s["diff"])
            q.append((ng, npath))
    order = ["color_gone", "color_new", "local_burst", "big_change", "frontier"]
    out = [dict(best[k][1], signal=k) for k in order if k in best]
    out.sort(key=lambda d: (order.index(d["signal"]), len(d["path"])))
    return out[:top]


def explore(grid: Grid, step_fn: Callable[[Grid, str], Grid], goal_fn: Callable[[Grid], bool], top: int = 8) -> list[dict]:
    """The one active-learning query: what is the single most informative thing to
    PROBE next? It routes by the bottleneck the twin ITSELF reveals, so you never
    have to guess whether your wall is the dynamics or the goal:

      * au.validate(step) != []  -> your twin is WRONG. Returns DYNAMICS gaps: the
        (action x object-colour) contexts it models worst, each with a repair /
        split-the-rule / probe-once hint. Fix the top one, ONE object at a time,
        then re-validate.
      * au.validate(step) == [] but no plan reaches a goal -> your twin is RIGHT
        but the GOAL is unknown (accurate-but-stuck). Returns GOAL candidates:
        reachable states that look like progress (a colour vanishing/appearing, a
        compact burst, a scene shift), cheapest-first. Drive the cheapest with
        submit.py and watch for a level-up; a level-up is your first reward example
        -> write goal_reached from it.
      * a plan to the goal already exists -> you are NOT stuck; returns []. Execute
        the plan.

    Every entry is tagged {"kind": "dynamics_gap" | "goal_inconsistency" |
    "goal_candidate", ...}. A "goal_inconsistency" means goal_reached fires on a
    frame you already acted from without a level-up — a certified negative — so
    fix the predicate before trusting any plan built on it. FREE —
    spends no game action; au.validate() stays the exact gate."""
    if validate(step_fn):
        return [dict(g, kind="dynamics_gap") for g in _dynamics_gaps(step_fn, top=top)]
    bad_goal = validate_goal(goal_fn)
    if bad_goal:
        return [dict(e, kind="goal_inconsistency") for e in bad_goal[:top]]
    if plan(grid, step_fn, goal_fn) is None:
        return [dict(c, kind="goal_candidate") for c in _goal_candidates(grid, step_fn, top=top)]
    return []

'''
)
