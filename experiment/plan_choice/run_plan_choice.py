#!/usr/bin/env python3
"""Plan choice: when the twin proposes several routes to the goal, is its
chosen (shortest-in-twin) plan actually valid and best in the real game?

Protocol, per completed level of each winning golden run:

1. Branch state.  The engine-verified replay gives the level's final
   segment; we branch from the state h = min(8, segment length) submitted
   actions before the level completed, so a full plan to the goal is within
   range of the method's fixed depth-8 planner.  (Planning from the level
   START is out of range for most levels -- the agent plans in segments --
   so branching near completion is what full coverage requires; coverage
   and the horizon are reported.)
2. Candidate plans inside the twin.  The chosen plan is the BFS shortest
   (au.plan mirror: depth 8, 20,000 nodes).  Alternatives re-run BFS with
   the first action forced to a different move, giving genuinely different
   routes that all reach goal_reached inside the twin; the shortest
   K_ALTS+1 distinct plans are kept.
3. Execution in the REAL engine.  Every candidate is executed from a
   deep-copied engine snapshot; a plan is valid when the level completes
   (levels_completed increments or WIN) by its end.
4. True shortest.  BFS in the real engine itself (deep-copied snapshots as
   nodes, same action alphabet, node/depth caps reported) gives the true
   shortest completion; the optimality gap compares the chosen plan's
   realized cost against it.
5. Rank agreement.  Kendall tau-b between twin-predicted plan quality
   (plan length; all candidates reach the goal in the twin) and realized
   quality in the engine (invalid plans rank last, valid ones by realized
   cost), over levels with >= 2 executed candidates.

Ground truth is post-hoc only.  Losses (sc25, sp80) are excluded from the
headline (their runs have no completed final segment for unreached levels);
levels outside a run's verified replay prefix are skipped and counted.
Run:  uv run python experiment/plan_choice/run_plan_choice.py
"""

from __future__ import annotations

import random
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import (GroundTruth, TwinModel, golden_runs, load_result,
                    plan_bfs, write_json, SIMPLE_ACTIONS)

HORIZON = 6            # branch this many submitted actions before level end
K_ALTS = 5             # alternative plans kept beside the chosen one
MAX_FIRST = 8          # alternate first actions tried
MAX_ALPHABET = 16      # action alphabet cap: simple actions + tail clicks +
                       # distractor clicks (the agent's own au.plan calls used
                       # small curated candidate sets; this mirrors that scale)
DISTRACTOR_CLICKS = 6  # off-route clicks added beyond the executed tail's
BFS_TIMEOUT_S = 20.0   # twin BFS wall cap, chosen plan
ALT_TIMEOUT_S = 6.0    # twin BFS wall cap, each alternative
TRUE_NODES = 4000      # true-engine BFS node cap
TRUE_TIMEOUT_S = 25.0  # true-engine BFS wall cap per level
TIME_BOX_S = 300       # per-game wall cap
SEED = 7
WORKERS = int(__import__("os").environ.get("EXP_WORKERS", "4"))
INVALID_COST = 10 ** 6  # rank cost of a plan that fails in the engine


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    """Kendall tau-b (tie-corrected); None when undefined."""
    n = len(x)
    conc = disc = tx = ty = 0
    for i, j in combinations(range(n), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        if dx == 0 and dy == 0:
            tx += 1
            ty += 1
        elif dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif dx * dy > 0:
            conc += 1
        else:
            disc += 1
    n0 = n * (n - 1) / 2
    denom = ((n0 - tx) * (n0 - ty)) ** 0.5
    if denom == 0:
        return None
    return (conc - disc) / denom


def true_engine_bfs(gt: GroundTruth, snap, base_level: int, alphabet: list[str],
                    max_depth: int, max_nodes: int = TRUE_NODES,
                    timeout_s: float = TRUE_TIMEOUT_S):
    """Shortest level-completing action sequence in the REAL engine.

    Nodes are deep-copied engine snapshots; dedup on the rendered frame.
    Returns (status, path) with status in {'goal','none','timeout'}."""
    import copy as _copy
    from collections import deque
    from arcengine import ActionInput, GameAction
    from common import parse_action

    t0 = time.monotonic()

    def render_key(fd):
        return bytes(v for row in fd.grid for v in row)

    seen = set()
    start = _copy.deepcopy(snap)
    q = deque([(start, [])])
    nodes = 0
    while q and nodes < max_nodes:
        if time.monotonic() - t0 > timeout_s:
            return "timeout", None
        game, path = q.popleft()
        if len(path) >= max_depth:
            continue
        for act in alphabet:
            name, x, y = parse_action(act)
            child = _copy.deepcopy(game)
            data = {"x": x, "y": y} if x is not None else {}
            try:
                fd = child.perform_action(ActionInput(id=GameAction[name], data=data),
                                          raw=True)
            except Exception:
                continue
            nodes += 1
            br = gt._to_branch(fd)
            if br.levels_completed > base_level or br.state == "WIN":
                return "goal", path + [act]
            if br.state == "GAME_OVER":
                continue
            k = render_key(br)
            if k in seen:
                continue
            seen.add(k)
            q.append((child, path + [act]))
    return "none", None


def analyze_game(game: str, run) -> dict:
    result = load_result(run)
    probe = GroundTruth(game, run)
    n_rec = probe.verified_records
    out = {"replay_full": probe.verified, "verified_records": n_rec,
           "total_records": len(probe.records), "levels": []}
    if n_rec == 0:
        out["skipped"] = "no verified replay prefix"
        return out
    recs_all = probe.records
    recs = recs_all[:n_rec]

    # final segment of each completed level: contiguous run of records with
    # level_before == L ending in a record with level_after > L (or WIN)
    completions = {}  # L -> (start_idx_of_final_segment, completion_idx)
    seg_start = 0
    for i, r in enumerate(recs_all):
        if i > 0 and (r.level_before != recs_all[i - 1].level_before
                      or recs_all[i - 1].state_after in ("GAME_OVER", "WIN")):
            seg_start = i
        if r.level_after > r.level_before or r.state_after == "WIN":
            completions[r.level_before] = (seg_start, i)

    branch_specs = []
    for L, (s0, sC) in sorted(completions.items()):
        seg_len = sC - s0 + 1
        h = min(HORIZON, seg_len)
        bi = sC - h + 1
        if bi >= n_rec:  # outside the verified prefix
            out["levels"].append({"level": L, "skipped": "outside verified prefix"})
            continue
        branch_specs.append((L, bi, sC, h))

    steps = {recs_all[bi].step for _, bi, _, _ in branch_specs}
    gt = GroundTruth(game, run, snapshot_steps=steps)
    rec_by_step = {r.step: r for r in gt.records}
    model = TwinModel(game, run)
    rng = random.Random(f"{SEED}:{game}")

    level_clicks: dict[int, list[str]] = defaultdict(list)
    for r in recs:
        if r.action.startswith("ACTION6:") and r.action not in level_clicks[r.level_before]:
            level_clicks[r.level_before].append(r.action)
    simple_used = sorted({r.action for r in recs if r.action in SIMPLE_ACTIONS})

    t_game = time.monotonic()
    for L, bi, sC, h in branch_specs:
        if time.monotonic() - t_game > TIME_BOX_S:
            out["levels"].append({"level": L, "skipped": "game time box"})
            continue
        rec = recs_all[bi]
        snap = gt.snapshot(rec.step)
        if snap is None:
            out["levels"].append({"level": L, "skipped": "no snapshot"})
            continue
        executed_tail = [r.action for r in recs_all[bi:sC + 1]]
        alphabet = list(simple_used)
        must = list(dict.fromkeys(a for a in executed_tail
                                  if a.startswith("ACTION6:")))
        pool = [c for c in level_clicks[L] if c not in must]
        room = MAX_ALPHABET - len(alphabet) - len(must)
        distract = rng.sample(pool, min(DISTRACTOR_CLICKS, max(0, room), len(pool)))
        alphabet += must + distract
        lvl_out = {"level": L, "horizon": h, "agent_tail_len": len(executed_tail),
                   "alphabet_size": len(alphabet)}

        # -- chosen plan (twin shortest) ---------------------------------
        status, chosen = plan_bfs(rec.grid_before, model.step, model.goal_reached,
                                  alphabet, max_depth=h,
                                  timeout_s=BFS_TIMEOUT_S)
        lvl_out["twin_plan_status"] = status
        if not chosen:
            lvl_out["twin_plan_found"] = bool(chosen == [])
            out["levels"].append(lvl_out)
            continue
        lvl_out["twin_plan_found"] = True
        lvl_out["chosen_len"] = len(chosen)

        # -- alternatives (forced first action) --------------------------
        firsts = [a for a in alphabet if a != chosen[0]]
        if len(firsts) > MAX_FIRST:
            firsts = rng.sample(firsts, MAX_FIRST)
        cands = [chosen]
        for fa in firsts:
            st, alt = plan_bfs(rec.grid_before, model.step, model.goal_reached,
                               alphabet, max_depth=h, timeout_s=ALT_TIMEOUT_S,
                               first_action=fa)
            if alt and alt not in cands:
                cands.append(alt)
        cands = [cands[0]] + sorted(cands[1:], key=len)[:K_ALTS]

        # -- execute candidates in the real engine -----------------------
        execu = []
        for plan in cands:
            res = gt.branch_seq(snap, plan, stop_level=L)
            done_at = next((k + 1 for k, b in enumerate(res)
                            if b.levels_completed > L or b.state == "WIN"), None)
            execu.append({
                "plan_len": len(plan),
                "valid": done_at is not None,
                "steps_used": done_at,
                "died": any(b.state == "GAME_OVER" for b in res),
            })
        lvl_out["candidates"] = execu
        lvl_out["chosen_valid"] = execu[0]["valid"]
        lvl_out["chosen_steps_used"] = execu[0]["steps_used"]

        # -- true shortest in the real engine ----------------------------
        depth_cap = min(len(chosen) + 2, h + 2)
        st, true_plan = true_engine_bfs(gt, snap, L, alphabet, depth_cap)
        lvl_out["true_bfs_status"] = st
        lvl_out["true_shortest_len"] = len(true_plan) if true_plan is not None else None
        if true_plan is not None and execu[0]["valid"]:
            lvl_out["gap"] = execu[0]["steps_used"] - len(true_plan)

        # -- rank agreement ----------------------------------------------
        if len(execu) >= 2:
            twin_q = [e["plan_len"] for e in execu]
            true_q = [e["steps_used"] if e["valid"] else INVALID_COST for e in execu]
            lvl_out["kendall_tau_b"] = kendall_tau_b(twin_q, true_q)
            best_true = min(true_q)
            lvl_out["chosen_is_true_best"] = (true_q[0] == best_true
                                              and best_true < INVALID_COST)
        out["levels"].append(lvl_out)
    out["seconds"] = round(time.monotonic() - t_game, 1)
    out["won"] = result.get("won", False)
    return out


def _worker(args):
    game, run = args
    return game, analyze_game(game, run)


def main() -> None:
    runs = golden_runs()
    per_game = {}
    wins = {g: r for g, r in runs.items() if load_result(r).get("won", False)}
    results = {}
    if WORKERS > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for game, res in ex.map(_worker, wins.items()):
                results[game] = res
    else:
        for game, run in wins.items():
            results[game] = analyze_game(game, run)
    for game, run in runs.items():
        if game not in wins:
            per_game[game] = {"skipped": "run did not win", "won": False}
            print(f"{game}: skipped (loss)")
            continue
        res = results[game]
        per_game[game] = res
        lv = [l for l in res.get("levels", []) if "chosen_valid" in l]
        v = sum(1 for l in lv if l["chosen_valid"])
        print(f"{game}: levels analyzed {len(lv)}  chosen-valid {v}/{len(lv)}"
              f"  gaps {[l.get('gap') for l in lv]}  {res.get('seconds')}s")

    levels = [l for g in per_game.values() for l in g.get("levels", [])]
    attempted = [l for l in levels if "skipped" not in l]
    planned = [l for l in attempted if l.get("twin_plan_found")]
    with_valid = [l for l in planned if "chosen_valid" in l]
    gaps = [l["gap"] for l in with_valid if "gap" in l]
    taus = [l["kendall_tau_b"] for l in with_valid
            if l.get("kendall_tau_b") is not None]
    top1 = [l["chosen_is_true_best"] for l in with_valid
            if "chosen_is_true_best" in l]
    ncand = [len(l["candidates"]) for l in with_valid]

    agg = {
        "levels_total": len(levels),
        "levels_skipped": len(levels) - len(attempted),
        "levels_attempted": len(attempted),
        "levels_with_twin_plan": len(planned),
        "plan_coverage": len(planned) / len(attempted) if attempted else None,
        "chosen_valid": sum(1 for l in with_valid if l["chosen_valid"]),
        "chosen_valid_rate": (sum(1 for l in with_valid if l["chosen_valid"])
                              / len(with_valid)) if with_valid else None,
        "gap_known": len(gaps),
        "gap_zero": sum(1 for g in gaps if g == 0),
        "gap_mean": sum(gaps) / len(gaps) if gaps else None,
        "gap_hist": {str(v): gaps.count(v) for v in sorted(set(gaps))},
        "mean_candidates": sum(ncand) / len(ncand) if ncand else None,
        "levels_with_rank": len(taus),
        "kendall_tau_b_mean": sum(taus) / len(taus) if taus else None,
        "chosen_is_true_best": sum(top1),
        "chosen_is_true_best_rate": sum(top1) / len(top1) if top1 else None,
    }
    out = {"config": {"horizon": HORIZON, "k_alts": K_ALTS, "max_first": MAX_FIRST,
                      "max_alphabet": MAX_ALPHABET,
                      "twin_bfs": {"max_depth": 8, "max_nodes": 20000,
                                   "timeout_s": BFS_TIMEOUT_S},
                      "true_bfs": {"max_nodes": TRUE_NODES,
                                   "timeout_s": TRUE_TIMEOUT_S,
                                   "depth_cap": "min(chosen+2, 9)"},
                      "time_box_s": TIME_BOX_S, "seed": SEED},
           "per_game": per_game, "aggregate": agg}
    write_json(HERE / "results_choice.json", out)

    print("\n== aggregate (winning runs) ==")
    for k, v in agg.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
