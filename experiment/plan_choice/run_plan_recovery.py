#!/usr/bin/env python3
"""Plan recovery: does BFS inside the FINAL learned twin propose the action
the agent actually took next?

At sampled logged states of each winning golden run we run the method's own
fixed planner (a mirror of au.plan in twin/twin/prompts.py: breadth-first,
depth 8, 20,000 nodes, state dedup, unit cost) inside the banked model.py
and ask whether the returned shortest plan's FIRST action equals the action
the agent submitted at that state.  Receipts label each submitted action
MODEL (plan-following) or PROBE (deliberate experiment), so recovery is
reported separately: probes are chosen to be informative, not optimal, and
BFS is not expected to reproduce them.

Action alphabet at a state: every simple action the run used anywhere plus
every click the agent used within the SAME level (capped, deterministic
sample, the taken action always included).  The agent itself enumerated its
click candidates from the screen; we approximate that candidate set with
the clicks it demonstrably considered on that level.

States and level indices come from the engine-verified replay
(experiment/common.py); only the bit-exact verified prefix of each run is
used.  Run:  uv run python experiment/plan_choice/run_plan_recovery.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import (GroundTruth, TwinModel, even_sample, golden_runs,
                    load_receipt_modes, load_result, plan_bfs, write_json,
                    SIMPLE_ACTIONS)

MAX_STATES = 30        # sampled states per game
MAX_ALPHABET = 40      # action alphabet cap per state
BFS_TIMEOUT_S = 10.0   # per-state planner wall cap (au.plan has none; documented)
TIME_BOX_S = 300       # per-game wall cap
SEED = 7
WORKERS = int(__import__("os").environ.get("EXP_WORKERS", "4"))


def analyze_game(game: str, run) -> dict:
    gt = GroundTruth(game, run)
    n_rec = gt.verified_records
    out = {"replay_full": gt.verified, "verified_records": n_rec,
           "total_records": len(gt.records)}
    if n_rec == 0:
        out["skipped"] = "no verified replay prefix"
        return out
    model = TwinModel(game, run)
    modes = load_receipt_modes(run)
    recs = gt.records[:n_rec]

    # level bookkeeping: per level, the submitted steps that acted from it
    level_steps: dict[int, list[int]] = defaultdict(list)
    level_clicks: dict[int, list[str]] = defaultdict(list)
    for i, r in enumerate(recs):
        level_steps[r.level_before].append(i)
        if r.action.startswith("ACTION6:") and r.action not in level_clicks[r.level_before]:
            level_clicks[r.level_before].append(r.action)
    # completion index of each level (in the full record list, incl. tail)
    completion_idx: dict[int, int] = {}
    for i, r in enumerate(gt.records):
        if r.level_after > r.level_before or r.state_after == "WIN":
            completion_idx.setdefault(r.level_before, i)
    simple_used = sorted({r.action for r in recs if r.action in SIMPLE_ACTIONS})
    total_levels = load_result(run).get("win_levels") or (max(level_steps) + 1)

    rng = random.Random(f"{SEED}:{game}")
    idx = even_sample(n_rec, MAX_STATES)
    rows = []
    t0 = time.monotonic()
    for i in idx:
        if time.monotonic() - t0 > TIME_BOX_S:
            break
        r = recs[i]
        taken = r.action
        alphabet = list(simple_used)
        clicks = level_clicks[r.level_before]
        room = MAX_ALPHABET - len(alphabet)
        if len(clicks) > room:
            pool = [c for c in clicks if c != taken]
            alphabet += rng.sample(pool, room - 1 if taken.startswith("ACTION6:") else room)
        else:
            alphabet += clicks
        if taken not in alphabet:
            alphabet.append(taken)
        status, plan = plan_bfs(r.grid_before, model.step, model.goal_reached,
                                alphabet, timeout_s=BFS_TIMEOUT_S)
        ls = level_steps[r.level_before]
        pos_in_level = ls.index(i) / max(1, len(ls) - 1) if len(ls) > 1 else 0.0
        ci = completion_idx.get(r.level_before)
        dist = (ci - i + 1) if ci is not None and ci >= i else None
        # does the plan equal the actions the agent then actually took?
        suffix_match = None
        if plan:
            realized = [rr.action for rr in gt.records[i:i + len(plan)]]
            suffix_match = plan == realized
        rows.append({
            "step": r.step,
            "mode": modes.get(r.step, "?"),
            "status": status,
            "plan_len": len(plan) if plan is not None else None,
            "recovered": bool(plan) and plan[0] == taken,
            "suffix_match": suffix_match,
            "steps_to_completion": dist,
            "level": r.level_before,
            "level_frac": r.level_before / max(1, total_levels - 1) if total_levels > 1 else 0.0,
            "pos_in_level": pos_in_level,
        })
    out.update({
        "states": len(rows),
        "seconds": round(time.monotonic() - t0, 1),
        "rows": rows,
    })
    return out


def bucket(rows, key, edges):
    """Group rows into [edges[i], edges[i+1]) buckets of rows[key]."""
    out = []
    for lo, hi in zip(edges, edges[1:]):
        last = hi == edges[-1]
        sel = [r for r in rows
               if lo <= r[key] and (r[key] < hi or (last and r[key] <= hi))]
        n = len(sel)
        planned = [r for r in sel if r["status"] == "goal"]
        rec = sum(r["recovered"] for r in sel)
        out.append({"lo": lo, "hi": hi, "n": n,
                    "plan_found_rate": len(planned) / n if n else None,
                    "recovery_rate": rec / n if n else None})
    return out


def _worker(args):
    game, run = args
    return game, analyze_game(game, run)


def main() -> None:
    runs = golden_runs()
    per_game = {}
    all_rows = []
    results = {}
    if WORKERS > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for game, res in ex.map(_worker, runs.items()):
                results[game] = res
    else:
        for game, run in runs.items():
            results[game] = analyze_game(game, run)
    for game, run in runs.items():
        won = load_result(run).get("won", False)
        res = results[game]
        res["won"] = won
        rows = res.get("rows", [])
        for r in rows:
            r["game"] = game
            r["won"] = won
        all_rows += rows

        def rate(sel):
            return sum(r["recovered"] for r in sel) / len(sel) if sel else None
        m = [r for r in rows if r["mode"] == "MODEL"]
        p = [r for r in rows if r["mode"] == "PROBE"]
        res["summary"] = {
            "states": len(rows),
            "recovery_all": rate(rows),
            "recovery_model": rate(m), "n_model": len(m),
            "recovery_probe": rate(p), "n_probe": len(p),
            "plan_found_rate": (sum(1 for r in rows if r["status"] == "goal")
                                / len(rows)) if rows else None,
            "timeouts": sum(1 for r in rows if r["status"] == "timeout"),
        }
        per_game[game] = res
        s = res["summary"]
        print(f"{game}: rec(MODEL) {s['recovery_model'] if s['n_model'] else None}"
              f" (n={s['n_model']}) rec(PROBE) {s['recovery_probe'] if s['n_probe'] else None}"
              f" (n={s['n_probe']}) plans {s['plan_found_rate']}"
              f" timeouts {s['timeouts']} {res.get('seconds')}s")

    win_rows = [r for r in all_rows if r["won"]]
    model_rows = [r for r in win_rows if r["mode"] == "MODEL"]
    probe_rows = [r for r in win_rows if r["mode"] == "PROBE"]

    def rate(sel):
        return sum(r["recovered"] for r in sel) / len(sel) if sel else None

    # 'decided' = the planner terminated (found a plan or exhausted its node
    # budget); wall-clock timeouts are excluded from the denominator and
    # reported separately -- slow models would otherwise read as misses.
    md = [r for r in model_rows if r["status"] != "timeout"]
    pd_ = [r for r in probe_rows if r["status"] != "timeout"]

    # conditional on the planner finding a plan at all (the goal must lie
    # within the fixed depth-8 horizon for that to be possible)
    def given_plan(sel):
        found = [r for r in sel if r["status"] == "goal" and r["plan_len"]]
        n = len(found)
        return {
            "n": n,
            "recovery": sum(r["recovered"] for r in found) / n if n else None,
            "full_suffix_match": (sum(1 for r in found if r["suffix_match"]) / n
                                  ) if n else None,
        }

    # plan-found rate stratified by true distance to level completion
    def found_by_horizon(sel):
        out = {}
        for name, lo, hi in [("within_horizon_1_8", 1, 8),
                             ("beyond_horizon_9plus", 9, 10 ** 9)]:
            b = [r for r in sel if r["steps_to_completion"] is not None
                 and lo <= r["steps_to_completion"] <= hi
                 and r["status"] != "timeout"]
            n = len(b)
            out[name] = {
                "n": n,
                "plan_found_rate": (sum(1 for r in b if r["status"] == "goal") / n
                                    ) if n else None,
                "recovery_given_plan": given_plan(b)["recovery"],
            }
        return out

    thirds = [0.0, 1 / 3, 2 / 3, 1.0]
    agg = {
        "wins_only": True,
        "n_states": len(win_rows),
        "recovery_all": rate(win_rows),
        "recovery_model": rate(model_rows), "n_model": len(model_rows),
        "recovery_probe": rate(probe_rows), "n_probe": len(probe_rows),
        "recovery_model_decided": rate(md), "n_model_decided": len(md),
        "recovery_probe_decided": rate(pd_), "n_probe_decided": len(pd_),
        "given_plan_model": given_plan(model_rows),
        "given_plan_probe": given_plan(probe_rows),
        "model_by_horizon": found_by_horizon(model_rows),
        "plan_found_rate": sum(1 for r in win_rows if r["status"] == "goal") / len(win_rows),
        "timeout_rate": sum(1 for r in win_rows if r["status"] == "timeout") / len(win_rows),
        "by_pos_in_level_model": bucket(model_rows, "pos_in_level", thirds),
        "by_level_frac_model": bucket(model_rows, "level_frac", thirds),
        "by_pos_in_level_all": bucket(win_rows, "pos_in_level", thirds),
        "by_level_frac_all": bucket(win_rows, "level_frac", thirds),
    }
    out = {"config": {"max_states": MAX_STATES, "max_alphabet": MAX_ALPHABET,
                      "bfs": {"max_depth": 8, "max_nodes": 20000,
                              "timeout_s": BFS_TIMEOUT_S},
                      "time_box_s": TIME_BOX_S, "seed": SEED},
           "per_game": per_game, "aggregate": agg}
    write_json(HERE / "results_recovery.json", out)

    print("\n== aggregate (23 winning runs) ==")
    print(f"states {agg['n_states']}  recovery MODEL {agg['recovery_model']:.3f}"
          f" (n={agg['n_model']})  PROBE {agg['recovery_probe']:.3f} (n={agg['n_probe']})"
          f"  plan-found {agg['plan_found_rate']:.3f}  timeouts {agg['timeout_rate']:.3f}")
    gp = agg["given_plan_model"]
    print(f"given plan found (MODEL): recovery {gp['recovery']}"
          f" full-suffix {gp['full_suffix_match']} (n={gp['n']})")
    print("model_by_horizon:", json.dumps(agg["model_by_horizon"]))
    for name in ["by_pos_in_level_model", "by_level_frac_model"]:
        print(name, [(round(b['lo'],2), round(b['hi'],2), b['n'],
                      None if b['recovery_rate'] is None else round(b['recovery_rate'],3))
                     for b in agg[name]])


if __name__ == "__main__":
    main()
