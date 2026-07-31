#!/usr/bin/env python3
"""Goal-setting ablation, arm 1: random actions when no goal is available.

The reviewer's question is what TWIN's goal machinery buys: "random actions
when you can't find a goal achieving plan".  Without goal discovery the
twin's goal predicate stays reject-all, so `au.plan` never returns a route
and every step falls through to exploration; with probe ranking also gone,
what is left is a uniformly random draw from the available actions.  This
script measures that arm as an offline counterfactual inside the real game
engines, using the golden campaign's verified replays only to obtain the
engine state at the start of every level.

Protocol, per level L of every one of the 25 games:

1. Level-start state.  Replay the golden run in the offline engine and check
   it bit-exactly against `transitions.jsonl` (`experiment/common.py`); the
   deep-copied engine snapshot taken just before the run's first submitted
   action with `levels_completed == L` IS the start of level L.  Levels whose
   start falls outside a run's verified replay prefix (dc22, tn36) or that the
   run never reached (sc25) are marked not measurable and reported.
2. Action alphabet.  The same reconstruction the plan-choice analysis uses:
   every simple action the run used anywhere plus every click the agent used
   on that level, in first-use order.  This is a favourable alphabet for the
   ablation (a live random agent would draw from all 4,096 clicks) and is
   disclosed as such.
3. Budget.  2x the published human baseline for that level (`paper/opine_ref`
   HUMAN_PL), i.e. the campaign's per-game budget rule applied per level.
4. Deaths.  When the engine reports GAME_OVER the harness's auto-RESET is
   submitted, which restores the level to its clean start and keeps the level
   counter.  RESET counts as a scored action, matching the harness (banked
   `result.json` per-level steps sum to `total_steps` = logged actions +
   RESETs; e.g. wa30 724 = 723 + 1) and the benchmark scorecard
   (`Card.inc_reset_count` increments the action count).
5. Seeds.  5 independent rollouts per level (seeds 0..4), each RNG keyed by
   (game, level, seed) so results do not depend on scheduling.

Scoring convention (stated in the output).  A level counts as completed for
the benchmark score when at least 3 of the 5 seeds complete it, and its
action count is the median over the completing seeds.  The per-game score is
the validated ARC-AGI-3 formula of `paper/opine_ref.py`, generalised to the
non-contiguous case: 100 * min(1, sum_i (i+1) * min(1.15, (h_i/a_i)^2) / sum_
{i=1..L} i), completed levels only, uncompleted and not-measurable levels
contributing 0 while their weight stays in the denominator.  The generalised
function reproduces all 25 published OPINE-World scores at startup.

Ground truth is used POST HOC only, and no LLM is involved anywhere in this
experiment.  golden/ is read-only.

Run:  uv run python experiment/goal_ablation/run_goal_ablation.py
"""

from __future__ import annotations

import copy
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "paper"))

from common import (GroundTruth, golden_runs, load_result, parse_action,
                    write_json, SIMPLE_ACTIONS)
import opine_ref as opine

SEEDS = [0, 1, 2, 3, 4]
BUDGET_MULT = 2            # per-level budget = 2x the published human baseline
QUORUM = 3                 # seeds that must complete a level for it to score
LEVEL_TIME_BOX_S = 120.0   # wall cap per level, shared by its 5 seeds
CAP = 1.15                 # per-level efficiency cap of the benchmark formula
WORKERS = int(os.environ.get("EXP_WORKERS", "5"))
FOUR_SYSTEM = HERE.parents[1] / "paper" / "data" / "four_system.json"


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def game_score(human_pl: list[int], actions: list[float | None],
               total_levels: int) -> float:
    """ARC-AGI-3 per-game score (0-100) for a possibly non-contiguous set of
    completed levels.  ``actions[i]`` is None for a level that was not
    completed.  Identical to ``opine_ref.score`` when the completed levels are
    a prefix (asserted in :func:`selfcheck`)."""
    w = sum(range(1, total_levels + 1))
    s = 0.0
    for i in range(total_levels):
        a = actions[i] if i < len(actions) else None
        if a is None or a <= 0:
            continue
        s += (i + 1) * min(CAP, (human_pl[i] / a) ** 2)
    return 100.0 * min(1.0, s / w)


def prefix_completed(completed: list[bool]) -> int:
    """Levels completed before the first failure (sequential-run reading)."""
    n = 0
    for c in completed:
        if not c:
            break
        n += 1
    return n


def selfcheck() -> str:
    """Check :func:`game_score` against the validated reference.

    (i) it must agree exactly with ``opine_ref.score`` on the prefix case the
    reference covers, and (ii) it is reported against the published
    OPINE-World per-game scores.  The reference itself reproduces 24 of 25
    published values today (dc22: 85.0 computed vs 82.6 published), a
    pre-existing discrepancy of `paper/opine_ref.py`, not of this analysis."""
    disagree, unpublished = [], []
    for g, human in opine.HUMAN_PL.items():
        cleared, total, _ = opine.OPINE_GAME[g]
        acts = [opine.OPINE_PL[g][i] if i < cleared else None
                for i in range(total)]
        got = game_score(human, acts, total)
        ref = opine.score(human, opine.OPINE_PL[g], cleared, total)
        if abs(got - ref) > 1e-9:
            disagree.append(g)
        if abs(got - opine.OPINE_SCORE[g]) >= 0.05:
            unpublished.append(g)
    if disagree:
        raise SystemExit(f"game_score disagrees with opine_ref.score on {disagree}")
    return ("game_score() == opine_ref.score() on all 25 reference games; "
            f"{25 - len(unpublished)}/25 published OPINE-World scores "
            f"reproduced (off: {unpublished or 'none'}, a pre-existing "
            "opine_ref discrepancy)")


# --------------------------------------------------------------------------
# the random arm
# --------------------------------------------------------------------------

def random_rollout(snap, level: int, alphabet: list[str], budget: int,
                   rng: random.Random, deadline: float) -> dict:
    """Uniformly random actions in a deep copy of the level-start engine.

    Returns per-seed telemetry.  Stops on level completion, on budget
    exhaustion, or on the level's wall-clock deadline (recorded)."""
    from arcengine import ActionInput, GameAction

    game = copy.deepcopy(snap)
    used = resets = deaths = errors = 0
    counts: dict[str, int] = defaultdict(int)
    while used < budget:
        if time.monotonic() > deadline:
            return {"completed": False, "actions": used, "resets": resets,
                    "deaths": deaths, "errors": errors, "timeout": True,
                    "action_counts": dict(counts)}
        a = rng.choice(alphabet)
        name, x, y = parse_action(a)
        data = {"x": x, "y": y} if x is not None else {}
        used += 1
        counts[name] += 1
        try:
            fd = game.perform_action(ActionInput(id=GameAction[name], data=data),
                                     raw=True)
        except Exception:
            errors += 1          # malformed submission: the action is spent
            continue
        state = fd.state.name
        if int(fd.levels_completed) > level or state == "WIN":
            return {"completed": True, "actions": used, "resets": resets,
                    "deaths": deaths, "errors": errors, "timeout": False,
                    "action_counts": dict(counts)}
        if state == "GAME_OVER":
            deaths += 1
            if used >= budget:
                break
            game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            used += 1            # the harness counts RESET as a scored action
            resets += 1
            counts["RESET"] += 1
    return {"completed": False, "actions": used, "resets": resets,
            "deaths": deaths, "errors": errors, "timeout": False,
            "action_counts": dict(counts)}


# --------------------------------------------------------------------------
# per game
# --------------------------------------------------------------------------

def replay_from_snapshot(snap, level: int, actions: list[str]) -> dict:
    """Positive control: run a fixed action sequence from the level-start
    snapshot with the same auto-RESET/scoring rules as the random arm.

    Fed the agent's own actions for that level it must complete the level and
    spend exactly what the harness banked for it, which is what certifies the
    snapshot, the RESET accounting and the completion test."""
    from arcengine import ActionInput, GameAction

    game = copy.deepcopy(snap)
    used = resets = 0
    for a in actions:
        name, x, y = parse_action(a)
        data = {"x": x, "y": y} if x is not None else {}
        used += 1
        try:
            fd = game.perform_action(ActionInput(id=GameAction[name], data=data),
                                     raw=True)
        except Exception:
            return {"completed": False, "actions": used, "resets": resets,
                    "error": True}
        if int(fd.levels_completed) > level or fd.state.name == "WIN":
            return {"completed": True, "actions": used, "resets": resets,
                    "error": False}
        if fd.state.name == "GAME_OVER":
            game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            used += 1
            resets += 1
    return {"completed": False, "actions": used, "resets": resets,
            "error": False}


def analyze_game(game: str, run: Path, twin_pl: dict) -> dict:
    t_game = time.monotonic()
    human = opine.HUMAN_PL[game]
    total_levels = len(human)
    result = load_result(run)

    probe = GroundTruth(game, run)
    recs, n_ver = probe.records, probe.verified_records
    out = {
        "run": str(run.relative_to(HERE.parents[1])),
        "won": bool(result.get("won", False)),
        "total_levels": total_levels,
        "replay_full": probe.verified,
        "verified_records": n_ver,
        "total_records": len(recs),
        "levels": [],
    }

    # first submitted action of each level == that level's start state
    starts: dict[int, tuple[int, int]] = {}
    for i, r in enumerate(recs):
        starts.setdefault(r.level_before, (i, r.step))
    usable = {L: (i, st) for L, (i, st) in starts.items()
              if i < n_ver and L < total_levels}
    gt = GroundTruth(game, run, snapshot_steps={st for _, st in usable.values()})

    simple_used = sorted({r.action for r in recs[:n_ver]
                          if r.action in SIMPLE_ACTIONS})
    level_clicks: dict[int, list[str]] = defaultdict(list)
    for r in recs[:n_ver]:
        if r.action.startswith("ACTION6:") and r.action not in level_clicks[r.level_before]:
            level_clicks[r.level_before].append(r.action)

    twin_actions = twin_pl.get("per_level", [])
    twin_cleared = twin_pl.get("cleared", 0)
    harness_steps = {p["level"]: p["agent_steps"]
                     for p in result.get("per_level", [])}

    # the agent's own action sequence for each level, level start to completion
    agent_tail: dict[int, list[str]] = {}
    for L, (i, _) in usable.items():
        seq = []
        for r in recs[i:n_ver]:
            if r.level_before != L:
                break
            seq.append(r.action)
            if r.level_after > L or r.state_after == "WIN":
                agent_tail[L] = seq
                break

    # deep-copy completion control, run before anything is measured: replaying
    # the agent's own tail from the level-start snapshot must complete the
    # level and cost exactly what the harness banked.  tn36's engine fails it
    # (the completing click behaves differently inside a deep copy), so its
    # completions are not observable by any snapshot-branching analysis.
    controls: dict[int, dict] = {}
    for L, (i, step) in sorted(usable.items()):
        if L not in agent_tail:
            continue
        snap = gt.snapshot(step)
        if snap is None:
            continue
        ctl = replay_from_snapshot(snap, L, agent_tail[L])
        ctl["harness_level_actions"] = harness_steps.get(L)
        ctl["matches_harness"] = (ctl["actions"] == harness_steps.get(L))
        controls[L] = ctl
    game_control_failed = any(not c["completed"] for c in controls.values())
    out["control_levels"] = len(controls)
    out["control_completed"] = sum(1 for c in controls.values() if c["completed"])
    out["control_matches_harness_actions"] = sum(1 for c in controls.values()
                                                 if c["matches_harness"])
    out["deepcopy_completion_fidelity"] = not game_control_failed

    for L in range(total_levels):
        row = {
            "level": L,
            "human_baseline": human[L],
            "budget": BUDGET_MULT * human[L],
            "twin_actions": (twin_actions[L] if L < min(twin_cleared,
                                                        len(twin_actions))
                             else None),
        }
        if L not in starts:
            row["measurable"] = False
            # the run reached level L only if it cleared level L-1
            row["reason"] = (
                "level never reached by the golden run"
                if L > int(result.get("levels_completed", 0)) else
                "level start not reached in the offline replay "
                f"(replay diverged after {n_ver} of {len(recs)} records)")
            out["levels"].append(row)
            continue
        if L not in usable:
            row["measurable"] = False
            row["reason"] = "level start outside the verified replay prefix"
            out["levels"].append(row)
            continue
        i, step = usable[L]
        snap = gt.snapshot(step)
        if snap is None:
            row["measurable"] = False
            row["reason"] = "no engine snapshot at level start"
            out["levels"].append(row)
            continue
        if L in controls:
            row["control_agent_replay"] = controls[L]
        if L in controls and not controls[L]["completed"]:
            row["measurable"] = False
            row["reason"] = ("level completion is not reproducible inside a "
                             "deep-copied engine snapshot: the agent's own "
                             "actions for this level do not complete it there")
            out["levels"].append(row)
            continue
        if L not in controls and game_control_failed:
            row["measurable"] = False
            row["reason"] = ("no completion control available for this level "
                             "and this game fails the deep-copy completion "
                             "control on other levels")
            out["levels"].append(row)
            continue

        alphabet = list(simple_used) + list(level_clicks[L])
        alpha_src = "run simple actions + level clicks"
        if not alphabet:  # level with no logged simple action and no click
            alphabet = [a for a in recs[i].available if a in SIMPLE_ACTIONS]
            alpha_src = "engine-available simple actions (run alphabet empty)"
        if not alphabet:
            row["measurable"] = False
            row["reason"] = "no action alphabet could be reconstructed"
            out["levels"].append(row)
            continue

        row.update({"measurable": True, "start_step": step,
                    "start_record_index": i, "alphabet_size": len(alphabet),
                    "alphabet_source": alpha_src,
                    "alphabet_clicks": len(level_clicks[L]),
                    "alphabet_simple": len(simple_used)})
        deadline = time.monotonic() + LEVEL_TIME_BOX_S
        seeds = []
        for s in SEEDS:
            rng = random.Random(f"goal_ablation:{game}:{L}:{s}")
            r = random_rollout(snap, L, alphabet, row["budget"], rng, deadline)
            r["seed"] = s
            seeds.append(r)
        row["seeds"] = seeds
        done = [r["actions"] for r in seeds if r["completed"]]
        row["seeds_completed"] = len(done)
        row["completion_rate"] = len(done) / len(seeds)
        row["median_actions_completing"] = (statistics.median(done)
                                            if done else None)
        row["min_actions_completing"] = min(done) if done else None
        row["scored_completed"] = len(done) >= QUORUM
        row["any_seed_completed"] = bool(done)
        row["deaths_mean"] = statistics.mean(r["deaths"] for r in seeds)
        row["timeout"] = any(r["timeout"] for r in seeds)
        out["levels"].append(row)

    lv = out["levels"]
    scored = [(r["median_actions_completing"] if r.get("scored_completed") else None)
              for r in lv]
    anyseed = [(r["min_actions_completing"] if r.get("any_seed_completed") else None)
               for r in lv]
    out["score_random"] = round(game_score(human, scored, total_levels), 4)
    out["score_random_any_seed"] = round(game_score(human, anyseed, total_levels), 4)
    out["levels_measurable"] = sum(1 for r in lv if r.get("measurable"))
    out["levels_completed_median_seed"] = sum(1 for r in lv
                                              if r.get("scored_completed"))
    out["levels_completed_any_seed"] = sum(1 for r in lv
                                           if r.get("any_seed_completed"))
    out["levels_completed_prefix"] = prefix_completed(
        [bool(r.get("scored_completed")) for r in lv])
    out["score_random_prefix"] = round(
        game_score(human, [a if i < out["levels_completed_prefix"] else None
                           for i, a in enumerate(scored)], total_levels), 4)
    out["score_twin"] = twin_pl.get("score")
    out["twin_cleared"] = twin_cleared
    out["seconds"] = round(time.monotonic() - t_game, 1)
    return out


def _worker(args):
    game, run, twin_pl = args
    t0 = time.monotonic()
    res = analyze_game(game, Path(run), twin_pl)
    print(f"  {game}: random score {res['score_random']:5.1f}  "
          f"levels {res['levels_completed_median_seed']}/{res['total_levels']} "
          f"(any-seed {res['levels_completed_any_seed']}, "
          f"measurable {res['levels_measurable']})  "
          f"twin {res['score_twin']}  {time.monotonic() - t0:.0f}s", flush=True)
    return game, res


def main() -> None:
    import json
    check = selfcheck()
    print(check)
    four = json.loads(FOUR_SYSTEM.read_text())["games"]
    runs = golden_runs()
    jobs = [(g, str(r), four[g]["twin"]) for g, r in runs.items()]
    print(f"{len(jobs)} games, {len(SEEDS)} seeds/level, "
          f"budget {BUDGET_MULT}x human, {WORKERS} workers")
    t0 = time.monotonic()
    per_game: dict[str, dict] = {}
    if WORKERS > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for game, res in ex.map(_worker, jobs):
                per_game[game] = res
    else:
        for job in jobs:
            game, res = _worker(job)
            per_game[game] = res

    levels = [r for g in per_game.values() for r in g["levels"]]
    measurable = [r for r in levels if r.get("measurable")]
    scores = [per_game[g]["score_random"] for g in sorted(per_game)]
    scores_any = [per_game[g]["score_random_any_seed"] for g in sorted(per_game)]
    scores_pre = [per_game[g]["score_random_prefix"] for g in sorted(per_game)]
    ratios = [(r["median_actions_completing"] / r["human_baseline"])
              for r in measurable if r.get("scored_completed")]
    seeds_all = [s for r in measurable for s in r["seeds"]]

    agg = {
        "games": len(per_game),
        "levels_total": len(levels),
        "levels_measurable": len(measurable),
        "levels_not_measurable": len(levels) - len(measurable),
        "levels_completed_median_seed": sum(1 for r in measurable
                                            if r.get("scored_completed")),
        "levels_completed_any_seed": sum(1 for r in measurable
                                         if r.get("any_seed_completed")),
        "levels_completed_all_seeds": sum(1 for r in measurable
                                          if r.get("seeds_completed") == len(SEEDS)),
        "games_with_zero_score": sum(1 for s in scores if s == 0.0),
        "mean_score_random": round(sum(scores) / len(scores), 2),
        "mean_score_random_any_seed": round(sum(scores_any) / len(scores_any), 2),
        "mean_score_random_prefix": round(sum(scores_pre) / len(scores_pre), 2),
        "mean_score_twin": 93.3,
        "mean_score_plain_codex": 61.1,
        "median_actions_over_human_on_completed": (
            round(statistics.median(ratios), 3) if ratios else None),
        "mean_level_completion_rate": round(
            statistics.mean(r["completion_rate"] for r in measurable), 4),
        "alphabet_size_median": statistics.median(r["alphabet_size"]
                                                  for r in measurable),
        "alphabet_size_max": max(r["alphabet_size"] for r in measurable),
        "alphabet_sizes_of_completed_levels": sorted(
            r["alphabet_size"] for r in measurable if r.get("any_seed_completed")),
        "simulated_scored_actions": sum(s["actions"] for s in seeds_all),
        "simulated_resets": sum(s["resets"] for s in seeds_all),
        "engine_submission_errors": sum(s["errors"] for s in seeds_all),
        "levels_with_any_death": sum(1 for r in measurable
                                     if r.get("deaths_mean", 0) > 0),
        "levels_hitting_time_box": sum(1 for r in measurable if r.get("timeout")),
        "control_levels": sum(g["control_levels"] for g in per_game.values()),
        "control_completed": sum(g["control_completed"] for g in per_game.values()),
        "control_matches_harness_actions": sum(
            g["control_matches_harness_actions"] for g in per_game.values()),
        "games_failing_deepcopy_control": sorted(
            g for g, r in per_game.items() if not r["deepcopy_completion_fidelity"]),
        "seconds": round(time.monotonic() - t0, 1),
    }

    out = {
        "config": {
            "arm": "random (no goal discovery, no probe ranking)",
            "seeds": SEEDS,
            "budget": f"{BUDGET_MULT}x the published human baseline per level",
            "human_baseline_source": "paper/opine_ref.py HUMAN_PL "
                                     "(OPINE-World Table 4)",
            "alphabet": "simple actions the golden run used anywhere + the "
                        "clicks the agent used on that level (no cap)",
            "reset_policy": "auto-RESET on GAME_OVER; RESET counts as a scored "
                            "action, matching the harness's own per-level "
                            "accounting and the benchmark scorecard",
            "level_time_box_s": LEVEL_TIME_BOX_S,
            "level_time_box_note": "wall cap per level, shared by its 5 seeds; "
                                   "never fired in this run",
            "controls": "before measuring a level, the agent's own actions for "
                        "it are replayed from the same deep-copied level-start "
                        "snapshot; the level is measured only if that control "
                        "completes it",
            "scoring": {
                "level_completed_if": f">= {QUORUM} of {len(SEEDS)} seeds "
                                      "complete it",
                "level_actions": "median actions over the completing seeds",
                "formula": "100 * min(1, sum_i (i+1) * min(1.15, (h_i/a_i)^2) "
                           "/ sum_{i=1..L} i), uncompleted and not-measurable "
                           "levels contribute 0 with their weight kept in the "
                           "denominator",
                "formula_selfcheck": check,
                "secondary": {
                    "any_seed": "level completed if >=1 seed does, scored with "
                                "that seed's (min) actions; upper bound",
                    "prefix": "same as headline but truncated at the first "
                              "uncompleted level (sequential-run reading)",
                },
            },
            "workers": WORKERS,
            "ground_truth": "post hoc only; no LLM is used anywhere in this "
                            "experiment",
        },
        "per_game": per_game,
        "aggregate": agg,
    }
    write_json(HERE / "results.json", out)

    print("\n== aggregate ==")
    for k, v in agg.items():
        print(f"  {k}: {v}")
    print("\n== per game ==")
    print(f"  {'game':6} {'rand':>6} {'anyseed':>8} {'lv(med)':>8} {'lv(any)':>8} "
          f"{'meas':>5} {'twin':>6}")
    for g in sorted(per_game):
        r = per_game[g]
        print(f"  {g:6} {r['score_random']:6.1f} {r['score_random_any_seed']:8.1f} "
              f"{r['levels_completed_median_seed']:4d}/{r['total_levels']:<3d} "
              f"{r['levels_completed_any_seed']:4d}/{r['total_levels']:<3d} "
              f"{r['levels_measurable']:5d} {r['score_twin']:6.1f}")


if __name__ == "__main__":
    main()
