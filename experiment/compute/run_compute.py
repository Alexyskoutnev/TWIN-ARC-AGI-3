#!/usr/bin/env python3
"""Compute metrics: the token/work story behind the scores.

Primary sources, in order of authority:
  * golden/runs/codex/*/result.json        TWIN per-game tokens (codex session
    rollouts), cached split, wall clock, scored actions  -- RECOMPUTED here
  * golden/runs/plain-codex/*/result.json  matched plain-Codex ablation, same
  * website/data.json                      per-game scores for all systems
    (validated against paper/data/four_system.json) and the EWM baseline's
    published per-game tokens + USD cost (their run is not ours to recompute)
  * paper/opine_ref.py                     the benchmark ARC score formula,
    used to re-derive every mean score from per-level actions

Every printed number lands in results.json.  Where a recomputed value
disagrees with the frozen paper text, BOTH are recorded under
"paper_discrepancies" -- no side is silently chosen.

Run:  uv run python experiment/compute/run_compute.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import ROOT, golden_runs, load_result, write_json

sys.path.insert(0, str(ROOT / "paper"))
from opine_ref import HUMAN_PL, score as arc_score  # noqa: E402

DATA = json.loads((ROOT / "website" / "data.json").read_text())
FOUR = json.loads((ROOT / "paper" / "data" / "four_system.json").read_text())

# Frozen paper claims this analysis must be checked against (paper/paper.tex).
PAPER = {
    "twin_tokens_B": 2.58,
    "twin_wall_h": 89.4,
    "twin_tokens_per_action": 225_000,
    "plain_mean_score": 61.1,
    "plain_levels": 148,
    "twin_mean_score": 93.3,
    "ewm_mean_score": 63.8,
    "twin_range_low_M": 5.1,
    "twin_range_high_M": 625,
}


def collect(family: str) -> dict[str, dict]:
    out = {}
    for game, run in golden_runs(family).items():
        r = load_result(run)
        el = r.get("elapsed_s")
        out[game] = {
            "tokens": r.get("total_tokens"),
            "cached_tokens": r.get("cached_tokens"),
            "wall_h": round(el / 3600, 4) if el is not None else None,
            "actions": r["total_steps"],
            "won": r.get("won"),
            "levels": r.get("levels_completed"),
        }
    return out


def rescored_mean(col: str) -> tuple[float, dict[str, float]]:
    """Mean benchmark ARC score for a website/data.json results column,
    re-derived from per-level actions via the validated opine_ref formula."""
    per = {}
    for game, blk in DATA["results"][col].items():
        acts = [pl["a"] for pl in blk["per_level"]]
        cleared = min(blk["levels"], len(acts))
        per[game] = arc_score(HUMAN_PL[game], acts, cleared, len(HUMAN_PL[game]))
    mean = sum(per.values()) / len(per)
    return mean, per


def main() -> None:
    twin = collect("codex")
    plain = collect("plain-codex")
    games = sorted(twin)
    assert len(games) == 25

    ewm = {g: dict(DATA["ewm"][g]) for g in games}

    twin_scores = {g: FOUR["games"][g]["twin"]["score"] for g in games}
    ewm_scores = {g: FOUR["games"][g]["ewm"]["score"] for g in games}
    twin_mean_rescore, _ = rescored_mean("codex")
    plain_mean_rescore, plain_scores = rescored_mean("plain-codex")

    tw_tok = sum(t["tokens"] for t in twin.values())
    tw_cached = sum(t["cached_tokens"] for t in twin.values())
    tw_wall = sum(t["wall_h"] for t in twin.values())
    tw_act = sum(t["actions"] for t in twin.values())
    pl_tok = sum(t["tokens"] for t in plain.values())
    pl_wall_games = [g for g in games if plain[g]["wall_h"] is not None]
    pl_wall = sum(plain[g]["wall_h"] for g in pl_wall_games)
    pl_act = sum(t["actions"] for t in plain.values())
    ew_tok = sum(e["tokens"] for e in ewm.values())
    ew_cost = sum(e["cost"] for e in ewm.values())
    ew_act = sum(e["actions"] for e in ewm.values())

    fewer = [g for g in games if twin[g]["tokens"] < ewm[g]["tokens"]]
    fewer_plain = [g for g in games if twin[g]["tokens"] < plain[g]["tokens"]]

    per_game = {g: {
        "twin_tokens": twin[g]["tokens"],
        "twin_cached_tokens": twin[g]["cached_tokens"],
        "twin_wall_h": twin[g]["wall_h"],
        "twin_actions": twin[g]["actions"],
        "twin_score": twin_scores[g],
        "plain_tokens": plain[g]["tokens"],
        "plain_wall_h": plain[g]["wall_h"],
        "plain_actions": plain[g]["actions"],
        "plain_score": round(plain_scores[g], 1),
        "ewm_tokens": ewm[g]["tokens"],
        "ewm_cost_usd": ewm[g]["cost"],
        "ewm_actions": ewm[g]["actions"],
        "ewm_score": ewm_scores[g],
    } for g in games}

    agg = {
        "twin": {
            "total_tokens": tw_tok, "cached_tokens": tw_cached,
            "non_cached_tokens": tw_tok - tw_cached,
            "wall_h": round(tw_wall, 2), "scored_actions": tw_act,
            "tokens_per_action": round(tw_tok / tw_act),
            "mean_score": FOUR["aggregate"]["twin_mean_score"],
            "mean_score_rescored": round(twin_mean_rescore, 1),
            "won": FOUR["aggregate"]["twin_won"],
            "levels": FOUR["aggregate"]["twin_levels"],
            "min_game_tokens": min(t["tokens"] for t in twin.values()),
            "max_game_tokens": max(t["tokens"] for t in twin.values()),
        },
        "plain": {
            "total_tokens": pl_tok, "wall_h": round(pl_wall, 2),
            "wall_h_games_covered": len(pl_wall_games),
            "scored_actions": pl_act,
            "tokens_per_action": round(pl_tok / pl_act),
            "mean_score_rescored": round(plain_mean_rescore, 1),
            "mean_score_website": DATA["aggregate"]["plain_mean_score"],
            "won": DATA["aggregate"]["plain_won"],
            "levels": DATA["aggregate"]["plain_levels"],
        },
        "ewm": {
            "total_tokens": ew_tok, "cost_usd": ew_cost,
            "scored_actions": ew_act,
            "tokens_per_action": round(ew_tok / ew_act),
            "mean_score": FOUR["aggregate"]["ewm_mean_score"],
            "won": FOUR["aggregate"]["ewm_won"],
            "levels": FOUR["aggregate"]["ewm_levels"],
        },
        "ratios": {
            "ewm_over_twin_tokens": round(ew_tok / tw_tok, 2),
            "twin_over_plain_tokens": round(tw_tok / pl_tok, 2),
            "games_twin_fewer_tokens_than_ewm": len(fewer),
            "game_twin_more_tokens_than_ewm": sorted(set(games) - set(fewer)),
            "games_twin_fewer_tokens_than_plain": len(fewer_plain),
        },
    }

    # ---- explicit checks against the frozen paper text -------------------
    disc = []

    def check(name, paper_val, recomputed, tol=0.0):
        ok = abs(recomputed - paper_val) <= tol
        if not ok:
            disc.append({"claim": name, "paper": paper_val,
                         "recomputed_from_sources": recomputed})
        return ok

    check("TWIN total tokens (B)", PAPER["twin_tokens_B"], round(tw_tok / 1e9, 3),
          tol=0.005)
    check("TWIN wall hours", PAPER["twin_wall_h"], round(tw_wall, 2), tol=0.05)
    check("TWIN tokens per scored action", PAPER["twin_tokens_per_action"],
          round(tw_tok / tw_act), tol=2_500)
    check("plain-Codex mean score", PAPER["plain_mean_score"],
          round(plain_mean_rescore, 1), tol=0.049)
    check("plain-Codex levels", PAPER["plain_levels"],
          DATA["aggregate"]["plain_levels"], tol=0)
    check("TWIN mean score", PAPER["twin_mean_score"],
          round(twin_mean_rescore, 1), tol=0.049)
    check("per-game token range low (M)", PAPER["twin_range_low_M"],
          round(agg["twin"]["min_game_tokens"] / 1e6, 1), tol=0.05)
    check("per-game token range high (M)", PAPER["twin_range_high_M"],
          round(agg["twin"]["max_game_tokens"] / 1e6), tol=0.5)

    out = {"per_game": per_game, "aggregate": agg,
           "paper_claims_checked": PAPER, "paper_discrepancies": disc,
           "sources": {
               "twin_tokens": "golden/runs/codex/*/result.json (recomputed)",
               "plain_tokens": "golden/runs/plain-codex/*/result.json (recomputed)",
               "ewm_tokens_cost": "website/data.json ewm block (published run; not recomputable)",
               "scores": "paper/data/four_system.json + opine_ref.score re-derivation",
           }}
    write_json(HERE / "results.json", out)

    print("== compute story (recomputed) ==")
    print(f"TWIN : {tw_tok:,} tokens ({tw_tok/1e9:.2f}B), {tw_wall:.1f} h, "
          f"{tw_act:,} scored actions, {tw_tok//tw_act:,} tok/action, "
          f"score {FOUR['aggregate']['twin_mean_score']}")
    print(f"plain: {pl_tok:,} tokens ({pl_tok/1e9:.2f}B), {pl_wall:.1f} h, "
          f"{pl_act:,} actions, {pl_tok//pl_act:,} tok/action, "
          f"score {plain_mean_rescore:.1f} (rescored)")
    print(f"EWM  : {ew_tok:,} tokens ({ew_tok/1e9:.1f}B), ${ew_cost:,}, "
          f"{ew_act:,} actions, {ew_tok//ew_act:,} tok/action, "
          f"score {FOUR['aggregate']['ewm_mean_score']}")
    print(f"EWM/TWIN token ratio: {ew_tok/tw_tok:.1f}x; TWIN fewer tokens on "
          f"{len(fewer)}/25 games (exception: {sorted(set(games)-set(fewer))})")
    print(f"paper discrepancies: {len(disc)}")
    for d in disc:
        print("  -", d["claim"], ": paper", d["paper"], "vs recomputed",
              d["recomputed_from_sources"])


if __name__ == "__main__":
    main()
