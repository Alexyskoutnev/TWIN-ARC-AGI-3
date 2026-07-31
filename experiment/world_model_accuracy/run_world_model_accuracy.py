#!/usr/bin/env python3
"""World-model accuracy: does the learned twin agree with the real engine
BEYOND the states/actions it was trained on?

Three measurements per golden run (all with the FINAL banked model.py):

1. Replay fidelity (cheap, twin-only): step() over every logged transition
   of the run's own transitions.jsonl -- exact-transition rate and mean
   cell agreement.  This is the au.validate view of the final twin.
2. Off-log behavioral agreement (the headline): replay the run inside the
   real offline engine (verified bit-exact against the log first, see
   experiment/common.py), snapshot the engine at sampled visited states,
   then branch on actions the agent did NOT take there.  Step the learned
   twin and the true engine on the same (state, action) and compare frames
   cell-by-cell.  On-log probes (the action actually taken) are scored the
   same way for the split.
3. Online accuracy at acting time (context): recomputed from the runs'
   model_receipts.jsonl (committed hash-stamped predictions), including the
   first-seen / recurring split the paper reports.  This measures the twin
   the agent HAD while acting; (2) measures the twin it ENDED with.

Ground truth (environment_files/) is used post-hoc only; the golden runs
never saw it.  Run:  uv run python experiment/world_model_accuracy/run_world_model_accuracy.py
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import (GroundTruth, TwinModel, distinct_actions_used, even_sample,
                    golden_runs, grid_compare, load_actions, load_receipts,
                    load_transitions, write_json, SIMPLE_ACTIONS)

MAX_STATES = 100          # sampled visited states per game (evenly spaced)
MAX_CLICKS = 8            # sampled off-log clicks per state (click games)
TIME_BOX_S = 150          # per-game wall cap for the branch sweep
SEED = 7


# --------------------------------------------------------------------------
def replay_fidelity(model: TwinModel, trans: list[dict]) -> dict:
    exact = 0
    cell_sum = 0.0
    for t in trans:
        pred = model.step(t["prev"], t["action"])
        ok, frac = grid_compare(pred, t["next"])
        exact += ok
        cell_sum += frac
    n = len(trans)
    return {"n": n, "exact": exact, "exact_rate": exact / n if n else None,
            "mean_cell_agreement": cell_sum / n if n else None}


# --------------------------------------------------------------------------
def online_accuracy(run: Path) -> dict:
    """Recompute acting-time accuracy from the committed receipts,
    including the first-seen / recurring split (a pair is first-seen when
    no earlier logged transition had the same (prev, action))."""
    receipts = load_receipts(run)
    subs = {e["step"]: e for e in receipts if e.get("event") == "submitted"}
    matches = {}
    for e in receipts:
        if e.get("event") == "observed":
            matches[e.get("submitted_step")] = bool(e.get("prediction_match"))
    trans = load_transitions(run)
    actions = load_actions(run)
    # walk the log in submission order to tag first-seen pairs
    def pkey(prev, action):
        h = hashlib.sha256()
        h.update(json.dumps(prev, separators=(",", ":")).encode())
        h.update(action.encode())
        return h.digest()
    seen: set[bytes] = set()
    first_seen_steps: set[int] = set()
    ti = 0
    step_of_trans: dict[int, int] = {}
    # transitions align with actions in order (level crossings dropped);
    # match greedily by (action, chain) as in common.GroundTruth
    grids_ok = True
    for a in actions:
        s = a["action"]
        if ti < len(trans) and trans[ti]["action"] == s:
            k = pkey(trans[ti]["prev"], s)
            if k not in seen:
                first_seen_steps.add(a["step"])
                seen.add(k)
            step_of_trans[ti] = a["step"]
            ti += 1
    out = {"model_preds": 0, "model_exact": 0,
           "first_seen": 0, "first_seen_exact": 0,
           "recurring": 0, "recurring_exact": 0,
           "probes": sum(1 for e in subs.values() if e.get("mode") == "PROBE")}
    for step, e in subs.items():
        if e.get("mode") != "MODEL" or step not in matches:
            continue
        out["model_preds"] += 1
        out["model_exact"] += matches[step]
        if step in first_seen_steps:
            out["first_seen"] += 1
            out["first_seen_exact"] += matches[step]
        else:
            out["recurring"] += 1
            out["recurring_exact"] += matches[step]
    return out


# --------------------------------------------------------------------------
def branch_sweep(game: str, run: Path, model: TwinModel) -> dict:
    """Off-log (and on-log) agreement between twin and true engine."""
    probe = GroundTruth(game, run)  # pass 1: verify + locate usable prefix
    n_rec = probe.verified_records
    info = {"replay_full": probe.verified, "replay_verified_records": n_rec,
            "replay_total_records": len(probe.records),
            "engine_version": probe.version,
            "replay_mismatch_step": probe.mismatch_step}
    if n_rec == 0:
        info.update({"skipped": "engine replay could not be verified"})
        return info
    idx = even_sample(n_rec, MAX_STATES)
    steps = [probe.records[i].step for i in idx]
    gt = GroundTruth(game, run, snapshot_steps=set(steps))  # pass 2: snapshots
    rec_by_step = {r.step: r for r in gt.records}
    actions_all = load_actions(run)
    clicks = [s for s in distinct_actions_used(actions_all) if s.startswith("ACTION6:")]
    rng = random.Random(f"{SEED}:{game}")

    rows = []  # one dict per probe
    t0 = time.monotonic()
    states_done = 0
    for step in steps:
        if time.monotonic() - t0 > TIME_BOX_S:
            break
        rec = rec_by_step[step]
        snap = gt.snapshot(step)
        if snap is None:
            continue
        taken = rec.action
        avail = [a for a in rec.available if a in SIMPLE_ACTIONS]
        probe_actions = list(avail)
        if "ACTION6" in rec.available and clicks:
            pool = [c for c in clicks if c != taken]
            k = min(MAX_CLICKS, len(pool))
            probe_actions += rng.sample(pool, k)
        if taken not in probe_actions:
            probe_actions.append(taken)
        for act in probe_actions:
            on_log = act == taken
            if on_log:
                true_grid = rec.grid_after
                true_level = rec.level_after
                true_state = rec.state_after
            else:
                br = gt.branch(snap, act)
                if br is None:
                    continue
                true_grid, true_level, true_state = br.grid, br.levels_completed, br.state
            pred = model.step(rec.grid_before, act)
            exact, frac = grid_compare(pred, true_grid)
            rows.append({
                "on_log": on_log,
                "exact": exact,
                "cell": frac,
                "crossed": true_level != rec.level_before or true_state != "NOT_FINISHED",
                "model_error": pred is None,
            })
        states_done += 1

    def agg(sel):
        n = len(sel)
        return {"n": n,
                "exact_rate": sum(r["exact"] for r in sel) / n if n else None,
                "mean_cell": sum(r["cell"] for r in sel) / n if n else None,
                "model_error_rate": sum(r["model_error"] for r in sel) / n if n else None}

    off = [r for r in rows if not r["on_log"]]
    off_same = [r for r in off if not r["crossed"]]
    on = [r for r in rows if r["on_log"]]
    info.update({
        "states_sampled": states_done,
        "states_planned": len(steps),
        "sweep_seconds": round(time.monotonic() - t0, 1),
        "off_log": agg(off),
        "off_log_same_level": agg(off_same),
        "off_log_crossing": agg([r for r in off if r["crossed"]]),
        "on_log": agg(on),
        "on_log_same_level": agg([r for r in on if not r["crossed"]]),
    })
    return info


# --------------------------------------------------------------------------
def main() -> None:
    runs = golden_runs()
    per_game = {}
    for game, run in runs.items():
        t0 = time.time()
        model = TwinModel(game, run)
        trans = load_transitions(run)
        fid = replay_fidelity(model, trans)
        onl = online_accuracy(run)
        sweep = branch_sweep(game, run, model)
        per_game[game] = {"replay_fidelity": fid, "online": onl, "sweep": sweep,
                          "model_step_errors": model.step_errors}
        os_ = sweep.get("off_log_same_level", {})
        print(f"{game}: fid {fid['exact']}/{fid['n']}"
              f" | online MODEL {onl['model_exact']}/{onl['model_preds']}"
              f" | off-log same-level exact "
              f"{(os_.get('exact_rate') if os_ else None)} (n={os_.get('n') if os_ else 0})"
              f" | {time.time()-t0:.0f}s")

    # ---- aggregates ------------------------------------------------------
    def pool(key1, key2):
        num = den = 0
        for g in per_game.values():
            blk = g["sweep"].get(key1)
            if blk and blk.get("n"):
                num += blk[key2] * blk["n"] if key2 != "n" else 0
                den += blk["n"]
        return num, den

    def pooled_rate(key1, rate_key):
        num = den = 0
        for g in per_game.values():
            blk = g["sweep"].get(key1)
            if blk and blk.get("n") and blk.get(rate_key) is not None:
                num += blk[rate_key] * blk["n"]
                den += blk["n"]
        return (num / den if den else None), den

    fid_n = sum(g["replay_fidelity"]["n"] for g in per_game.values())
    fid_exact = sum(g["replay_fidelity"]["exact"] for g in per_game.values())
    fid_cell = sum(g["replay_fidelity"]["mean_cell_agreement"] * g["replay_fidelity"]["n"]
                   for g in per_game.values()) / fid_n

    onl_tot = {k: sum(g["online"][k] for g in per_game.values())
               for k in ["model_preds", "model_exact", "first_seen",
                         "first_seen_exact", "recurring", "recurring_exact", "probes"]}

    agg = {
        "replay_fidelity_pooled": {
            "n": fid_n, "exact": fid_exact, "exact_rate": fid_exact / fid_n,
            "mean_cell_agreement": fid_cell},
        "online_pooled": {
            **onl_tot,
            "model_exact_rate": onl_tot["model_exact"] / onl_tot["model_preds"],
            "first_seen_rate": onl_tot["first_seen_exact"] / onl_tot["first_seen"],
            "recurring_rate": onl_tot["recurring_exact"] / onl_tot["recurring"]},
        "off_log_pooled": {},
        "games_full_replay": sum(1 for g in per_game.values()
                                 if g["sweep"].get("replay_full")),
    }
    for key in ["off_log", "off_log_same_level", "off_log_crossing", "on_log",
                "on_log_same_level"]:
        r, n = pooled_rate(key, "exact_rate")
        c, _ = pooled_rate(key, "mean_cell")
        agg["off_log_pooled"][key] = {"n": n, "exact_rate": r, "mean_cell": c}
    macro = [g["sweep"]["off_log_same_level"]["exact_rate"] for g in per_game.values()
             if g["sweep"].get("off_log_same_level", {}).get("n")]
    agg["off_log_same_level_macro_mean"] = sum(macro) / len(macro)

    # Some models keep module-level call counters (sp80 documents this in its
    # own header) and are only well-defined when stepped in log order; the
    # interleaved sweep breaks them.  Detect: replay fidelity (in-order) far
    # above the sweep's on-log agreement (interleaved) on the same pairs.
    for g, blk in per_game.items():
        fid_rate = blk["replay_fidelity"]["exact_rate"]
        on = blk["sweep"].get("on_log_same_level") or {}
        blk["order_sensitive"] = bool(
            on.get("n") and fid_rate is not None
            and fid_rate - on["exact_rate"] > 0.05)
    sens = sorted(g for g, blk in per_game.items() if blk["order_sensitive"])
    agg["order_sensitive_games"] = sens
    num = den = csum = 0
    for g, blk in per_game.items():
        if g in sens:
            continue
        b = blk["sweep"].get("off_log_same_level")
        if b and b.get("n"):
            num += b["exact_rate"] * b["n"]
            csum += b["mean_cell"] * b["n"]
            den += b["n"]
    agg["off_log_same_level_excl_order_sensitive"] = {
        "n": den, "exact_rate": num / den if den else None,
        "mean_cell": csum / den if den else None, "excluded": sens}

    out = {"config": {"max_states": MAX_STATES, "max_clicks": MAX_CLICKS,
                      "time_box_s": TIME_BOX_S, "seed": SEED},
           "per_game": per_game, "aggregate": agg}
    write_json(HERE / "results.json", out)

    a = agg
    print("\n== aggregate ==")
    print(f"final-twin replay fidelity : {fid_exact}/{fid_n} = {fid_exact/fid_n:.3f}"
          f"  mean cell {fid_cell:.4f}")
    print(f"online MODEL (recomputed)  : {onl_tot['model_exact']}/{onl_tot['model_preds']}"
          f" = {onl_tot['model_exact']/onl_tot['model_preds']:.3f}  probes {onl_tot['probes']}")
    print(f"online first-seen          : {onl_tot['first_seen_exact']}/{onl_tot['first_seen']}"
          f" = {onl_tot['first_seen_exact']/onl_tot['first_seen']:.3f}")
    print(f"online recurring           : {onl_tot['recurring_exact']}/{onl_tot['recurring']}"
          f" = {onl_tot['recurring_exact']/onl_tot['recurring']:.3f}")
    for key, blk in a["off_log_pooled"].items():
        print(f"{key:22}: n={blk['n']} exact={blk['exact_rate']:.3f}"
              f" cell={blk['mean_cell']:.4f}" if blk["n"] else f"{key}: n=0")
    ex = a["off_log_same_level_excl_order_sensitive"]
    print(f"off-log excl order-sensitive {ex['excluded']}: n={ex['n']}"
          f" exact={ex['exact_rate']:.3f} cell={ex['mean_cell']:.4f}")


if __name__ == "__main__":
    main()
