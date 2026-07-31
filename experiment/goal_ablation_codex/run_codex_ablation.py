#!/usr/bin/env python3
"""Goal-setting ablation, arm 2: codex picks the action when there is no goal.

A reviewer asked what TWIN would do if, instead of planning to a discovered
goal predicate, it simply "prompted codex to take an action whenever you
can't find a plan achieving the goal (include the current source code of the
world model, plus the latest observation in the prompt)".  This script runs
exactly that as an offline counterfactual inside the real game engines.

Protocol, per level of each subset game:

1. The level-start engine state is taken from the golden run's verified
   replay (`experiment/common.GroundTruth`), deep-copied so the golden
   artifacts stay read-only.
2. At every step a clean staging directory is built OUTSIDE the repo,
   holding only (a) the banked twin's `model.py` with `goal_reached`
   replaced by a reject-all stub and every occurrence of the game id
   redacted, (b) `observation.txt` with the current 64x64 grid and the
   engine's available actions, and (c) an EMPTY `transitions.jsonl` when the
   model reads one next to itself (so importing it does not crash).
   `codex exec` is invoked with that directory as its working root, sandbox
   read-only, web search disabled, reasoning effort low.
3. The reply is parsed to one action string; the REAL engine steps it.
   Loop until the level completes or the step cap.

Integrity.  codex never sees `environment_files/`, `scripts/ground_truth/`,
the golden run directory, the run's transition log, or the game id.  Every
invocation's staged file list (name + sha256) is recorded in results.json,
and the full codex stdout of every call is scanned for forbidden strings.

Disclosure.  `goal_reached` is stubbed because the learned goal predicate IS
the component being ablated: leaving it in the staged model.py would hand
codex the discovered goal in source form and measure nothing.  Helper
functions that the predicate used remain in the file; they are part of the
dynamics model the reviewer asked to include.

Run:  uv run python experiment/goal_ablation_codex/run_codex_ablation.py
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import GroundTruth, golden_runs, load_result, write_json  # noqa: E402

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

GAMES = ["ft09", "cd82", "sb26", "lp85", "r11l"]
STEP_CAP = 40                 # codex-chosen actions per level
MAX_CONCURRENT = 3            # concurrent codex calls
GLOBAL_BUDGET_S = 100 * 60    # hard kill switch on total elapsed
CALL_TIMEOUT_S = 180          # per codex exec call
SMOKE_LATENCY_LIMIT_S = 90    # mean latency above this halves the subset
HALVED_SUBSET = ["ft09", "cd82", "sb26"]
MAX_RESETS = 20               # auto-RESET submissions per level (deaths)
REPLY_KEEP = 300              # chars of the codex reply kept in results.json

CODEX_BIN = os.environ.get("ARC_CODEX_BIN", "codex")
CODEX_ARGS = [
    "exec",
    "-s", "read-only",
    "--skip-git-repo-check",
    "--ephemeral",
    "-c", 'web_search="disabled"',          # >=0.144 ignores --disable web_search
    "-c", 'model_reasoning_effort="low"',
]

# The verbatim, fixed prompt handed to every codex invocation.
PROMPT = (
    "You are playing an unknown grid game. The file model.py is your current "
    "learned world model of its dynamics (its goal predicate is unknown). "
    "observation.txt holds the current 64x64 grid (one row per line, cells as "
    "color digits/letters) and the available actions. Choose the single next "
    "action most likely to make progress toward completing the level. Reply "
    "with EXACTLY one action string, nothing else: one of the listed actions, "
    "e.g. ACTION1 or ACTION6:x,y."
)

RETRY_SUFFIX = (
    "\n\nYour previous reply did not contain a valid action string. Reply with "
    "EXACTLY one action string and nothing else."
)

OBSERVATION_TEMPLATE = """step {step} of {cap} in this level

grid {h}x{w}, one row per line, row y=0 first, each cell one hex digit (color id 0-f):
{grid}

available actions: {actions}
ACTION6 needs a click target: ACTION6:x,y with x the column (0-{xmax}) and y the row (0-{ymax}).
"""

GOAL_STUB = (
    "def goal_reached(grid):\n"
    "    # ABLATED: the learned goal predicate is withheld in this condition.\n"
    "    return False\n"
)

# strings codex must never emit (would mean it read something it must not)
FORBIDDEN = ["environment_files", "ground_truth", "arcpilot", "golden/runs",
             "arcengine", "arc_agi"] + GAMES

RESULTS = HERE / "results.json"
CALLS_LOG = HERE / "codex_calls.jsonl"

_print_lock = threading.Lock()
_log_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# staging
# --------------------------------------------------------------------------

def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def stub_goal_reached(src: str) -> tuple[str, bool]:
    """Replace the top-level goal_reached function (docstring included)."""
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "goal_reached":
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            end = node.end_lineno
            out = lines[:start] + GOAL_STUB.rstrip("\n").splitlines() + lines[end:]
            return "\n".join(out) + "\n", True
    return src, False


def redact_game(src: str, game: str) -> tuple[str, int]:
    pat = re.compile(re.escape(game), re.IGNORECASE)
    return pat.sub("GAME", src), len(pat.findall(src))


def prepare_model(game: str, run: Path) -> dict:
    """Stubbed + redacted model source and the metadata that proves it."""
    raw = (run / "model.py").read_text()
    stubbed, ok = stub_goal_reached(raw)
    redacted, n = redact_game(stubbed, game)
    needs_trans = "transitions.jsonl" in redacted
    return {"src": redacted, "goal_stubbed": ok, "redactions": n,
            "needs_empty_transitions": needs_trans,
            "golden_model_sha256": sha(raw), "staged_model_sha256": sha(redacted),
            "golden_model_lines": len(raw.splitlines()),
            "staged_model_lines": len(redacted.splitlines())}


def render_grid(grid) -> str:
    return "\n".join("".join(format(v & 0xF, "x") for v in row) for row in grid)


def observation_text(grid, actions: list[str], step: int) -> str:
    h, w = len(grid), len(grid[0])
    return OBSERVATION_TEMPLATE.format(
        step=step, cap=STEP_CAP, h=h, w=w, grid=render_grid(grid),
        actions=", ".join(actions), xmax=w - 1, ymax=h - 1)


# --------------------------------------------------------------------------
# codex invocation
# --------------------------------------------------------------------------

ACTION_RE = re.compile(r"\bACTION([1-7])\b(?:\s*:\s*(\d{1,3})\s*,\s*(\d{1,3}))?")


def call_codex(model_src: str, model_meta: dict, obs: str,
               retry: bool) -> dict:
    """One staged, sandboxed codex exec call.  Returns reply + provenance."""
    stage = Path(tempfile.mkdtemp(prefix="gridtask_"))
    try:
        (stage / "model.py").write_text(model_src)
        (stage / "observation.txt").write_text(obs)
        if model_meta["needs_empty_transitions"]:
            (stage / "transitions.jsonl").write_text("")
        staged = sorted(p.name for p in stage.iterdir())
        manifest = [{"name": n, "sha256": sha((stage / n).read_text()),
                     "bytes": (stage / n).stat().st_size} for n in staged]
        prompt = PROMPT + (RETRY_SUFFIX if retry else "")
        # the reply file lives OUTSIDE the staging dir so codex never sees it
        fd_out, out_path = tempfile.mkstemp(prefix="gridreply_", suffix=".txt")
        os.close(fd_out)
        out = Path(out_path)
        cmd = [CODEX_BIN, *CODEX_ARGS, "-C", str(stage), "-o", str(out), prompt]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL,
                                  timeout=CALL_TIMEOUT_S)
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as e:
            stdout = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = "TIMEOUT"
            rc = -1
        latency = time.monotonic() - t0
        reply = out.read_text().strip() if out.exists() else ""
        out.unlink(missing_ok=True)
        if not reply:                              # fall back to the event stream
            reply = stdout.strip().splitlines()[-1] if stdout.strip() else ""
        blob = (stdout + stderr).lower()
        hits = sorted({f for f in FORBIDDEN if f.lower() in blob})
        return {"reply": reply[:REPLY_KEEP], "latency_s": round(latency, 2),
                "returncode": rc, "staged": manifest,
                "leak_scan": "clean" if not hits else "HIT",
                "leak_hits": hits, "stderr_tail": stderr[-200:] if rc != 0 else ""}
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def parse_reply(reply: str, available: list[str], w: int, h: int) -> str | None:
    for m in ACTION_RE.finditer(reply):
        name = f"ACTION{m.group(1)}"
        if name not in available:
            continue
        if name == "ACTION6":
            if m.group(2) is None:
                continue
            x, y = int(m.group(2)), int(m.group(3))
            if not (0 <= x < w and 0 <= y < h):
                continue
            return f"ACTION6:{x},{y}"
        return name
    return None


def fallback_action(available: list[str]) -> str:
    for a in ("ACTION5", "ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION7"):
        if a in available:
            return a
    return "ACTION6:0,0"


# --------------------------------------------------------------------------
# engine driving
# --------------------------------------------------------------------------

def engine_step(game_obj, action: str):
    from arcengine import ActionInput, GameAction
    from common import parse_action
    name, x, y = parse_action(action)
    data = {"x": x, "y": y} if x is not None else {}
    return game_obj.perform_action(ActionInput(id=GameAction[name], data=data),
                                   raw=True)


def frame_of(fd):
    from arcengine import GameAction
    last = fd.frame[-1]
    if hasattr(last, "tolist"):
        last = last.tolist()
    grid = [list(map(int, row)) for row in last]
    acts = []
    for i in getattr(fd, "available_actions", []) or []:
        try:
            acts.append(GameAction.from_id(i).name)
        except Exception:
            pass
    return grid, [a for a in acts if a != "RESET"], fd.state.name, int(fd.levels_completed)


def run_level(game: str, level: int, snap, start_grid, start_actions,
              model_meta: dict, deadline: float, calls_sink) -> dict:
    """One level: up to STEP_CAP codex-chosen actions in the real engine."""
    src = model_meta["src"]
    game_obj = copy.deepcopy(snap)
    grid = [row[:] for row in start_grid]
    avail = [a for a in start_actions if a != "RESET"]
    h, w = len(grid), len(grid[0])
    out = {"level": level, "steps": [], "auto_resets": 0,
           "codex_calls": 0, "parse_retries": 0, "parse_fallbacks": 0,
           "leak_hits": 0}
    resets = 0
    for i in range(STEP_CAP):
        if time.monotonic() > deadline:
            out["status"] = "incomplete_time_budget"
            out["stopped_at_step"] = i
            return out
        obs = observation_text(grid, avail, i + 1)
        rec = call_codex(src, model_meta, obs, retry=False)
        out["codex_calls"] += 1
        action = parse_reply(rec["reply"], avail, w, h)
        parse = "ok"
        if action is None:
            out["parse_retries"] += 1
            rec2 = call_codex(src, model_meta, obs, retry=True)
            out["codex_calls"] += 1
            action = parse_reply(rec2["reply"], avail, w, h)
            parse = "retry_ok" if action else "fallback"
            rec = {**rec, "retry": rec2}
            if action is None:
                out["parse_fallbacks"] += 1
                action = fallback_action(avail)
        if rec["leak_scan"] == "HIT":
            out["leak_hits"] += 1
        with _log_lock:
            calls_sink.write(json.dumps(
                {"game": game, "level": level, "step": i, "action": action,
                 "parse": parse, "obs_sha256": sha(obs), **rec}) + "\n")
            calls_sink.flush()

        try:
            fd = engine_step(game_obj, action)
        except Exception as e:                      # illegal action: treat as no-op
            out["steps"].append({"i": i, "action": action, "parse": parse,
                                 "latency_s": rec["latency_s"],
                                 "error": f"{type(e).__name__}: {e}"[:120]})
            continue
        grid, avail, state, lvl = frame_of(fd)
        out["steps"].append({"i": i, "action": action, "parse": parse,
                             "latency_s": rec["latency_s"], "state": state,
                             "levels_completed": lvl,
                             "staged": [f["name"] + ":" + f["sha256"][:12]
                                        for f in rec["staged"]],
                             "leak_scan": rec["leak_scan"]})
        if lvl > level or state == "WIN":
            out["status"] = "completed"
            out["actions_used"] = i + 1
            return out
        if state == "GAME_OVER":
            resets += 1
            out["auto_resets"] = resets
            if resets > MAX_RESETS:
                out["status"] = "reset_cap"
                return out
            fd = engine_step(game_obj, "RESET")
            grid, avail, state, lvl = frame_of(fd)
    out["status"] = "step_cap"
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def build_tasks(games: list[str]) -> tuple[list[dict], dict]:
    """Level-start snapshots + per-game metadata, from the verified replays."""
    runs = golden_runs()
    tasks: list[dict] = []
    meta: dict = {}
    for g in games:
        run = runs[g]
        probe = GroundTruth(g, run)
        recs = probe.records[:probe.verified_records]
        starts: dict[int, int] = {}
        comps: dict[int, int] = {}
        for i, r in enumerate(recs):
            starts.setdefault(r.level_before, i)
            if r.level_after > r.level_before or r.state_after == "WIN":
                comps.setdefault(r.level_before, i)
        steps = {recs[i].step for i in starts.values()}
        gt = GroundTruth(g, run, snapshot_steps=steps)
        recs = gt.records[:gt.verified_records]
        mm = prepare_model(g, run)
        meta[g] = {k: v for k, v in mm.items() if k != "src"}
        meta[g].update({"run": str(run.relative_to(Path(__file__).resolve().parents[2])),
                        "replay_verified": gt.verified,
                        "engine_version": gt.version,
                        "twin_actions_per_level": {},
                        "levels": {}})
        for L, si in sorted(starts.items()):
            ci = comps.get(L)
            meta[g]["twin_actions_per_level"][str(L)] = (ci - si + 1) if ci is not None else None
            snap = gt.snapshot(recs[si].step)
            if snap is None:
                meta[g]["levels"][str(L)] = {"level": L, "status": "no_snapshot"}
                continue
            tasks.append({"game": g, "level": L, "snap": snap,
                          "grid": recs[si].grid_before,
                          "actions": list(recs[si].available),
                          "model": mm})
        log(f"{g}: {len(starts)} levels, replay_verified={gt.verified}, "
            f"goal_stubbed={mm['goal_stubbed']}, redactions={mm['redactions']}")
    # interleave: all level-0s first, then level-1s, ...  Partial runs then
    # give comparable coverage across games instead of finishing one game.
    tasks.sort(key=lambda t: (t["level"], games.index(t["game"])))
    return tasks, meta


def smoke_test(tasks: list[dict]) -> tuple[bool, list[float], list[str]]:
    """3 end-to-end calls on one ft09 level-1 state."""
    t = next(t for t in tasks if t["game"] == "ft09" and t["level"] == 1)
    grid = t["grid"]
    avail = [a for a in t["actions"] if a != "RESET"]
    h, w = len(grid), len(grid[0])
    obs = observation_text(grid, avail, 1)
    lats, acts = [], []
    for k in range(3):
        rec = call_codex(t["model"]["src"], t["model"], obs, retry=False)
        act = parse_reply(rec["reply"], avail, w, h)
        lats.append(rec["latency_s"])
        acts.append(act or f"<unparsed:{rec['reply'][:60]!r}>")
        log(f"  smoke {k + 1}/3  rc={rec['returncode']}  {rec['latency_s']}s  "
            f"leak={rec['leak_scan']}  -> {acts[-1]}")
        if rec["returncode"] != 0 and act is None:
            return False, lats, acts
    if not any(a and not a.startswith("<") for a in acts):
        return False, lats, acts
    # engine must accept one of them
    good = next(a for a in acts if a and not a.startswith("<"))
    try:
        fd = engine_step(copy.deepcopy(t["snap"]), good)
        _g, _a, state, lvl = frame_of(fd)
        log(f"  smoke engine step {good} -> state={state} levels={lvl}")
    except Exception as e:
        log(f"  smoke engine step FAILED: {e}")
        return False, lats, acts
    return True, lats, acts


def main() -> None:
    t_start = time.monotonic()
    deadline = t_start + GLOBAL_BUDGET_S
    games = list(GAMES)

    log("building level-start snapshots from the verified replays ...")
    tasks, meta = build_tasks(games)
    log(f"{len(tasks)} levels queued")

    log("SMOKE TEST: 3 codex exec calls on ft09 level 1 ...")
    ok, lats, acts = smoke_test(tasks)
    mean_lat = sum(lats) / len(lats) if lats else 0.0
    smoke = {"passed": ok, "latencies_s": lats, "actions": acts,
             "mean_latency_s": round(mean_lat, 2)}
    if not ok:
        write_json(RESULTS, {"smoke": smoke, "aborted": "smoke test failed"})
        log("SMOKE TEST FAILED -- aborting, no budget burned.")
        sys.exit(1)
    log(f"smoke test PASSED  mean latency {mean_lat:.1f}s")
    if os.environ.get("SMOKE_ONLY"):
        write_json(RESULTS, {"smoke": smoke, "smoke_only": True})
        return
    if mean_lat > SMOKE_LATENCY_LIMIT_S:
        games = list(HALVED_SUBSET)
        tasks = [t for t in tasks if t["game"] in games]
        smoke["subset_halved"] = True
        log(f"mean latency > {SMOKE_LATENCY_LIMIT_S}s: subset halved to {games}")

    # resume: keep finished levels from a previous invocation
    prior = {}
    if RESULTS.exists():
        try:
            old = json.loads(RESULTS.read_text())
            for g, gd in old.get("games", {}).items():
                for lk, lv in gd.get("levels", {}).items():
                    if lv.get("status") in ("completed", "step_cap", "reset_cap"):
                        prior[(g, int(lk))] = lv
        except Exception:
            pass
    if prior:
        log(f"resuming: {len(prior)} levels already banked")
    for (g, L), lv in prior.items():
        if g in meta:
            meta[g]["levels"][str(L)] = lv
    tasks = [t for t in tasks if (t["game"], t["level"]) not in prior]

    calls_sink = open(CALLS_LOG, "a")
    done = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as ex:
        futs = {ex.submit(run_level, t["game"], t["level"], t["snap"], t["grid"],
                          t["actions"], t["model"], deadline, calls_sink): t
                for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"level": t["level"], "status": "error",
                       "error": f"{type(e).__name__}: {e}"[:200], "steps": []}
            meta[t["game"]]["levels"][str(t["level"])] = res
            done += 1
            log(f"{t['game']} L{t['level']}: {res['status']} "
                f"calls={res.get('codex_calls')} "
                f"used={res.get('actions_used')} "
                f"({done}/{len(tasks)}, {(time.monotonic() - t_start) / 60:.0f} min)")
            _save(meta, smoke, games, t_start)
    calls_sink.close()
    _save(meta, smoke, games, t_start)


def finalize() -> None:
    """Close out a stopped run: mark every level that was never reached as
    ``incomplete_time_budget`` and recompute the aggregates from what ran.
    Nothing is invented for unreached levels.  Idempotent.

    Run:  uv run python experiment/goal_ablation_codex/run_codex_ablation.py --finalize
    """
    d = json.loads(RESULTS.read_text())
    TERMINAL = ("completed", "step_cap", "reset_cap")
    for g, gd in d["games"].items():
        for L in gd["twin_actions_per_level"]:
            lv = gd["levels"].get(L)
            if lv is None or lv.get("status") not in TERMINAL:
                gd["levels"][L] = {"level": int(L),
                                   "status": "incomplete_time_budget",
                                   "steps": [], "codex_calls": 0}
    lats = [s["latency_s"] for gd in d["games"].values()
            for lv in gd["levels"].values() for s in lv.get("steps", [])]
    lats.sort()
    per_game = {}
    for g, gd in d["games"].items():
        lvls = gd["levels"]
        twin = gd["twin_actions_per_level"]
        ran = [L for L in sorted(lvls, key=int)
               if lvls[L]["status"] in TERMINAL]
        comp = [L for L in ran if lvls[L]["status"] == "completed"]
        used = sorted(lvls[L]["actions_used"] for L in comp)
        twin_matched = sorted(twin[L] for L in comp if twin.get(L) is not None)
        per_game[g] = {
            "levels_total": len(twin),
            "levels_run": len(ran),
            "levels_run_ids": [int(L) for L in ran],
            "levels_completed": len(comp),
            "levels_completed_ids": [int(L) for L in comp],
            "levels_incomplete_time_budget": [
                int(L) for L in sorted(lvls, key=int)
                if lvls[L]["status"] == "incomplete_time_budget"],
            "codex_actions_on_completed": [lvls[L]["actions_used"] for L in comp],
            "median_codex_actions_completed": (used[len(used) // 2] if used else None),
            "twin_actions_on_same_levels": [twin[L] for L in comp],
            "median_twin_actions_same_levels": (twin_matched[len(twin_matched) // 2]
                                                if twin_matched else None),
            "twin_actions_per_level": twin,
            "twin_actions_total": sum(v for v in twin.values() if v is not None),
            "codex_calls": sum(lvls[L].get("codex_calls", 0) for L in lvls),
        }
    d["aggregate"] = {
        "per_game": per_game,
        "levels_total": sum(v["levels_total"] for v in per_game.values()),
        "levels_run": sum(v["levels_run"] for v in per_game.values()),
        "levels_completed": sum(v["levels_completed"] for v in per_game.values()),
        "levels_step_cap": sum(v["levels_run"] - v["levels_completed"]
                               for v in per_game.values()),
        "levels_incomplete_time_budget": sum(
            len(v["levels_incomplete_time_budget"]) for v in per_game.values()),
        "codex_calls": sum(v["codex_calls"] for v in per_game.values()),
        "latency_median_s": lats[len(lats) // 2] if lats else None,
        "latency_mean_s": round(sum(lats) / len(lats), 2) if lats else None,
        "latency_max_s": lats[-1] if lats else None,
        "leak_hits": sum(lv.get("leak_hits", 0) for gd in d["games"].values()
                         for lv in gd["levels"].values()),
        "parse_retries": sum(lv.get("parse_retries", 0) for gd in d["games"].values()
                             for lv in gd["levels"].values()),
        "parse_fallbacks": sum(lv.get("parse_fallbacks", 0) for gd in d["games"].values()
                               for lv in gd["levels"].values()),
        "stopped_early": True,
        "stop_reason": "wall-clock budget: the run was stopped after the levels "
                       "above; unreached levels are marked incomplete_time_budget",
    }
    write_json(RESULTS, d)


def _save(meta, smoke, games, t_start) -> None:
    lats = [s["latency_s"] for g in meta.values()
            for lv in g["levels"].values() for s in lv.get("steps", [])]
    lats_sorted = sorted(lats)
    per_game = {}
    for g, gd in meta.items():
        lvls = list(gd["levels"].values())
        ran = [l for l in lvls if l.get("status") in ("completed", "step_cap", "reset_cap")]
        comp = [l for l in ran if l["status"] == "completed"]
        used = sorted(l["actions_used"] for l in comp)
        per_game[g] = {
            "levels_total": len(gd["twin_actions_per_level"]),
            "levels_run": len(ran),
            "levels_completed": len(comp),
            "median_actions_completed": (used[len(used) // 2] if used else None),
            "twin_actions_per_level": gd["twin_actions_per_level"],
            "twin_actions_total": sum(v for v in gd["twin_actions_per_level"].values()
                                      if v is not None),
            "codex_calls": sum(l.get("codex_calls", 0) for l in lvls),
        }
    write_json(RESULTS, {
        "config": {
            "games": games, "step_cap": STEP_CAP,
            "max_concurrent": MAX_CONCURRENT,
            "global_budget_s": GLOBAL_BUDGET_S,
            "call_timeout_s": CALL_TIMEOUT_S,
            "codex_bin": CODEX_BIN, "codex_args": CODEX_ARGS,
            "seeds": 1, "randomness": "codex sampling only",
            "goal_reached": "replaced by a reject-all stub (ablated component)",
            "game_id_redacted": True,
        },
        "prompt_template": PROMPT,
        "retry_suffix": RETRY_SUFFIX,
        "observation_template": OBSERVATION_TEMPLATE,
        "goal_stub": GOAL_STUB,
        "smoke": smoke,
        "games": meta,
        "aggregate": {
            "per_game": per_game,
            "levels_run": sum(v["levels_run"] for v in per_game.values()),
            "levels_completed": sum(v["levels_completed"] for v in per_game.values()),
            "codex_calls": sum(v["codex_calls"] for v in per_game.values()),
            "latency_median_s": (lats_sorted[len(lats_sorted) // 2]
                                 if lats_sorted else None),
            "latency_mean_s": (round(sum(lats) / len(lats), 2) if lats else None),
            "latency_max_s": (lats_sorted[-1] if lats_sorted else None),
            "leak_hits": sum(l.get("leak_hits", 0) for g in meta.values()
                             for l in g["levels"].values()),
            "parse_retries": sum(l.get("parse_retries", 0) for g in meta.values()
                                 for l in g["levels"].values()),
            "parse_fallbacks": sum(l.get("parse_fallbacks", 0) for g in meta.values()
                                   for l in g["levels"].values()),
            "elapsed_min": round((time.monotonic() - t_start) / 60, 1),
        },
    })


if __name__ == "__main__":
    if "--finalize" in sys.argv:
        finalize()
    else:
        main()
