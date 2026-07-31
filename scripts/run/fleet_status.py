"""Fleet monitor: one status table across all campaign runs.

Scans one or more runs roots (each holding <game>/<timestamp>_<policy>_<model>/
run dirs), classifies every run (RUN / DONE / WON / STALL / CRASH / INVALID),
and writes a STATUS.md scoreboard into each root. In --watch mode it loops
forever so an open editor/`cat` always shows the fleet's live state — the
paper-campaign babysitter.

Usage:
    uv run python scripts/run/fleet_status.py runs/twin-test-2026-07-12 [more roots]
    uv run python scripts/run/fleet_status.py --watch 60 runs/twin-test-2026-07-12
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time

STALL_S = 1200  # no artifact growth for 20 min = something is wrong


def _load_json(path: str) -> dict:
    """Best-effort JSON load (missing/corrupt file -> {})."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _activity_age_s(run: str) -> float:
    """Seconds since any run artifact last grew (inf when none exist)."""
    newest = 0.0
    for name in ("agent.log", "transcript.jsonl", "result.json", "state/actions.jsonl"):
        p = os.path.join(run, name)
        if os.path.exists(p):
            newest = max(newest, os.path.getmtime(p))
    return time.time() - newest if newest else float("inf")


def _proc_alive(run: str) -> bool:
    """True when a player process for this run's game+policy is alive.

    The run dir path never appears in `twin play` command lines, so we
    match the launch signature instead (game dir names may carry a version
    hash suffix — strip it).
    """
    game = os.path.basename(os.path.dirname(run)).split("-")[0]
    policy = os.path.basename(run).split("_")[2] if os.path.basename(run).count("_") >= 2 else ""
    probe = subprocess.run(  # noqa: S603, S607 — read-only pgrep
        ["pgrep", "-f", f"play -p {policy} -g {game}"], capture_output=True
    )
    return probe.returncode == 0


def _status(run: str, res: dict) -> str:
    """Classify one run dir for the fleet table."""
    if os.path.exists(os.path.join(run, "INVALID.md")):
        return "INVALID"
    if res.get("won"):
        return "WON"
    if res.get("complete"):
        return "DONE"
    age = _activity_age_s(run)
    if age < STALL_S:
        return "RUN"  # fresh artifacts are the ground truth of liveness
    return "STALL" if _proc_alive(run) else "CRASH?"


def _row(run: str) -> dict:
    """One table row: identity, progress, cost, health."""
    res = _load_json(os.path.join(run, "result.json"))
    turn = _load_json(os.path.join(run, "state", "turn.json"))
    levels = turn.get("levels_completed", res.get("levels_completed", 0))
    win_levels = turn.get("win_levels", res.get("win_levels", "?"))
    lv = f"{levels}/{win_levels}"
    actions = turn.get(
        "step", res.get("total_steps", res.get("steps", res.get("actions", "")))
    )
    rhae = res.get("rhae_total", res.get("official_rhae", res.get("rhae", 0)))
    return {
        "game": os.path.basename(os.path.dirname(run)),
        "run": os.path.basename(run),
        "status": _status(run, res),
        "levels": lv,
        "actions": str(actions) or "?",
        "rhae": f"{rhae or 0:.3f}",
        "tokens": f"{(res.get('total_tokens') or 0) / 1e6:.2f}M",
        "idle": f"{_activity_age_s(run) / 60:.0f}m",
    }


def _table(rows: list[dict]) -> str:
    """Markdown table for STATUS.md."""
    cols = ["game", "status", "levels", "actions", "rhae", "tokens", "idle", "run"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def _alerts(rows: list[dict]) -> list[str]:
    """Human-readable warnings for runs needing attention."""
    bad = [r for r in rows if r["status"] in ("STALL", "CRASH?")]
    return [f"ATTENTION {r['status']}: {r['game']} ({r['run']}) idle {r['idle']}" for r in bad]


def scan_root(root: str) -> list[dict]:
    """All run rows under one runs root (newest run per game dir last)."""
    runs = sorted(g for g in glob.glob(os.path.join(root, "*", "*")) if os.path.isdir(g))
    return [_row(r) for r in runs]


def write_status(root: str) -> list[str]:
    """Write <root>/STATUS.md; return alert lines."""
    rows = scan_root(root)
    done = sum(r["status"] in ("DONE", "WON") for r in rows)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    body = (
        f"# Fleet status — `{root}`\n\n{stamp} · {len(rows)} runs · "
        f"{done} finished\n\n{_table(rows)}\n"
    )
    alerts = _alerts(rows)
    if alerts:
        body += "\n## Alerts\n\n" + "\n".join(f"- {a}" for a in alerts) + "\n"
    with open(os.path.join(root, "STATUS.md"), "w") as f:
        f.write(body)
    return alerts


def main() -> None:
    """CLI entry: single scan or --watch loop over the given roots."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--watch", type=int, default=0, metavar="SECONDS")
    args = ap.parse_args()
    while True:
        for root in args.roots:
            if os.path.isdir(root):
                for alert in write_status(root):
                    print(f"[{time.strftime('%H:%M:%S')}] {root}: {alert}", flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
