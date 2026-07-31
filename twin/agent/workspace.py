"""Per-game run workspace: seed files + bash/write tool handlers.

Each run gets its own directory under runs/{game_id}/{timestamp}_{model}/
so experiments are automatically organised and never overwrite each other.
Override the root with the TELL_RUNS_DIR env var.

Key invariant: handle_bash enforces FORBIDDEN_TOKENS so the agent can never
read the game's source or held-out data — the world model must be *inferred*
from observed transitions, or the benchmark results are invalid.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime

from .prompts import ARC_UTILS


def make_workspace(
    game_id: str,
    policy: str = "twin",
    model: str = "unknown",
    seed_from: str | None = None,
    memory_files: dict[str, str] | None = None,
    extra_files: dict[str, str] | None = None,
    arc_utils_src: str | None = None,
) -> str:
    """Create runs/{game_id}/{timestamp}_{policy}_{model}/ for this run.

    Args:
        game_id: ARC-AGI-3 game identifier; first path component under the root.
        policy: Policy name baked into the run-directory name.
        model: Model name baked into the run-directory name (slashes slugified).
        seed_from: Prior run directory. When given, each seed file is pre-seeded
            from that run (same relative path) instead of its template — enabling
            inference/execution against an already-built world model; missing
            prior files fall back to the template.
        memory_files: Workspace-relative path -> seed template (paths under
            memory/, per the policy's memory_spec).
        extra_files: Other files to seed (e.g. a model.py stub for the sim
            variant).
        arc_utils_src: Overrides the bundled arc_utils.py source.

    Returns:
        Path of the freshly created workspace directory.
    """
    model_slug = model.replace("/", "-").replace(":", "-")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_root = os.getenv("TELL_RUNS_DIR", "runs")
    ws = os.path.join(runs_root, game_id, f"{ts}_{policy}_{model_slug}")
    os.makedirs(ws, exist_ok=True)
    os.makedirs(os.path.join(ws, "frames"), exist_ok=True)
    # Convention: the agent's own reusable scripts live in tools/ — pre-created
    # so the workspace root stays organized (model.py + memory + data only).
    os.makedirs(os.path.join(ws, "tools"), exist_ok=True)

    # Both memory and extra files (e.g. a seeded twin's model.py) are carried
    # forward from a prior run as the STARTING point; the agent is still free to
    # edit them for the new level.
    for relpath, template in (memory_files or {}).items():
        _seed_file(ws, relpath, template, seed_from)
    for relpath, content in (extra_files or {}).items():
        _seed_file(ws, relpath, content, seed_from)

    with open(os.path.join(ws, "arc_utils.py"), "w") as f:
        f.write(arc_utils_src if arc_utils_src is not None else ARC_UTILS)
    return ws


def _seed_file(ws: str, relpath: str, content: str, seed_from: str | None) -> None:
    """Write one seed file, preferring the prior run's copy when available.

    When ``seed_from`` is set the file at the same relative path in that run
    wins; missing prior files fall back to ``content``.
    """
    if seed_from:
        src = os.path.join(seed_from, relpath)
        if os.path.exists(src):
            with open(src) as sf:
                content = sf.read()
    full = os.path.join(ws, relpath)
    os.makedirs(os.path.dirname(full) or ws, exist_ok=True)
    with open(full, "w") as f:
        f.write(content)


# Paths an agent must never read: doing so would be cheating (reading the game's
# ground-truth transition/reward instead of *inferring* a world model from observed
# transitions, à la WorldCoder). The world model must be learned from interaction.
# This denylist is an integrity guarantee for every reported result — extend it if
# new ground-truth locations appear, but never weaken or bypass it.
FORBIDDEN_TOKENS = (
    "environment_files",
    "paper/data",
    "tests/golden",
    "ground_truth",  # scripts/ground_truth/ — verbatim game-source copies
    "/.git",
    "twin/twin",
    "twin/agent",
    # escape vectors: the agent has no legitimate reason to leave its workspace
    "../",
    "os.pardir",
    "~/",
    "$HOME",
)


def handle_bash(ws: str, command: str, timeout: int = 60) -> str:
    """Run the agent's shell command inside its workspace and report the outcome.

    Commands touching any FORBIDDEN_TOKENS path are refused outright (integrity
    guarantee — see the denylist comment above). Failures never raise: every
    outcome, including timeouts, comes back as an exit_code/stdout/stderr string
    the agent can read.

    Args:
        ws: Workspace directory to run in.
        command: Shell command line (executed with shell=True).
        timeout: Seconds before the command is killed.

    Returns:
        A multi-line "exit_code / stdout / stderr" report with stdout and
        stderr capped, or a JSON error object when the command is blocked.
    """
    hit = next((t for t in FORBIDDEN_TOKENS if t in command), None)
    if hit is not None:
        return json.dumps(
            {
                "ok": False,
                "error": f"BLOCKED: '{hit}' — reading the game's source, held-out data, or "
                "the harness is not allowed. Infer the world model only from the "
                "transitions you observe (transitions.jsonl via arc_utils).",
            }
        )
    try:
        p = subprocess.run(
            command,
            shell=True,
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = (p.stdout or "")[:4000]  # cap (was 8000): keeps grid/transition dumps from
        err = (p.stderr or "")[:1500]  # bloating the resent context — call screen_shot for the grid
        return f"exit_code: {p.returncode}\nstdout:\n{out}\nstderr:\n{err}"
    except subprocess.TimeoutExpired:
        return f"exit_code: -1\nstdout:\n\nstderr:\ntimed out after {timeout}s"
    except Exception as e:  # noqa: BLE001 — agent shell errors must never crash the run
        return f"exit_code: -1\nstdout:\n\nstderr:\n{type(e).__name__}: {e}"


def _resolve_in_ws(ws: str, path: str) -> str | None:
    """Resolve a workspace-relative path, refusing anything that escapes ``ws``.

    Symlink-proof: the REAL resolved path must stay inside the real workspace,
    so a symlink planted via bash cannot redirect a write outside the sandbox.
    """
    rel = os.path.normpath(str(path))
    if os.path.isabs(rel) or rel.startswith(".."):
        return None
    full = os.path.realpath(os.path.join(ws, rel))
    root = os.path.realpath(ws)
    return full if full == root or full.startswith(root + os.sep) else None


def handle_edit(ws: str, path: str, old_str: str, new_str: str, replace_all: bool = False) -> str:
    """Replace exactly one occurrence of ``old_str`` in a workspace file.

    The surgical counterpart to handle_write: model.py repairs shouldn't cost a
    whole-file rewrite. ``old_str`` must match exactly once (ambiguity is an
    error so an edit can never land in the wrong place, or pass
    ``replace_all=True`` to change every occurrence). Same sandbox rules as
    handle_write; never raises — returns a JSON result string.
    """
    full = _resolve_in_ws(ws, path)
    if full is None:
        return json.dumps({"ok": False, "error": "path must stay inside the workspace"})
    try:
        with open(full) as f:
            src = f.read()
    except OSError as e:
        return json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"})
    n = src.count(old_str) if old_str else 0
    if n == 0:
        return json.dumps(
            {
                "ok": False,
                "error": "old_str not found — it must match the file exactly, whitespace included",
            }
        )
    if n > 1 and not replace_all:
        return json.dumps(
            {
                "ok": False,
                "error": f"old_str is ambiguous ({n} occurrences) — include more "
                "context or pass replace_all=true",
            }
        )
    try:
        with open(full, "w") as f:
            f.write(
                src.replace(old_str, new_str) if replace_all else src.replace(old_str, new_str, 1)
            )
        return json.dumps(
            {"ok": True, "path": os.path.normpath(str(path)), "replaced": n if replace_all else 1}
        )
    except Exception as e:  # noqa: BLE001 — agent file errors must never crash the run
        return json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"})


def handle_write(ws: str, path: str, content: str) -> str:
    """Write a UTF-8 file at a workspace-relative path, confined to ``ws``.

    Absolute paths and ``..`` escapes are rejected so the agent can only touch
    its own run directory. Never raises: the result is a JSON object string with
    either {"ok": true, "path", "bytes"} or {"ok": false, "error"}.
    """
    full = _resolve_in_ws(ws, path)
    if full is None:
        return json.dumps({"ok": False, "error": "path must stay inside the workspace"})
    rel = os.path.normpath(str(path))
    try:
        os.makedirs(os.path.dirname(full) or ws, exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
        return json.dumps({"ok": True, "path": rel, "bytes": len(content.encode())})
    except Exception as e:  # noqa: BLE001 — agent file errors must never crash the run
        return json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"})
