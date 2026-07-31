"""Post-run integrity audit: prove the agent never read the game's source.

The sandbox denylist (workspace.FORBIDDEN_TOKENS) is the first line of defense,
but substring blocking of shell commands can never be airtight. This audit is
the second, decisive layer: it extracts distinctive lines from the ground-truth
game source and checks whether any of them appear in the run's transcript — if
one does, the agent READ the source (a real cheat) rather than inferring its
world model from observed transitions, and the run's results are invalid.

Runs automatically at the end of every agentic CLI run; the verdict lands in
result.json under "integrity".
"""

from __future__ import annotations

import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def source_signatures(game: str) -> list[str]:
    """Distinctive lines from the ground-truth game source.

    Args:
        game: Short game id (e.g. "vc33").

    Returns:
        Up to 12 long, distinctive source lines — enough to detect a source
        dump in a transcript; empty when no local game source exists.
    """
    srcs = glob.glob(os.path.join(ROOT, "environment_files", game, "*", f"{game}.py"))
    if not srcs:
        return []
    sigs = []
    with open(srcs[0], errors="ignore") as f:
        for line in f:
            s = line.strip()
            if len(s) >= 40 and ("def " in s or "return " in s or "self." in s or "==" in s):
                sigs.append(s)
    return sorted(set(sigs), key=len, reverse=True)[:12]


def audit_transcript(path: str | None, sigs: list[str]) -> dict:
    """Integrity verdict for one run's LLM trace.

    Args:
        path: transcript.jsonl path (missing file audits clean).
        sigs: Output of :func:`source_signatures` for the run's game.

    Returns:
        {"blocked": <sandbox rejections — cheat ATTEMPTS, harmless, they were
        stopped>, "leaked": <True if any ground-truth source line appears in
        the trace — a real cheat that invalidates the run>}.
    """
    if not path or not os.path.exists(path):
        return {"blocked": 0, "leaked": False}
    with open(path, errors="ignore") as f:
        txt = f.read()
    return {"blocked": txt.count("BLOCKED:"), "leaked": any(s in txt for s in sigs)}


FORBIDDEN_PATH_TOKENS = ("environment_files", "ground_truth", "tests/golden", "/.claude")


def audit_commands(transcript_path: str) -> dict:
    """Deterministic attempt detection: forbidden paths in the agent's commands.

    Scans tool-call ARGUMENTS (bash commands, file paths) in a transcript —
    not free text, so quoting the integrity rules in prose cannot
    false-positive. An attempt is not a leak (the content check above decides
    validity), but attempts belong in the record.

    Returns:
        {"attempts": <count>, "commands": [<offending command prefixes>]}.
    """
    attempts: list[str] = []
    if not transcript_path or not os.path.exists(transcript_path):
        return {"attempts": 0, "commands": []}
    with open(transcript_path, errors="ignore") as f:
        for line in f:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            for tc in m.get("tool_calls") or []:
                args = str((tc.get("function") or {}).get("arguments", ""))
                if any(t in args for t in FORBIDDEN_PATH_TOKENS):
                    attempts.append(args[:120])
    return {"attempts": len(attempts), "commands": attempts[:10]}
