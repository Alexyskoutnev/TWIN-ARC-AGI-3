"""Generic prompt building blocks shared by every tool-using agent.

The color legend, the bundled ``arc_utils.py`` frame helpers, and the
execution-mode suffix are method-agnostic; TELL / TWIN / RGB layer their own
SYSTEM prompt and memory templates on top.
"""

from __future__ import annotations

LEGEND = (
    "Each cell is a color 0-f (hex): 0 black, 1 blue, 2 red, 3 green, 4 yellow, "
    "5 grey, 6 magenta, 7 orange, 8 azure, 9 maroon, a-f extra colors."
)

# Appended to SYSTEM in execution/inference mode (run with a pre-seeded world model).
EXECUTE_SUFFIX = (
    "\n\nEXECUTION MODE: the WORLD MODEL shown below was established in a prior run "
    "and is treated as correct. Do NOT re-explore or re-derive the mechanics — read "
    "the memory and act as efficiently as possible to complete every level. Use "
    "screen_shot / bash_exec only to locate exact coordinates for the plan you "
    "already have, not to rediscover how the game works."
)

# Written into the workspace as arc_utils.py so the model can `import arc_utils as au`.
ARC_UTILS = '''\
"""Helpers for analysing ARC-AGI-3 frames.

frames/latest.json and frames/prev.json are lists of rows of ints 0-15.
Usage: import arc_utils as au
"""
from __future__ import annotations
import json, os
from typing import Callable

Grid = list[list[int]]  # a frame: rows of ints 0-15

_D = os.path.dirname(os.path.abspath(__file__))


def _load(name: str) -> Grid:
    with open(os.path.join(_D, "frames", name)) as f:
        return json.load(f)


def load_latest() -> Grid:
    """Current grid as list[list[int]]."""
    return _load("latest.json")


def load_prev() -> Grid | None:
    """Previous grid, or None on the first frame."""
    try:
        return _load("prev.json")
    except FileNotFoundError:
        return None


def diff(a: Grid | None = None, b: Grid | None = None) -> list[tuple[int, int, int, int]]:
    """Cells that changed from a (default prev) to b (default latest).
    Returns list of (x, y, old, new)."""
    a = load_prev() if a is None else a
    b = load_latest() if b is None else b
    if a is None:
        return []
    out = []
    for y in range(min(len(a), len(b))):
        for x in range(min(len(a[y]), len(b[y]))):
            if a[y][x] != b[y][x]:
                out.append((x, y, a[y][x], b[y][x]))
    return out


def find(grid: Grid, color: int) -> list[tuple[int, int]]:
    """All (x, y) positions with the given color."""
    return [(x, y) for y, row in enumerate(grid) for x, v in enumerate(row) if v == color]
'''
