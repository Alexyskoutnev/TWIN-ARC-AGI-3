"""Load and decode bundled replay trajectories (docs/replays/*.json.gz).

Replays record an agent's actual trajectory on the 25 public ARC-AGI-3 games —
no API key or model needed to view them.

Frame format (delta-compressed):
  {"s": <action_index>, "g": <full 64x64 grid>, "a": "<action_str>"}  ← first frame
  {"s": <action_index>, "d": [[x, y, val], ...], "a": ""}             ← animation frames
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass

from .core import Grid

# Replays bundled with twin (completed games).
_BUNDLED_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "replays")


@dataclass
class ReplayFrame:
    action_index: int
    grid: Grid
    action: str  # "click(38,38)", "reset", or "" for mid-animation frames


@dataclass
class Replay:
    game_id: str
    frames: list[ReplayFrame]
    level_steps: list[int]  # frame indices where a level completed
    memory_snapshots: list[dict]  # [{"frame": int, "content": str}]

    @property
    def completed_levels(self) -> int:
        return len(self.level_steps)

    @property
    def won(self) -> bool:
        return self.completed_levels > 0

    def action_frames(self) -> list[ReplayFrame]:
        """Only the first frame of each distinct action (no mid-animation duplicates)."""
        seen: set[int] = set()
        out = []
        for f in self.frames:
            if f.action_index not in seen:
                seen.add(f.action_index)
                out.append(f)
        return out


def _decode_grid(raw: dict, prev_grid: Grid | None) -> Grid:
    """Reconstruct a full grid from a raw frame (full 'g' or delta 'd' form)."""
    if "g" in raw:
        return [list(row) for row in raw["g"]]
    if "d" in raw and prev_grid is not None:
        grid = [row[:] for row in prev_grid]
        for x, y, val in raw["d"]:
            if 0 <= y < len(grid) and 0 <= x < len(grid[y]):
                grid[y][x] = val
        return grid
    return prev_grid or []


def load(path: str) -> Replay:
    """Load a TELL replay bundle from a .json.gz file."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        bundle = json.load(fh)

    prev_grid: Grid | None = None
    frames: list[ReplayFrame] = []

    for raw in bundle.get("frames", []):
        grid = _decode_grid(raw, prev_grid)
        prev_grid = grid
        frames.append(
            ReplayFrame(
                action_index=int(raw.get("s", 0)),
                grid=grid,
                action=str(raw.get("a") or ""),
            )
        )

    return Replay(
        game_id=bundle.get("game_id", "?"),
        frames=frames,
        level_steps=bundle.get("level_steps", []),
        memory_snapshots=bundle.get("memory_snapshots", []),
    )


def bundled_games() -> list[str]:
    """Game IDs available as bundled replays."""
    root = os.path.normpath(_BUNDLED_DIR)
    if not os.path.isdir(root):
        return []
    return sorted(f.replace(".json.gz", "") for f in os.listdir(root) if f.endswith(".json.gz"))


def load_bundled(game_id: str) -> Replay:
    """Load a bundled replay by short game id (e.g. 'ft09')."""
    path = os.path.normpath(os.path.join(_BUNDLED_DIR, f"{game_id}.json.gz"))
    if not os.path.exists(path):
        available = bundled_games()
        raise FileNotFoundError(
            f"No bundled replay for {game_id!r}. "
            f"Available: {', '.join(available) or '(none)'}. "
            "Pass -f /path/to/replay.json.gz to use a custom file."
        )
    return load(path)
