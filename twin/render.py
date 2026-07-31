"""Image rendering for ARC-AGI-3 frames, using arc_agi's own renderer.

Wraps ``arc_agi.rendering.frame_to_rgb_array`` (the official 16-color palette)
and Pillow (available via matplotlib) to save real PNG / animated GIF views —
much more readable than the ASCII fallback.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .arc import Environment, EpisodeResult, rollout
from .core import Grid, Observation, Policy


def to_image(grid: Grid, step: int = 0, scale: int = 12) -> Image.Image:
    """Render one grid to a Pillow RGB image via arc_agi's renderer."""
    # deferred import: arc_agi.rendering pulls matplotlib (~0.4s measured);
    # only GIF/PNG paths pay for it, `twin list` etc. stay instant
    from arc_agi.rendering import frame_to_rgb_array

    arr = np.asarray(grid, dtype=int)
    rgb = np.asarray(frame_to_rgb_array(step, arr, scale=scale), dtype="uint8")
    return Image.fromarray(rgb)


def save_png(grid: Grid, path: str, scale: int = 12) -> str:
    """Save a single grid as a PNG."""
    to_image(grid, scale=scale).save(path)
    return path


def save_gif(grids: list[Grid], path: str, scale: int = 12, fps: int = 8) -> str:
    """Save a sequence of grids as an animated GIF."""
    frames = [to_image(g, step=i, scale=scale) for i, g in enumerate(grids) if g]
    if not frames:
        raise ValueError("no frames to render")
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / max(fps, 1)),
        loop=0,
    )
    return path


def render_episode(
    policy: Policy,
    env: Environment,
    path: str,
    *,
    max_steps: int | None = None,
    scale: int = 12,
    fps: int = 8,
) -> tuple[str, EpisodeResult]:
    """Play one episode, saving every frame as an animated GIF at ``path``."""
    grids: list[Grid] = []

    def collect(obs: Observation) -> None:
        if obs.grid:
            grids.append([row[:] for row in obs.grid])

    result = rollout(policy, env, max_steps=max_steps, on_step=collect)
    save_gif(grids, path, scale=scale, fps=fps)
    return path, result


__all__ = ["to_image", "save_png", "save_gif", "render_episode"]
