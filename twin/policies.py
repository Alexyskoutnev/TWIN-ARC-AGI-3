"""Built-in no-API baseline policies. Importing this module registers them.

- ``randomwalk`` — uniform random allowed move: the statistical floor any real
  method must beat, and the zero-key smoke test for the env/runner stack.
- ``explore``    — deterministic round-robin over allowed actions: the
  reproducible counterpart to ``randomwalk``.

The research agents (``twin`` / ``codex`` / ``claude-code``) live in their own
packages. Write your own policy by subclassing :class:`Policy` and decorating
with ``@register_policy("name")``.
"""

from __future__ import annotations

import random

from arcengine import GameAction

from .core import Action, Observation, Policy, register_policy

_MOVES = [
    GameAction.ACTION1,
    GameAction.ACTION2,
    GameAction.ACTION3,
    GameAction.ACTION4,
]


def _simple_moves(obs: Observation) -> list[GameAction]:
    """Allowed simple, non-RESET actions for this frame (may be empty).

    RESET is excluded everywhere below: the runner issues RESET itself on
    idle/terminal frames, so policies never need to choose it.
    """
    return [a for a in obs.available_actions if a.is_simple() and a is not GameAction.RESET]


def _maybe_click(obs: Observation, rng: random.Random) -> Action | None:
    """If the frame only allows clicking, return a random in-bounds click."""
    if obs.available_actions and obs.can(GameAction.ACTION6) and obs.width and obs.height:
        return Action.click(rng.randrange(obs.width), rng.randrange(obs.height))
    return None


@register_policy("randomwalk")
class RandomWalkPolicy(Policy):
    """Pick a uniformly random allowed (non-RESET) action each step."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def act(self, obs: Observation) -> Action:
        simple = _simple_moves(obs)
        if simple:
            choice = self._rng.choice(simple)
            return Action.simple(choice, reasoning=f"random: {choice.name}")
        click = _maybe_click(obs, self._rng)
        if click is not None:
            return click
        choice = self._rng.choice(_MOVES)
        return Action.simple(choice, reasoning=f"random: {choice.name}")


@register_policy("explore")
class ExplorePolicy(Policy):
    """Deterministically cycle through the allowed actions (a no-API baseline)."""

    def __init__(self) -> None:
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def act(self, obs: Observation) -> Action:
        options = _simple_moves(obs) or _MOVES
        choice = options[self._i % len(options)]
        self._i += 1
        if choice.is_complex():  # shouldn't happen (simple-only), but be safe
            return Action.click(obs.width // 2, obs.height // 2)
        return Action.simple(choice, reasoning=f"explore: cycling -> {choice.name}")
