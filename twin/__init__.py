"""twin — a lean framework for building & testing ARC-AGI-3 agents.

An agent is a :class:`Policy` (``act(Observation) -> Action``). Register it,
then run it on **real ARC-AGI-3 games** — locally with no API key (after
``twin fetch-games``) or online with ``ARC_API_KEY``. Depends only on the
``arc-agi`` SDK.

    from twin import Policy, Action, register_policy, play

    @register_policy("mybot")
    class MyBot(Policy):
        def act(self, obs): return Action.up()

    play("mybot", "sf04-v1")          # plays locally if you've fetched games
"""

from __future__ import annotations

from typing import Any

from . import (
    cliagent,  # noqa: F401  (registers the 'claude-code' and 'codex' CLI-agent policies)
    policies,  # noqa: F401  (registers the built-in example policies)
    twin,  # noqa: F401  (registers the world-model-as-code 'twin' agent)
)
from .arc import (
    AggregateResult,
    ArcEnv,
    Environment,
    EpisodeResult,
    compare,
    format_table,
    official_rhae,
    play,
    rhae_game_score,
    rollout,
)
from .core import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Action,
    Grid,
    Observation,
    Policy,
    decide_action,
    get_policy,
    list_policies,
    make_policy,
    register_policy,
    registered_items,
)


def make(game_id: str, **kwargs: Any) -> ArcEnv:
    """Gym-style factory: returns an :class:`ArcEnv` for a real game id."""
    return ArcEnv(game_id, **kwargs)


__all__ = [
    # core
    "Observation",
    "Grid",
    "Action",
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "Policy",
    "register_policy",
    "get_policy",
    "make_policy",
    "list_policies",
    "registered_items",
    "decide_action",
    # run + score
    "Environment",
    "EpisodeResult",
    "AggregateResult",
    "ArcEnv",
    "make",
    "rollout",
    "play",
    "compare",
    "format_table",
    "rhae_game_score",
    "official_rhae",
]
