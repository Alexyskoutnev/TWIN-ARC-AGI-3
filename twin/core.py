"""Core abstractions for twin.

This is the whole authoring surface: an agent is a :class:`Policy` that maps an
:class:`Observation` to an :class:`Action`. Register it with
``@register_policy("name")`` and run it on real ARC-AGI-3 games. Everything else
(the env, scorecards, the run loop) is handled for you.

Coordinate convention: ``grid[y][x]``; ``x`` is the column, ``y`` the row, both
0-indexed (matches ``ACTION6`` ``{"x", "y"}`` clicks). Cell values are 0–15.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, cast

from arcengine import FrameData, GameAction, GameState

logger = logging.getLogger(__name__)

Grid = list[list[int]]
Reasoning = str | dict[str, Any]

# Semantic aliases — convention is ACTION1..ACTION4 == up/down/left/right.
UP = GameAction.ACTION1
DOWN = GameAction.ACTION2
LEFT = GameAction.ACTION3
RIGHT = GameAction.ACTION4

_warned_action_ids: set[int] = set()


class _RawFrameLike(Protocol):
    """Structural shape of a live frame object (``FrameDataRaw`` or a test fake).

    :meth:`Observation.from_raw` is a duck-typed boundary — the online wrapper
    hands it ``FrameDataRaw | None``-typed values and tests hand it fakes — so
    its parameter stays ``object`` and is narrowed to this protocol internally.
    """

    game_id: str
    state: GameState
    levels_completed: int
    win_levels: int


def _map_action_ids(ids: list[int]) -> tuple[GameAction, ...]:
    """Map raw action ids to GameAction, dropping unknown ids (warn once each).

    ``GameAction.from_id`` raises ``ValueError`` on unrecognized ids; on the
    online hot path an unexpected id (version skew) must not crash the agent.
    """
    out: list[GameAction] = []
    for i in ids or []:
        try:
            out.append(GameAction.from_id(i))
        except ValueError:
            if i not in _warned_action_ids:
                _warned_action_ids.add(i)
                logger.warning(
                    "Dropping unknown available_action id %r (arcengine version skew?)",
                    i,
                )
    return tuple(out)


# --------------------------------------------------------------------------- #
# Observation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Observation:
    """A clean, framework-agnostic snapshot of one game frame."""

    game_id: str
    frames: list[Grid]  # grid layers of the CURRENT screen; frames[-1] is rendered
    state: GameState
    levels_completed: int
    win_levels: int
    available_actions: tuple[GameAction, ...]
    step: int
    full_reset: bool = False
    guid: str | None = None
    raw: object | None = None  # original FrameData/FrameDataRaw, when online

    # -- grid accessors -----------------------------------------------------

    @property
    def grid(self) -> Grid:
        return self.frames[-1] if self.frames else []

    @property
    def width(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    @property
    def height(self) -> int:
        return len(self.grid)

    def at(self, x: int, y: int) -> int | None:
        """Color at column ``x``, row ``y`` (``None`` if out of bounds)."""
        if 0 <= y < self.height:
            row = self.grid[y]
            if 0 <= x < len(row):
                return row[x]
        return None

    # -- state helpers ------------------------------------------------------

    @property
    def is_terminal(self) -> bool:
        return self.state in (GameState.WIN, GameState.GAME_OVER)

    @property
    def is_win(self) -> bool:
        return self.state is GameState.WIN

    @property
    def needs_reset(self) -> bool:
        """True when a RESET action is required (state-only; not ``full_reset``)."""
        return self.state in (GameState.NOT_PLAYED, GameState.GAME_OVER)

    def can(self, action: GameAction) -> bool:
        """Whether ``action`` is allowed (empty available_actions == no restriction)."""
        return not self.available_actions or action in self.available_actions

    # -- search helpers -----------------------------------------------------

    def cells(self, value: int) -> list[tuple[int, int]]:
        """All ``(x, y)`` positions holding ``value``."""
        out: list[tuple[int, int]] = []
        for y, row in enumerate(self.grid):
            for x, v in enumerate(row):
                if v == value:
                    out.append((x, y))
        return out

    def find(self, value: int) -> tuple[int, int] | None:
        """First ``(x, y)`` holding ``value`` in row-major scan order, or None."""
        for y, row in enumerate(self.grid):
            for x, v in enumerate(row):
                if v == value:
                    return (x, y)
        return None

    def changed_cells(self, other: Observation) -> list[tuple[int, int]]:
        """Cells that differ from ``other`` (compares the overlapping region only)."""
        a, b = self.grid, other.grid
        out: list[tuple[int, int]] = []
        for y in range(min(len(a), len(b))):
            ra, rb = a[y], b[y]
            for x in range(min(len(ra), len(rb))):
                if ra[x] != rb[x]:
                    out.append((x, y))
        return out

    def ascii(self) -> str:
        """Render the current grid as compact hex digits (debugging aid)."""
        return "\n".join("".join(format(v & 0xF, "x") for v in row) for row in self.grid)

    # -- construction -------------------------------------------------------

    @classmethod
    def from_frame(cls, frame: FrameData, step: int) -> Observation:
        """From a validated ``arcengine.FrameData`` (list grids)."""
        grids: list[Grid] = [[list(row) for row in layer] for layer in (frame.frame or [])]
        return cls(
            game_id=frame.game_id,
            frames=grids,
            state=frame.state,
            levels_completed=frame.levels_completed,
            win_levels=frame.win_levels,
            available_actions=_map_action_ids(frame.available_actions),
            step=step,
            full_reset=frame.full_reset,
            guid=frame.guid,
            raw=frame,
        )

    @classmethod
    def from_raw(cls, raw: object, step: int) -> Observation:
        """From a live ``arcengine.FrameDataRaw`` (numpy frames)."""
        live = cast("_RawFrameLike", raw)  # duck-typed boundary; see _RawFrameLike
        grids: list[Grid] = [
            layer.tolist() if hasattr(layer, "tolist") else [list(r) for r in layer]
            for layer in (getattr(raw, "frame", None) or [])
        ]
        return cls(
            game_id=live.game_id,
            frames=grids,
            state=live.state,
            levels_completed=live.levels_completed,
            win_levels=live.win_levels,
            available_actions=_map_action_ids(getattr(raw, "available_actions", [])),
            step=step,
            full_reset=getattr(raw, "full_reset", False),
            guid=getattr(raw, "guid", None),
            raw=raw,
        )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Observation(game_id={self.game_id!r}, {self.width}x{self.height}, "
            f"state={self.state.name}, levels={self.levels_completed}/{self.win_levels}, "
            f"step={self.step})"
        )


# --------------------------------------------------------------------------- #
# Action
# --------------------------------------------------------------------------- #


@dataclass
class Action:
    """A move chosen by a policy, decoupled from the arcengine wire format."""

    game_action: GameAction
    x: int | None = None
    y: int | None = None
    reasoning: Reasoning | None = None

    @classmethod
    def reset(cls, reasoning: Reasoning | None = None) -> Action:
        return cls(GameAction.RESET, reasoning=reasoning)

    @classmethod
    def simple(cls, action: GameAction, reasoning: Reasoning | None = None) -> Action:
        """A simple (coordinate-free) action; raises ValueError for ACTION6."""
        if not action.is_simple():
            raise ValueError(f"{action.name} is not simple; use Action.click(x, y).")
        return cls(action, reasoning=reasoning)

    @classmethod
    def click(cls, x: int, y: int, reasoning: Reasoning | None = None) -> Action:
        """A complex ACTION6 click at column ``x``, row ``y`` (both 0..63)."""
        x, y = int(x), int(y)
        if not (0 <= x <= 63 and 0 <= y <= 63):
            raise ValueError(f"click out of range: x={x}, y={y} (both 0..63)")
        return cls(GameAction.ACTION6, x=x, y=y, reasoning=reasoning)

    @classmethod
    def up(cls, reasoning: Reasoning | None = None) -> Action:
        return cls(UP, reasoning=reasoning)

    @classmethod
    def down(cls, reasoning: Reasoning | None = None) -> Action:
        return cls(DOWN, reasoning=reasoning)

    @classmethod
    def left(cls, reasoning: Reasoning | None = None) -> Action:
        return cls(LEFT, reasoning=reasoning)

    @classmethod
    def right(cls, reasoning: Reasoning | None = None) -> Action:
        return cls(RIGHT, reasoning=reasoning)

    @property
    def is_reset(self) -> bool:
        return self.game_action is GameAction.RESET

    @property
    def name(self) -> str:
        return self.game_action.name

    def to_game_action(self, game_id: str) -> GameAction:
        """Return the configured ``GameAction`` enum member to submit."""
        ga = self.game_action
        if ga.is_complex():
            ga.set_data({"game_id": game_id, "x": int(self.x or 0), "y": int(self.y or 0)})
        else:
            ga.set_data({"game_id": game_id})
        if self.reasoning is not None:
            # arcengine's GameAction enum has no declared `reasoning` attribute;
            # the wrapper reads it dynamically off the member, so we set it here.
            ga.reasoning = self.reasoning  # type: ignore[attr-defined]
        return ga

    def __repr__(self) -> str:  # pragma: no cover
        if self.game_action.is_complex():
            return f"Action({self.name} @ x={self.x}, y={self.y})"
        return f"Action({self.name})"


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


_P = TypeVar("_P", bound="Policy")


class Policy(ABC):
    """Base class for a decision pipeline. Override :meth:`act`."""

    name: str = "policy"
    max_actions: int = 80
    #: When True the framework auto-issues RESET on NOT_PLAYED/GAME_OVER.
    auto_reset: bool = True
    #: True if the policy needs an external service (e.g. an LLM API key).
    requires_api: bool = False

    def setup(self, game_id: str) -> None:  # noqa: B027 — deliberate no-op hook; overriding is optional
        """Called once before the first action of an episode."""

    def reset(self) -> None:  # noqa: B027 — deliberate no-op hook; overriding is optional
        """Called at the start of each fresh level (idempotent)."""

    @abstractmethod
    def act(self, obs: Observation) -> Action:
        """Return the next :class:`Action` given ``obs``."""
        raise NotImplementedError

    def is_finished(self, obs: Observation) -> bool:
        """Whether the episode is done from the policy's point of view."""
        return obs.state is GameState.WIN


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

_REGISTRY: dict[str, type[Policy]] = {}


def register_policy(name: str) -> Callable[[type[_P]], type[_P]]:
    """Class decorator registering a :class:`Policy` subclass under ``name``.

    Typed with a TypeVar so the decorated class keeps its own type (callers
    see RgbPolicy, not Policy).
    """

    def deco(cls: type[_P]) -> type[_P]:
        key = name.lower()
        if not issubclass(cls, Policy):
            raise TypeError(f"{cls!r} is not a Policy subclass")
        if key in _REGISTRY and _REGISTRY[key] is not cls:
            raise ValueError(f"Policy name {name!r} is already registered")
        existing = next((k for k, c in _REGISTRY.items() if c is cls and k != key), None)
        if existing is not None:
            raise ValueError(
                f"{cls.__name__} is already registered as {existing!r}; one name per class."
            )
        cls.name = key
        _REGISTRY[key] = cls
        return cls

    return deco


def get_policy(name: str) -> type[Policy]:
    """Look up a registered :class:`Policy` class by (case-insensitive) name.

    Raises:
        KeyError: If ``name`` is not registered (message lists what is).
    """
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown policy {name!r}. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[key]


def make_policy(name: str, **kwargs: object) -> Policy:
    """Instantiate the registered policy ``name`` with ``kwargs``."""
    # Constructor signatures vary per policy; the registry can't express them.
    return get_policy(name)(**kwargs)  # type: ignore[call-arg]


def list_policies() -> list[str]:
    """Sorted names of all registered policies."""
    return sorted(_REGISTRY)


def registered_items() -> list[tuple[str, type[Policy]]]:
    """Sorted ``(name, class)`` pairs of all registered policies."""
    return sorted(_REGISTRY.items())


# --------------------------------------------------------------------------- #
# Control loop (shared by the runner and the competition bridge)
# --------------------------------------------------------------------------- #


def decide_action(policy: Policy, obs: Observation, prev_levels: int) -> tuple[Action, int]:
    """Decide the next action and return ``(action, new_prev_levels)``.

    Calls ``policy.reset()`` once when a fresh level begins (level count rose, or
    ``full_reset``) or when about to auto-issue a RESET; syncs the level counter
    unconditionally (so it falls back after a restart); for ``auto_reset``
    policies returns RESET on idle/terminal frames, else ``policy.act(obs)``.

    Args:
        policy: The policy deciding the move.
        obs: The current frame.
        prev_levels: ``levels_completed`` seen on the previous frame (pass the
            second element of the previous return value; start at 0).

    Returns:
        ``(action, new_prev_levels)`` — the move to submit and the level counter
        to thread into the next call.
    """
    fresh_level = obs.full_reset or obs.levels_completed > prev_levels
    auto_resetting = policy.auto_reset and obs.needs_reset
    if fresh_level or auto_resetting:
        policy.reset()
    new_prev_levels = obs.levels_completed
    if auto_resetting:
        return Action.reset(reasoning="auto-reset: (re)starting play"), new_prev_levels
    return policy.act(obs), new_prev_levels


__all__ = [
    "Observation",
    "Grid",
    "Action",
    "Reasoning",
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
]
