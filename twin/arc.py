"""Running policies on real ARC-AGI-3 games — locally (no key) or online.

`ArcEnv` wraps `arc_agi.Arcade` as a gym-like environment (`reset`/`step`). By
default it runs **fully locally** from downloaded game files in
`environment_files/` (no API key); if `ARC_API_KEY` is set it uses the API too.
`rollout` / `play` / `compare` drive a `Policy` and report results; the official
score comes from arc_agi's scorecard (returned by `ArcEnv.close()`).
"""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from arc_agi import Arcade, OperationMode

from .core import Action, Observation, Policy, decide_action, get_policy, make_policy


class Environment(Protocol):
    """A gym-like environment speaking :class:`Observation`/:class:`Action`."""

    game_id: str

    def reset(self) -> Observation: ...
    def step(self, action: Action) -> Observation: ...


@dataclass
class EpisodeResult:
    """Outcome of one :func:`rollout` episode."""

    won: bool
    levels_completed: int
    win_levels: int
    steps: int
    terminal_state: Any
    elapsed_s: float
    truncated: bool
    action_counts: dict[str, int] = field(default_factory=dict)


def official_rhae(per_level: list[dict[str, Any]], win_levels: int) -> float | None:
    """Official ARC-AGI-3 per-game RHAE (0..1) with the **full-game denominator**.

    Each completed level ``i`` (0-indexed) contributes ``(i + 1) * level_rhae``,
    where ``level_rhae = min(baseline/agent, 1.0) ** 2``. The denominator is the
    sum of weights over **all** ``win_levels`` levels — so uncompleted levels score
    0 but their weight still counts against the total.

    This is the metric the official scorecard uses. NOTE: an earlier implementation
    summed the denominator over *completed* levels only, which overstated the score
    ~6-13x (a game with 1/6 levels at perfect efficiency scored ~1.0 instead of the
    correct 1/21 ≈ 0.048).

    Args:
        per_level: Dicts each with ``level`` (0-indexed int) and ``rhae`` (float in
            [0, 1], or ``None``/missing if that level was not completed).
        win_levels: Total number of levels in the game (the full denominator).

    Returns:
        The per-game RHAE in [0, 1] rounded to 4 places, or ``None`` if the game
        has no levels.
    """
    w = int(win_levels or 0)
    if w <= 0:
        return None
    num = sum((lv["level"] + 1) * (lv.get("rhae") or 0.0) for lv in per_level)
    den = sum(i + 1 for i in range(w))
    return round(num / den, 4) if den else None


def rhae_game_score(agent_level_steps: list[int], baseline_level_steps: list[int]) -> float:
    """Official ARC-AGI-3 per-game score (0..1) from agent vs baseline step counts.

    The score is the weighted mean of ``min(baseline/agent, 1.0) ** 2`` over
    levels, weighted by 1-indexed level. Provided as a utility; for real games
    arc_agi's scorecard computes the official score from the human baseline
    (see :meth:`ArcEnv.close`).

    Args:
        agent_level_steps: Steps the agent took on each level, in level order.
        baseline_level_steps: Human-baseline steps for the same levels.

    Returns:
        The weighted per-game score in [0, 1]; 0.0 if no levels were given.
    """
    num = den = 0.0
    # strict=False: pairing stops at the shorter list on purpose (extra levels
    # on either side carry no score).
    pairs = zip(agent_level_steps, baseline_level_steps, strict=False)
    for i, (agent, base) in enumerate(pairs, start=1):
        per = (min(base / agent, 1.0) ** 2) if agent > 0 else 0.0
        num += i * per
        den += i
    return num / den if den else 0.0


def rollout(
    policy: Policy,
    env: Environment,
    max_steps: int | None = None,
    on_step: Callable[[Observation], None] | None = None,
    stop_after_level: int | None = None,
) -> EpisodeResult:
    """Play one full episode of ``policy`` on ``env``.

    Args:
        policy: The policy to run (already constructed).
        env: The environment to play on.
        max_steps: Action budget for the episode; defaults to ``policy.max_actions``.
        on_step: Optional callback invoked with every observation, including the
            reset one.
        stop_after_level: 0-indexed level; if set, end the episode the moment that
            level is completed (``levels_completed > stop_after_level``). Used to
            scope a single level for WorldCoder-style per-level competence
            experiments.

    Returns:
        The :class:`EpisodeResult` for the episode.
    """
    budget = max_steps if max_steps is not None else policy.max_actions
    counts: Counter[str] = Counter()
    policy.setup(env.game_id)
    obs = env.reset()
    prev_levels = obs.levels_completed
    if on_step is not None:
        on_step(obs)

    t0 = time.monotonic()
    steps = 0
    # ``<=`` mirrors agents.agent.Agent.main (guard <= MAX_ACTIONS, increment after).
    while steps <= budget and not policy.is_finished(obs):
        action, prev_levels = decide_action(policy, obs, prev_levels)
        counts[action.name] += 1
        obs = env.step(action)
        steps += 1
        if on_step is not None:
            on_step(obs)
        if stop_after_level is not None and obs.levels_completed > stop_after_level:
            break

    return _episode_result(obs, steps=steps, budget=budget, t0=t0, counts=counts)


def _episode_result(
    obs: Observation, *, steps: int, budget: int, t0: float, counts: Counter[str]
) -> EpisodeResult:
    """Package the final observation of a rollout as an :class:`EpisodeResult`."""
    return EpisodeResult(
        won=obs.is_win,
        levels_completed=obs.levels_completed,
        win_levels=obs.win_levels,
        steps=steps,
        terminal_state=obs.state,
        elapsed_s=time.monotonic() - t0,
        truncated=steps > budget and not obs.is_terminal,
        action_counts=dict(counts),
    )


class ArcEnv:
    """A live/local ARC-AGI-3 game as a gym-like environment.

    Mode default: ``OPERATION_MODE`` env var if set; else ``NORMAL`` when
    ``ARC_API_KEY`` is present, else ``OFFLINE`` (local-only, no key). Local
    games are loaded from ``environments_dir`` (``environment_files/``).
    """

    def __init__(
        self,
        game_id: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        operation_mode: OperationMode | None = None,
        environments_dir: str | None = None,
        scorecard_id: str | None = None,
        tags: list[str] | None = None,
        seed: int = 0,
        arcade: Any | None = None,
    ) -> None:
        self._arc: Arcade = (
            arcade
            if arcade is not None
            else _make_arcade(api_key, base_url, operation_mode, environments_dir)
        )
        self.game_id = self._resolve_game_id(game_id)
        self._owns_scorecard = scorecard_id is None
        self.card_id = scorecard_id or self._arc.open_scorecard(tags=tags or [])
        env = self._arc.make(self.game_id, seed=seed, scorecard_id=self.card_id)
        if env is None:
            raise RuntimeError(
                f"Arcade.make returned None for game {game_id!r} "
                "(unknown game id? run `twin fetch-games`, or set ARC_API_KEY)"
            )
        self._env = env
        self._steps = 0

    def _resolve_game_id(self, game_id: str) -> str:
        """Accept a short id (``ft09``) for a full one (``ft09-0d8bbf25``)."""
        try:
            ids = [e.game_id for e in self._arc.get_environments()]
        except Exception:  # noqa: BLE001 - online may not pre-list; use as-is
            return game_id
        if game_id in ids:
            return game_id
        matches = [g for g in ids if g == game_id or g.startswith(game_id + "-")]
        if len(matches) == 1:
            return matches[0]
        return game_id  # ambiguous or absent: let make() report it

    def reset(self) -> Observation:
        """Start a new episode and return the initial observation."""
        self._steps = 0
        return Observation.from_raw(self._env.observation_space, self._steps)

    def step(self, action: Action) -> Observation:
        """Send ``action`` to the game and return the resulting observation."""
        ga = action.game_action
        data: dict[str, Any] = {"game_id": self.game_id}
        if ga.is_complex():
            data["x"] = int(action.x or 0)
            data["y"] = int(action.y or 0)
        reasoning = action.reasoning
        if reasoning is not None and not isinstance(reasoning, dict):
            reasoning = {"text": str(reasoning)}
        raw = self._env.step(ga, data=data, reasoning=reasoning)
        self._steps += 1
        if raw is None:
            raw = self._env.observation_space
        return Observation.from_raw(raw, self._steps)

    def close(self, *, submit: bool = True) -> Any | None:
        """Close the env; if we opened the scorecard, submit and return it.

        Returns:
            The submitted scorecard (it carries arc_agi's official score), or
            ``None`` when the scorecard was supplied by the caller or ``submit``
            is False.
        """
        if submit and self._owns_scorecard and self.card_id:
            result = self._arc.close_scorecard(self.card_id)
            self.card_id = None
            return result
        return None

    def __enter__(self) -> ArcEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _make_arcade(
    api_key: str | None,
    base_url: str | None,
    operation_mode: OperationMode | None,
    environments_dir: str | None,
) -> Arcade:
    """Build an :class:`Arcade`, filling unset args from env vars / defaults."""
    return Arcade(
        arc_api_key=api_key or os.getenv("ARC_API_KEY", ""),
        arc_base_url=base_url or os.getenv("ARC_BASE_URL", "https://three.arcprize.org"),
        operation_mode=operation_mode or _default_mode(),
        environments_dir=environments_dir or os.getenv("ENVIRONMENTS_DIR", "environment_files"),
    )


def _default_mode() -> OperationMode:
    """Pick the Arcade mode.

    Without a usable API key we can only play locally, so we force OFFLINE
    (online needs a key); a placeholder key counts as none.
    """
    key = os.getenv("ARC_API_KEY", "").strip()
    has_key = bool(key) and not key.startswith("your_")
    if not has_key:
        return OperationMode.OFFLINE
    explicit = (os.getenv("OPERATION_MODE") or "").strip().lower()
    return OperationMode(explicit) if explicit else OperationMode.NORMAL


def play(
    policy: str,
    game_id: str,
    *,
    episodes: int = 1,
    max_steps: int | None = None,
    tags: list[str] | None = None,
    on_step: Callable[[Observation], None] | None = None,
    policy_kwargs: dict[str, Any] | None = None,
    arcade: Any | None = None,
) -> list[EpisodeResult]:
    """Play ``policy`` on a real ``game_id`` (local by default); returns results."""
    kwargs = policy_kwargs or {}
    env = ArcEnv(game_id, tags=tags, arcade=arcade)
    results: list[EpisodeResult] = []
    try:
        for _ in range(episodes):
            results.append(
                rollout(
                    make_policy(policy, **kwargs),
                    env,
                    max_steps=max_steps,
                    on_step=on_step,
                )
            )
    finally:
        env.close()
    return results


@dataclass
class AggregateResult:
    """Per-policy episode stats aggregated by :func:`compare`."""

    label: str
    episodes: list[EpisodeResult]

    @property
    def n(self) -> int:
        return len(self.episodes)

    @property
    def win_rate(self) -> float:
        return sum(e.won for e in self.episodes) / self.n if self.n else 0.0

    @property
    def avg_levels(self) -> float:
        return sum(e.levels_completed for e in self.episodes) / self.n if self.n else 0.0

    @property
    def avg_steps(self) -> float:
        return sum(e.steps for e in self.episodes) / self.n if self.n else 0.0


def compare(
    policies: list[str],
    game_id: str,
    *,
    episodes: int = 3,
    max_steps: int | None = None,
    print_table: bool = True,
    arcade: Any | None = None,
) -> dict[str, AggregateResult]:
    """Run several policies on the same real game and rank them."""
    out: dict[str, AggregateResult] = {}
    for name in policies:
        get_policy(name)  # validate
        out[name] = AggregateResult(
            name,
            play(name, game_id, episodes=episodes, max_steps=max_steps, arcade=arcade),
        )
    if print_table:
        print(format_table(out))
    return out


def format_table(results: dict[str, AggregateResult]) -> str:
    """Render :func:`compare` results as a ranked plain-text table."""
    ranked = sorted(
        results.values(),
        key=lambda a: (a.win_rate, a.avg_levels, -a.avg_steps),
        reverse=True,
    )
    header = f"{'policy':<18}{'win%':>7}{'avg_levels':>12}{'avg_steps':>11}{'n':>5}"
    lines = [header, "-" * len(header)]
    for a in ranked:
        lines.append(
            f"{a.label:<18}{a.win_rate * 100:>6.1f}%{a.avg_levels:>12.2f}"
            f"{a.avg_steps:>11.1f}{a.n:>5}"
        )
    return "\n".join(lines)


__all__ = [
    "Environment",
    "EpisodeResult",
    "AggregateResult",
    "ArcEnv",
    "rollout",
    "play",
    "compare",
    "format_table",
    "rhae_game_score",
    "official_rhae",
]
