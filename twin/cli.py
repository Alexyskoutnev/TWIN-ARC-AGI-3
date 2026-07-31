"""twin command-line interface.

twin list                                   # registered policies
twin fetch-games                            # download community games (local play)
twin games                                  # list playable games
twin play -p randomwalk -g <game_id>        # play a game (local by default)
twin play -p randomwalk -g <id> --render out.gif
twin compare -p randomwalk -p explore -g <id>

Layout: one cmd_<name>() handler per subcommand plus one _sub_<name>() parser
builder (bottom of file), wired in build_parser().  `play` routes the LLM agent
policies (twin / codex / claude-code) to _play_agentic(), which owns runs/<game>/.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from arc_agi import Arcade, OperationMode
from dotenv import load_dotenv

from .arc import ArcEnv, _default_mode, compare, official_rhae, play, rollout
from .core import get_policy, list_policies, make_policy
from .integrity import audit_commands, audit_transcript, source_signatures
from .render import render_episode, to_image
from .replay import bundled_games, load, load_bundled
from .replay_detail import build_replay, latest_run

if TYPE_CHECKING:
    from collections.abc import Callable

    from PIL import Image

    from .arc import EpisodeResult
    from .core import Grid, Observation, Policy
    from .replay import Replay, ReplayFrame

COMMUNITY_REPO = "https://github.com/theredbluepill/arc-interactive.git"


def _envs_dir() -> str:
    """Where local game files live (fetch-games writes here, offline play reads)."""
    return os.getenv("ENVIRONMENTS_DIR", "environment_files")


def cmd_list(_: argparse.Namespace) -> int:
    """List the registered policies with their one-line descriptions."""
    print("Registered policies:\n")
    for name in list_policies():
        doc = (get_policy(name).__doc__ or "").strip().splitlines()
        print(f"  {name:<12} {doc[0] if doc else ''}")
    print("\nGames:   twin fetch-games  then  twin games")
    print("Play:    twin play -p <policy> -g <game_id> [--render out.gif]")
    return 0


def _clone_community_games(tmp: str) -> str | None:
    """Shallow-clone the community repo into ``tmp``.

    Returns:
        The clone's environment_files/ directory, or None (after printing
        the error) when the clone fails or has no games.
    """
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", COMMUNITY_REPO, tmp],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"clone failed: {e}")
        return None
    src = os.path.join(tmp, "environment_files")
    if not os.path.isdir(src):
        print("no environment_files/ in the repo")
        return None
    return src


def _copy_games(src: str, dest: str, limit: int | None) -> int:
    """Copy up to ``limit`` game directories from ``src`` into ``dest``.

    Returns:
        The number of games copied.
    """
    games = sorted(os.listdir(src))
    if limit:
        games = games[:limit]
    os.makedirs(dest, exist_ok=True)
    for g in games:
        shutil.copytree(os.path.join(src, g), os.path.join(dest, g), dirs_exist_ok=True)
    return len(games)


def cmd_fetch_games(args: argparse.Namespace) -> int:
    """Download the public community games (MIT) for local, key-free play."""
    dest = _envs_dir()
    print(f"Fetching games from {COMMUNITY_REPO} ...")
    with tempfile.TemporaryDirectory() as tmp:
        src = _clone_community_games(tmp)
        if src is None:
            return 1
        count = _copy_games(src, dest, args.limit)
    print(
        f"Fetched {count} games into {dest}/ "
        "(MIT, github.com/theredbluepill/arc-interactive)\n"
        "List:  twin games\nPlay:  twin play -p randomwalk -g <game_id>"
    )
    return 0


def _format_games(envs: list[Any]) -> str:
    """Format the SDK's environment records as the `games` listing."""
    if not envs:
        return "No games found."
    lines = [f"{len(envs)} game(s):", ""]
    for e in envs:
        lines.append(f"  {getattr(e, 'game_id', '?'):<16} {getattr(e, 'title', '') or ''}")
    return "\n".join(lines)


def _list_environments(mode: OperationMode) -> tuple[list[Any], Exception | None]:
    """Query the SDK for playable games.

    Returns:
        ``(environments, error)`` — the list is empty when the query failed,
        with the exception in the second slot.
    """
    logging.disable(logging.CRITICAL)  # silence the SDK's auth/HTTP logging
    try:
        arc = Arcade(
            arc_api_key=os.getenv("ARC_API_KEY", ""),
            arc_base_url=os.getenv("ARC_BASE_URL", "https://three.arcprize.org"),
            operation_mode=mode,
            environments_dir=_envs_dir(),
        )
        return arc.get_environments(), None
    except Exception as e:  # noqa: BLE001
        return [], e
    finally:
        logging.disable(logging.NOTSET)


def cmd_games(_: argparse.Namespace) -> int:
    """List playable games (local or online, depending on the mode)."""
    mode = _default_mode()
    envs, err = _list_environments(mode)
    print(_format_games(envs))
    if envs:
        print("\nPlay:  twin play -p randomwalk -g <game_id>")
        return 0
    if err is not None:
        print(f"\n({type(err).__name__}: {err})")
    print(
        f"(mode={mode.value}; run `twin fetch-games` for local games, "
        "or set ARC_API_KEY in .env for online play)"
    )
    return 0


# ---------------------------------------------------------------------------
# Agentic play — the LLM agent policies (`twin` / `codex` / `claude-code`).
# These own a run workspace (pol.ws) under runs/<game>/ where each run
# auto-saves result.json + trajectory.gif + the learned memory; result.json is
# rewritten after every completed level so a timeout kill still leaves scores.
# ---------------------------------------------------------------------------

_AGENTIC_POLICIES = ("twin", "claude-code", "codex")


def _load_baseline(game: str) -> list[int]:
    """Per-level human baseline action counts from the game's metadata.json.

    Best-effort: an empty list just means per-level RHAE reports as unknown.
    """
    try:
        arc = Arcade(
            arc_api_key="",
            arc_base_url="",
            operation_mode=OperationMode.OFFLINE,
            environments_dir=_envs_dir(),
        )
        for e in arc.get_environments():
            if getattr(e, "game_id", "").startswith(game):
                mp = os.path.join(_envs_dir(), game, e.game_id.split("-")[1], "metadata.json")
                if os.path.exists(mp):
                    with open(mp) as f:
                        return json.load(f).get("baseline_actions", [])
                break
    except Exception:  # noqa: BLE001
        pass
    return []


def _per_level_rhae(level_steps: list[int], baseline: list[int]) -> list[dict[str, Any]]:
    """Score each level: rhae = min(baseline/agent, 1)**2, None when unscorable."""
    out: list[dict[str, Any]] = []
    for i, a in enumerate(level_steps):
        b = baseline[i] if i < len(baseline) else None
        rhae = round(min(b / a, 1.0) ** 2, 4) if b and a else None
        out.append({"level": i, "agent_steps": a, "baseline_steps": b, "rhae": rhae})
    return out


def _rhae_completed_only(per_level: list[dict[str, Any]]) -> float | None:
    """The OLD (buggy) metric — denominator over completed levels only.

    Kept solely to report the correction ratio; never the official score.
    """
    scored = [lv for lv in per_level if lv["rhae"] is not None]
    if not scored:
        return None
    num = sum((lv["level"] + 1) * lv["rhae"] for lv in scored)
    den = sum(lv["level"] + 1 for lv in scored)
    return round(num / den, 4) if den else None


def _save_gif(imgs: list[Image.Image], out: str, duration_ms: int) -> None:
    """Write a non-empty list of PIL images as one looping GIF (play + replay)."""
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=duration_ms, loop=0)


def _result_payload(
    pol: Policy,
    args: argparse.Namespace,
    baseline: list[int],
    obs_partial: Observation | None,
    episode: EpisodeResult | None,
    level_steps: list[int] | None,
    final: bool,
    integrity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the result.json record (its keys are a frozen contract)."""
    per_level = _per_level_rhae(level_steps or [], baseline)
    wl = (episode.win_levels if episode else (obs_partial.win_levels if obs_partial else 0)) or 0
    return {
        "game": args.game,
        "policy": args.policy,
        "model": getattr(pol, "model_display", None) or getattr(pol, "model", "?"),
        "reasoning_effort": getattr(pol, "reasoning_effort", None),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "complete": final,
        "won": episode.won if episode else False,
        "levels_completed": episode.levels_completed
        if episode
        else (len(level_steps) if level_steps else 0),
        "win_levels": episode.win_levels
        if episode
        else (obs_partial.win_levels if obs_partial else "?"),
        "total_steps": episode.steps if episode else (obs_partial.step if obs_partial else 0),
        "elapsed_s": round(episode.elapsed_s, 1) if episode else None,
        "truncated": episode.truncated if episode else True,
        "rhae_total": official_rhae(per_level, wl),  # OFFICIAL full-game denominator
        "rhae_total_completed_only": _rhae_completed_only(
            per_level
        ),  # old buggy value (for correction ratio)
        "per_level": per_level,
        "action_counts": episode.action_counts if episode else {},
        "tool_counts": getattr(pol, "tool_counts", {}),
        "total_tokens": getattr(pol, "tokens_total", 0),
        "cached_tokens": getattr(pol, "cached_tokens", 0),
        "integrity": integrity,
    }


def _write_result(
    ws: str,
    pol: Policy,
    args: argparse.Namespace,
    baseline: list[int],
    *,
    obs_partial: Observation | None = None,
    episode: EpisodeResult | None = None,
    level_steps: list[int] | None = None,
    final: bool = False,
    integrity: dict[str, Any] | None = None,
) -> None:
    """Write ``<ws>/result.json`` (rewritten per level; survives a timeout kill).

    Args:
        ws: Run workspace directory.
        pol: The agent policy (source of model/tool/token metadata).
        args: CLI namespace carrying the game and policy names.
        baseline: Per-level human baseline action counts.
        obs_partial: Latest observation, for mid-run incremental saves.
        episode: Final episode result, present only on the post-episode save.
        level_steps: Agent actions spent per completed level.
        final: True on the post-episode save.
        integrity: Post-run transcript-audit verdict (final save only).
    """
    data = _result_payload(pol, args, baseline, obs_partial, episode, level_steps, final, integrity)
    with open(os.path.join(ws, "result.json"), "w") as f:
        json.dump(data, f, indent=2)


@dataclass
class _LevelTally:
    """Mutable per-run tally of level completions (fed by the on_step hook)."""

    prev_levels: int = 0
    level_start: int = 0
    level_steps: list[int] = field(default_factory=list)


def _make_collector(
    pol: Policy,
    args: argparse.Namespace,
    baseline: list[int],
    grids: list[Grid],
    tally: _LevelTally,
) -> Callable[[Observation], None]:
    """Build the rollout on_step hook: collect frames + per-level step counts."""

    def _collect(obs: Observation) -> None:
        if obs.grid:
            grids.append([row[:] for row in obs.grid])
        # First frame: seed result.json so the live replay page knows the run's
        # identity (game/model/win_levels) before any level completes.
        ws0 = getattr(pol, "ws", None)
        if ws0 and not os.path.exists(os.path.join(ws0, "result.json")):
            _write_result(ws0, pol, args, baseline, obs_partial=obs, level_steps=[])
        # Live replay: refresh <ws>/replay.html after every real step so an open
        # browser tab shows the run in action (frames, twin diffs, reasoning).
        # Best-effort and cheap: frames are rendered once, rebuild is a re-parse.
        live_ws = getattr(pol, "ws", None)
        if live_ws:
            with contextlib.suppress(Exception):  # live page must never cost a run
                build_replay(live_ws, live=True)
        if obs.levels_completed > tally.prev_levels:
            tally.level_steps.append(obs.step - tally.level_start)
            tally.level_start = obs.step
            tally.prev_levels = obs.levels_completed
            # incremental save after every level — survives a timeout kill
            ws = getattr(pol, "ws", None)
            if ws:
                _write_result(
                    ws, pol, args, baseline, obs_partial=obs, level_steps=tally.level_steps
                )

    return _collect


def _make_agent_policy(args: argparse.Namespace) -> Policy:
    """Instantiate the agent policy wired to the run's CLI flags."""
    return make_policy(
        args.policy,
        trace=not args.quiet,
        memory_seed=args.memory_from,
        execute_mode=args.execute,
    )


def _run_rollout(
    pol: Policy, args: argparse.Namespace, on_step: Callable[[Observation], None]
) -> EpisodeResult:
    """Roll ``pol`` through one episode of the game, always closing the env."""
    env = ArcEnv(args.game)
    try:
        return rollout(
            pol,
            env,
            max_steps=args.max_steps,
            on_step=on_step,
            stop_after_level=getattr(args, "stop_after_level", None),
        )
    finally:
        env.close()


def _render_trajectory_gif(grids: list[Grid], ws: str) -> None:
    """Render trajectory.gif. Best-effort: a failure must not lose the run."""
    try:
        imgs = [to_image(g, step=i, scale=8) for i, g in enumerate(grids)]
        if imgs:
            _save_gif(imgs, os.path.join(ws, "trajectory.gif"), duration_ms=100)
    except Exception as e:  # noqa: BLE001
        print(f"  (GIF render failed: {e})")


def _build_replay_line(ws: str) -> str | None:
    """Build the run's forensic replay page; return its run-index summary line.

    Per-action forensic replay (frames, reasoning, twin code diffs between
    actions) — same page `twin replay-detail` builds, now produced by
    default so every run is immediately inspectable. Best-effort: a replay
    build failure must never lose the run's results.
    """
    try:
        n_a, n_m = build_replay(ws)
    except Exception as e:  # noqa: BLE001
        print(f"  (replay.html build failed: {e})")
        return None
    return (
        f"  replay.html      per-action frames + twin diffs ({n_a} actions, {n_m} model versions)"
    )


def _build_visual_line(ws: str) -> str | None:
    """Build the run's visual replay (the four primitives on the real env + the
    reward-model evolution) from the codex rollout. Best-effort; returns None and
    writes nothing for runs without a reconstructable twin history."""
    try:
        from .replay_overlays import build_visual_replay

        res = build_visual_replay(ws)
    except Exception as e:  # noqa: BLE001
        print(f"  (visual_replay.html build failed: {e})")
        return None
    if not res:
        return None
    _, n_g = res
    return f"  visual_replay.html  4 primitives on the real env + goal_reached evolving ({n_g} rewrites)"


def _print_run_summary(r: EpisodeResult, per_level: list[dict[str, Any]], pol: Policy) -> None:
    """Print the score line, the per-level RHAE table, and the tool usage."""
    rt = official_rhae(per_level, r.win_levels)
    rhae_str = f"  rhae={rt:.3f}" if rt is not None else ""
    print(f"won={r.won}  levels={r.levels_completed}/{r.win_levels}  steps={r.steps}{rhae_str}")
    if per_level:
        print("\n  level  agent  baseline  rhae")
        for lv in per_level:
            b = f"{lv['baseline_steps']:>8}" if lv["baseline_steps"] else "       ?"
            rh = f"{lv['rhae']:.3f}" if lv["rhae"] is not None else "   ?"
            print(f"    {lv['level']}    {lv['agent_steps']:>5}{b}  {rh}")
    tool_counts: dict[str, int] = getattr(pol, "tool_counts", {})
    if tool_counts:
        print("  tools: " + "  ".join(f"{k}×{v}" for k, v in sorted(tool_counts.items())))


def _print_run_outputs(ws: str, replay_line: str | None) -> None:
    """Print the index of what the run saved into its workspace."""
    print(f"\nrun saved → {ws}/")
    print("  trajectory.gif   visual playback")
    if replay_line:
        print(replay_line)
    print(f"  result.json      scores + per-level breakdown  (complete={True})")
    print("  transcript.jsonl append-only full log (uncompacted, replayable)")
    print("  memory/          learned world model")


def _integrity_verdict(game: str, ws: str) -> dict[str, Any]:
    """Audit the run's transcript against the game source (see twin.integrity)."""
    sigs = source_signatures(game)
    tpath = os.path.join(ws, "transcript.jsonl")
    verdict = audit_transcript(tpath, sigs)
    verdict.update(audit_commands(tpath))
    agent_log = os.path.join(ws, "agent.log")
    if os.path.exists(agent_log):  # CLI-agent runs: audit the agent's own trace too
        extra = audit_transcript(agent_log, sigs)
        verdict["blocked"] += extra["blocked"]
        verdict["leaked"] = verdict["leaked"] or extra["leaked"]
    status = "LEAKED — RESULTS INVALID" if verdict["leaked"] else "clean"
    attempts = verdict.get("attempts", 0)
    print(
        f"  integrity: {status} (blocked: {verdict['blocked']}, "
        f"forbidden-path attempts: {attempts})"
    )
    return verdict


def _resolve_budget(args: argparse.Namespace, baseline: list[int]) -> str:
    """Default the action budget to 2x the game's total human baseline.

    The budget is an evaluation resource, not a tuning knob: a flat cap
    starves long games (vc33's human total is 447 actions). Explicit
    --max-steps still overrides for scoped experiments.

    Returns:
        A human-readable description of the budget for the run banner.
    """
    if args.max_steps is not None:
        return f"{args.max_steps} (--max-steps)"
    if baseline:
        args.max_steps = 2 * sum(baseline)
        return f"{args.max_steps} (2x human total {sum(baseline)})"
    return "policy default"


def _play_agentic(args: argparse.Namespace) -> int:
    """One auto-saved run of an LLM agent policy (see section comment above)."""
    baseline = _load_baseline(args.game)
    budget_note = _resolve_budget(args, baseline)
    pol = _make_agent_policy(args)
    grids: list[Grid] = []
    tally = _LevelTally()
    root = os.getenv("TELL_RUNS_DIR", "runs")
    print(
        f"Running {args.policy} on {args.game!r} — this run will land in "
        f"{root}/{args.game}/<timestamp>_{args.policy}_<model>/\n"
        f"  action budget: {budget_note}\n"
    )
    try:
        r = _run_rollout(pol, args, _make_collector(pol, args, baseline, grids, tally))
    finally:
        shutdown = getattr(pol, "shutdown", None)
        if callable(shutdown):
            shutdown()  # stop a spawned CLI-agent process, win or crash
    ws = getattr(pol, "ws", None)
    if not ws:
        return 0
    verdict = _integrity_verdict(args.game, ws)
    _write_result(
        ws,
        pol,
        args,
        baseline,
        episode=r,
        level_steps=tally.level_steps,
        final=True,
        integrity=verdict,
    )
    _render_trajectory_gif(grids, ws)
    replay_line = _build_replay_line(ws)
    visual_line = _build_visual_line(ws)
    _print_run_summary(r, _per_level_rhae(tally.level_steps, baseline), pol)
    _print_run_outputs(ws, replay_line)
    if visual_line:
        print(visual_line)
    return 0


def _play_render(args: argparse.Namespace) -> int:
    """`play --render`: run one episode and save it as an animated GIF."""
    print(f"Rendering '{args.policy}' on '{args.game}' -> {args.render}")
    env = ArcEnv(args.game, tags=["render"])
    try:
        path, r = render_episode(
            make_policy(args.policy),
            env,
            args.render,
            max_steps=args.max_steps,
            scale=args.scale,
            fps=args.fps,
        )
    finally:
        env.close()
    print(
        f"saved {path}  (won={r.won} levels={r.levels_completed}/{r.win_levels} "
        f"steps={r.steps} state={r.terminal_state.name})"
    )
    return 0


def _play_episodes(args: argparse.Namespace) -> int:
    """Plain `play`: run the policy for N episodes, printing one line each."""
    print(f"Playing '{args.policy}' on '{args.game}' ({args.episodes} episode(s))...\n")
    tags = [t.strip() for t in args.tags.split(",")] if args.tags else None
    episodes = play(
        args.policy,
        args.game,
        episodes=args.episodes,
        max_steps=args.max_steps,
        tags=tags,
    )
    for i, r in enumerate(episodes):
        print(
            f"episode {i}: won={r.won} levels={r.levels_completed}/{r.win_levels} "
            f"steps={r.steps} state={r.terminal_state.name}"
        )
    return 0


def cmd_play(args: argparse.Namespace) -> int:
    """Run one policy on one game, routing to the right play mode."""
    get_policy(args.policy)  # fail fast

    # agentic policies: run once, auto-save GIF + result.json + memory into runs/
    if args.policy in _AGENTIC_POLICIES:
        return _play_agentic(args)
    if args.render:
        return _play_render(args)
    return _play_episodes(args)


def _print_bundled_replays() -> int:
    """List the replays bundled with the package (TELL's real trajectories)."""
    print(f"Bundled replays (TELL's real trajectories): {', '.join(bundled_games()) or '(none)'}")
    print("Use:  twin replay -g ft09 --render ft09_replay.gif")
    return 0


def _render_replay_gif(replay: Replay, frames: list[ReplayFrame], args: argparse.Namespace) -> int:
    """Render ``frames`` to the GIF path implied by ``args``; 0 on success."""
    out = args.render or f"{replay.game_id}_replay.gif"
    print(
        f"Rendering {len(frames)} frames from TELL's {replay.game_id} trajectory "
        f"({replay.completed_levels} levels completed) → {out}"
    )
    try:
        imgs = [to_image(f.grid, step=i, scale=args.scale) for i, f in enumerate(frames)]
        _save_gif(imgs, out, duration_ms=int(1000 / max(args.fps, 1)))
        print(f"saved {out}  ({len(imgs)} frames, {os.path.getsize(out) // 1024}KB)")
    except Exception as e:
        print(f"render failed: {e}")
        return 1
    return 0


def _print_replay_log(replay: Replay) -> None:
    """Print the replay's action log and its final world-model snapshot."""
    print(f"\nTELL's action log for {replay.game_id}:")
    for f in replay.action_frames():
        if f.action:
            marker = " ✓ level!" if f.action_index in replay.level_steps else ""
            print(f"  step {f.action_index:3d}  {f.action}{marker}")
    if replay.memory_snapshots:
        snap = replay.memory_snapshots[-1]["content"]
        print(f"\nFinal world model ({len(snap)} chars):\n")
        print(snap[:1200])


def cmd_replay(args: argparse.Namespace) -> int:
    """Render a bundled replay trajectory as an animated GIF (no API key needed)."""
    if args.file:
        replay = load(args.file)
    elif args.game:
        try:
            replay = load_bundled(args.game)
        except FileNotFoundError as e:
            print(f"error: {e}")
            return 1
    else:
        return _print_bundled_replays()

    frames = replay.action_frames() if args.actions_only else replay.frames
    if not frames:
        print("replay has no frames")
        return 1
    if _render_replay_gif(replay, frames, args) != 0:
        return 1
    if not args.quiet:
        _print_replay_log(replay)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Run several policies on one game and rank them."""
    policies = args.policy or list_policies()
    for name in policies:
        get_policy(name)
    print(f"Comparing on game '{args.game}' ({args.episodes} episode(s) each)\n")
    compare(list(policies), args.game, episodes=args.episodes, max_steps=args.max_steps)
    return 0


def cmd_replay_detail(args: argparse.Namespace) -> int:
    """Reconstruct a run's per-action twin evolution -> <run>/replay.html."""
    run = args.run or latest_run()
    if not run:
        print("error: no run directory given and none found under runs/.")
        return 1
    try:
        n_a, n_m = build_replay(run)
    except FileNotFoundError as e:
        print(f"error: {e}")
        return 1
    print(f"replay → {os.path.join(run, 'replay.html')}  ({n_a} actions, {n_m} model versions)")
    return 0


# ---------------------------------------------------------------------------
# Argument parser
#
# One small builder per subcommand, registered in build_parser() at the bottom.
# Adding a command = write cmd_<name>() above, add a _sub_<name>() here, list it
# in build_parser().
# ---------------------------------------------------------------------------


def _add_render_flags(p: argparse.ArgumentParser, *, scale: int, fps: int) -> None:
    """GIF output trio shared by `play` and `replay` (they differ only in defaults)."""
    p.add_argument("--render", metavar="PATH.gif", default=None, help="Save an animated GIF.")
    p.add_argument("--scale", type=int, default=scale, help="Render pixels per cell.")
    p.add_argument("--fps", type=int, default=fps, help="Render frames per second.")


def _sub_discovery(sub) -> None:
    """`list` / `games` / `fetch-games` — find out what you can run."""
    sub.add_parser("list", help="List registered policies.").set_defaults(func=cmd_list)

    sub.add_parser("games", help="List playable games (local or online).").set_defaults(
        func=cmd_games
    )

    fg = sub.add_parser("fetch-games", help="Download community games for local play (MIT).")
    fg.add_argument("--limit", type=int, default=None, help="Only fetch the first N games.")
    fg.set_defaults(func=cmd_fetch_games)


def _sub_play(sub) -> None:
    """`play` — the main entry point: run one policy on one game."""
    pl = sub.add_parser("play", help="Play a real ARC-AGI-3 game (local by default).")

    # What to run.
    pl.add_argument("-p", "--policy", required=True)
    pl.add_argument("-g", "--game", required=True)
    pl.add_argument("-n", "--episodes", type=int, default=1)

    # How far to run. --max-steps caps *scored* game actions (the RHAE resource).
    pl.add_argument("--max-steps", type=int, default=None, dest="max_steps")
    pl.add_argument(
        "--stop-after-level",
        type=int,
        default=None,
        dest="stop_after_level",
        help="End the episode once this 0-indexed level is completed "
        "(single-level WorldCoder-style scoping).",
    )

    # World-model seeding — the staged-chain mechanism (LLM agent policies only).
    pl.add_argument(
        "--memory-from",
        default=None,
        dest="memory_from",
        metavar="RUN_DIR",
        help="Seed the world model from a prior run dir, e.g. runs/ft09-…/<run>.",
    )
    pl.add_argument(
        "--execute",
        action="store_true",
        help="Inference mode: use the seeded world model, don't re-explore.",
    )

    # Output & bookkeeping.
    _add_render_flags(pl, scale=12, fps=8)
    pl.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Silence the live tool-use trace (on by default).",
    )
    pl.add_argument("-t", "--tags", default=None, help="Comma-separated scorecard tags.")

    pl.set_defaults(func=cmd_play)


def _sub_replay(sub) -> None:
    """`replay` — render a bundled/recorded trajectory to a GIF; needs no API key."""
    rp = sub.add_parser(
        "replay", help="Render a bundled replay as an animated GIF (no API key needed)."
    )
    rp.add_argument("-g", "--game", default=None, help="Bundled game id (e.g. ft09).")
    rp.add_argument("-f", "--file", default=None, help="Path to a custom .json.gz replay.")
    _add_render_flags(rp, scale=8, fps=12)
    rp.add_argument(
        "--actions-only",
        action="store_true",
        dest="actions_only",
        help="Skip mid-animation frames (one frame per game action).",
    )
    rp.add_argument("-q", "--quiet", action="store_true")
    rp.set_defaults(func=cmd_replay)


def _sub_compare(sub) -> None:
    """`compare` — A/B several policies on one game and rank them."""
    cp = sub.add_parser("compare", help="Run several policies on one game and rank them.")
    cp.add_argument("-p", "--policy", action="append", help="Policy name (repeatable).")
    cp.add_argument("-g", "--game", required=True)
    cp.add_argument("-n", "--episodes", type=int, default=3)
    cp.add_argument("--max-steps", type=int, default=None, dest="max_steps")
    cp.set_defaults(func=cmd_compare)


def _sub_replay_detail(sub) -> None:
    """`replay-detail` — forensic per-action HTML replay built from a run's transcript."""
    rd = sub.add_parser(
        "replay-detail",
        help="Reconstruct per-action twin evolution (model diffs, before/after frames, "
        "reasoning) from a run's transcript -> <run>/replay.html.",
    )
    rd.add_argument(
        "run",
        nargs="?",
        default=None,
        help="run directory (default: latest run with a transcript).",
    )
    rd.set_defaults(func=cmd_replay_detail)


def cmd_visual_replay(args: argparse.Namespace) -> int:
    """Render the four primitives on the real env + the reward-model evolution."""
    from .replay_overlays import build_visual_replay

    run = args.run or latest_run()
    if not run:
        print("error: no run directory given and none found under runs/.")
        return 1
    res = build_visual_replay(run)
    if not res:
        print("could not build visual replay — no reconstructable twin history "
              "(needs a codex run with a ~/.codex/sessions rollout).")
        return 1
    n_a, n_g = res
    print(f"visual_replay.html -> {run}/visual_replay.html  ({n_a} actions, {n_g} goal_reached rewrites)")
    return 0


def _sub_visual_replay(sub) -> None:
    """`visual-replay` — the four primitives on the real env + reward-model evolution."""
    vr = sub.add_parser(
        "visual-replay",
        help="Render validate/plan/explore/goal-belief overlays per action + the "
        "goal_reached reward model evolving -> <run>/visual_replay.html.",
    )
    vr.add_argument("run", nargs="?", default=None, help="run directory (default: latest run).")
    vr.set_defaults(func=cmd_visual_replay)


def build_parser() -> argparse.ArgumentParser:
    """Assemble the `twin` parser from the per-subcommand builders."""
    p = argparse.ArgumentParser(prog="twin", description="Build & test ARC-AGI-3 agents.")
    sub = p.add_subparsers(dest="command", required=True)
    _sub_discovery(sub)  # list / games / fetch-games
    _sub_play(sub)  # run a policy on a game
    _sub_replay(sub)  # watch a recorded trajectory
    _sub_compare(sub)  # rank policies on a game
    _sub_replay_detail(sub)  # per-action forensic replay of a run
    _sub_visual_replay(sub)  # 4 primitives + reward-model evolution
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: parse ``argv`` and dispatch to the subcommand handler."""
    load_dotenv()
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
