"""CLI coding agents (Claude Code / Codex) as game-playing policies.

Confinement: claude-code is bounded by permission DENY rules (guard_settings:
no Read/Edit/Write/Bash outside the run workspace, plus explicit game-source
denials). Codex uses a deny-by-default granular permission profile: generated
commands can read/write the run workspace plus the minimum OS/toolchain paths
needed to execute, and cannot request an unsandboxed retry. Both policies are
also checked post-hoc by the integrity audit.

Instead of our raw-API tool loop, the "brain" is an external agentic CLI
spawned once in the run workspace. It has no function-calling tools from us —
it acts through the file bridge (see brief.py): the harness writes frames +
``state/turn.json`` each step; the agent appends to ``state/actions.jsonl``
(normally via the seeded ``submit.py``). ``act()`` simply waits for the next
submitted action, so every piece of existing plumbing — rollout, result.json,
RHAE, transitions log, integrity audit, replay.html — works unchanged.

Model/effort options ride the same knobs as the API agents: ``model``
(or $OPENAI_MODEL) maps to the CLI's --model/-m flag; ``reasoning_effort``
(or $OPENAI_REASONING_EFFORT) maps to the CLI's effort setting.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import sys
import time
from typing import Any

from ..core import Action, Observation, Policy, register_policy
from ..render import to_image
from ..twin.prompts import ARC_UTILS
from .brief import BRIEF, SUBMIT_SRC

logger = logging.getLogger(__name__)


def _brief() -> str:
    """The mission brief. ARC_CLI_BRIEF_FILE overrides it (e.g. a plain,
    no-world-model brief for ablation) — unset uses the default world-model brief."""
    p = os.getenv("ARC_CLI_BRIEF_FILE")
    if p and os.path.exists(p):
        return open(p, errors="ignore").read()
    return BRIEF


# Minimal submit tool for the ARC_CLI_MINIMAL ablation: append the action to the
# bridge and wait for the frame — NO model.py gate, NO validation, NO receipts.
PLAY_SRC = '''\
#!/usr/bin/env python3
"""Play one action and see what changed: python3 play.py ACTION6:x,y [why]."""
import json, sys, time
def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python3 play.py ACTION6:x,y [why]"); return 2
    turn = json.load(open("state/turn.json"))
    if turn.get("done"):
        print("run is over"); return 1
    step = turn["step"]
    reason = " ".join(sys.argv[2:])[:300]
    with open("state/actions.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "action": sys.argv[1], "reason": reason}) + "\\n")
    for _ in range(300):  # 150s: MUST return before any watchdog fires so the agent regains control
        time.sleep(0.5)
        t = json.load(open("state/turn.json"))
        if t.get("done") or t["step"] > step:
            prev = json.load(open("frames/prev.json")); cur = json.load(open("frames/latest.json"))
            ch = [(x, y, prev[y][x], cur[y][x])
                  for y in range(min(len(prev), len(cur)))
                  for x in range(min(len(prev[y]), len(cur[y]))) if prev[y][x] != cur[y][x]]
            print(json.dumps({"ok": True, "turn": t, "changed_cells": len(ch),
                              "changes(x,y,old,new)": ch[:120]}))
            return 0
    print(json.dumps({"ok": False, "error": "timed out"})); return 1
if __name__ == "__main__":
    sys.exit(main())
'''

# One CLI turn may hide many free tool calls; give it room but bound the wait
# so a dead/hung agent cannot stall a run forever.
TURN_TIMEOUT_S = float(os.getenv("ARC_CLI_TURN_TIMEOUT", "900"))
_POLL_S = 0.25

# One `claude -p` / `codex exec` invocation is ONE conversation; a full game
# outlives it. When the CLI ends its conversation mid-run we relaunch it with
# a resume prompt — the workspace (memory/, model.py, state/) is the durable
# brain that carries context across conversations.
MAX_RESPAWNS = int(os.getenv("ARC_CLI_MAX_RESPAWNS", "50"))
_MISSION = "Read BRIEF.md and carry out the mission until the run is done."
_RESUME = (
    "You are RESUMING an in-progress run: your previous conversation ended "
    "but the mission is NOT done. Read BRIEF.md for the rules, then "
    "memory/MEMORY.md and state/turn.json for where you left off, and "
    "continue until the run is done."
)

_CODEX_PROFILE = "arc_run"
_MACOS_COMMAND_LINE_TOOLS = "/Library/Developer/CommandLineTools"


class CliAgentPolicy(Policy):
    """Base: spawn an agentic CLI in the workspace, bridge actions by file."""

    max_actions = 1_000
    requires_api = True
    agent_name = "cliagent"  # subclasses: binary + arg builder below
    model_env = "ARC_CLI_MODEL"  # per-CLI env var (OPENAI_MODEL is API-agent-speak)
    default_model = ""  # empty -> the CLI's own default
    default_effort = ""  # per-CLI max-thinking default
    extra_env: dict[str, str] = {}  # environment added to the spawned CLI

    def __init__(
        self,
        model: str | None = None,
        reasoning_effort: str | None = None,
        trace: bool = True,
        **_: Any,  # accept-and-ignore harness kwargs meant for the API agents
    ) -> None:
        """Configure the CLI agent policy (no side effects until setup()).

        Args:
            model: CLI model override (falls back to $OPENAI_MODEL; empty ->
                the CLI's own default).
            reasoning_effort: CLI effort override ($OPENAI_REASONING_EFFORT).
            trace: stream submitted actions to stdout.
        """
        self.model = model or os.getenv(self.model_env, self.default_model)
        # What result.json/replay display when the CLI runs on its own default.
        self.model_display = self.model or f"{self.agent_name} plan-default"
        # ARC_CLI_EFFORT (not OPENAI_REASONING_EFFORT — API-agent vocabulary whose
        # .env value would silently downgrade the CLI's thinking budget).
        self.reasoning_effort = (
            reasoning_effort or os.getenv("ARC_CLI_EFFORT") or self.default_effort
        )
        self.trace = trace

    # -- subclass surface ------------------------------------------------------

    def agent_cmd(self, prompt: str) -> list[str]:
        """The command line that launches the CLI agent (subclasses override)."""
        raise NotImplementedError

    def agent_env(self) -> dict[str, str]:
        """Environment overrides for the spawned CLI process."""
        return dict(self.extra_env)

    def _prepare_workspace(self) -> None:
        """Subclass hook for agent-specific workspace isolation files."""

    def _verify_confinement(self) -> None:
        """Subclass hook for a fail-closed sandbox preflight."""

    # -- lifecycle --------------------------------------------------------------

    def setup(self, game_id: str) -> None:
        """Create the bridged workspace and launch the CLI agent process."""
        from ..agent.workspace import make_workspace

        self.game_id = game_id
        # ARC_CLI_MINIMAL: bare e2e ablation — no model.py, no arc_utils, no
        # world-model bridge; just play.py (submit an action, see the result).
        if os.getenv("ARC_CLI_MINIMAL"):
            extra_files = {"play.py": PLAY_SRC, "BRIEF.md": _brief()}
            au_src = ""
            mem = {"memory/NOTES.md": "# Notes\n"}
        else:
            extra_files = {"model.py": "", "BRIEF.md": _brief(),
                           "submit.py": SUBMIT_SRC}
            au_src = ARC_UTILS
            mem = {"memory/MEMORY.md": "# World Model\n"}
        self.ws = os.path.abspath(
            make_workspace(
                game_id,
                policy=self.agent_name,
                model=self.model_display,
                memory_files=mem,
                extra_files=extra_files,
                arc_utils_src=au_src,
            )
        )
        self._write_guard_settings()
        self._isolate_workspace()
        os.makedirs(os.path.join(self.ws, "state"), exist_ok=True)
        self._actions_path = os.path.join(self.ws, "state", "actions.jsonl")
        with open(self._actions_path, "a"):
            pass  # ensure the bridge file exists before the agent starts
        self._consumed = 0
        self._prev: Observation | None = None
        self._last_action: str | None = None
        self.tool_counts: dict[str, int] = {}
        self._respawns = 0
        self._fast_exits = 0
        self._spawn_t = 0.0
        self._proc: subprocess.Popen | None = None
        self._prepare_workspace()
        self._verify_confinement()
        logger.info("%s run: %s", self.agent_name, self.ws)

    def _write_guard_settings(self) -> None:
        """Deterministic no-cheating guard for Claude Code: permission rules.

        Deny rules confine the agent (game source, harness, memory, any escape
        from the workspace); allow rules restore full python/tooling INSIDE the
        box (headless mode otherwise refuses interpreters, which silently
        disables the whole world-model method — observed: an agent reduced to
        jq for everything).
        """
        # Include the checkout directory as well as the import package. During a
        # source rename those names can differ (for example, an existing clone
        # may still use its old local directory name).
        package_root = os.path.dirname(os.path.dirname(__file__))
        repo_root = os.path.dirname(package_root)
        deny_dirs = ("environment_files", "ground_truth", "tests/golden", "twin")
        if os.path.isfile(os.path.join(repo_root, "pyproject.toml")):
            deny_dirs += (os.path.basename(repo_root),)
        deny_dirs = tuple(dict.fromkeys(deny_dirs))
        rules = [f"Read(**/{d}/**)" for d in deny_dirs] + [f"Bash(*{d}*)" for d in deny_dirs]
        # Workspace confinement: no file tool or bash may leave the run dir.
        # Relative escapes (../) and absolute repo paths (which contain the
        # checkout directory name denied above) cover both escape routes.
        rules += ["Read(../**)", "Edit(../**)", "Write(../**)", "Bash(*../*)"]
        rules += ["Read(**/.claude/**)", "Bash(*.claude*)"]  # session config/memory
        allow = [
            "Bash(python3 *)",
            "Bash(python *)",
            "Bash(uv run *)",
            "Bash(sh *)",
            "Bash(jq *)",
            "Bash(head *)",
            "Bash(tail *)",
        ]
        with open(os.path.join(self.ws, "guard_settings.json"), "w") as f:
            json.dump({"permissions": {"deny": rules, "allow": allow}}, f, indent=1)

    def _isolate_workspace(self) -> None:
        """Make the workspace its own project so nothing leaks in from the repo.

        A .git root stops the CLI's upward project discovery: without it the
        workspace (which lives inside the repo) resolves to the REPO as project
        root, auto-loading the researcher's project memory — which contains
        game mechanics — into the spawned agent (observed contamination).
        Rooted at the workspace, the project memory key is the workspace path:
        fresh and empty. Deliberate reads of any .claude path are denied by the
        guard and counted by the integrity audit. Auth (keychain) is untouched.
        """
        subprocess.run(  # noqa: S603 — git init in our own fresh dir
            ["git", "init", "-q"], cwd=self.ws, check=False, capture_output=True
        )

    def _spawn(self, prompt: str) -> None:
        """Start the CLI agent, appending its full output to agent.log."""
        cmd = self.agent_cmd(prompt)
        log = open(os.path.join(self.ws, "agent.log"), "a")  # noqa: SIM115 — must outlive this call (Popen owns it)
        env = {**os.environ, **self.agent_env()}
        self._proc = subprocess.Popen(  # noqa: S603 — launching the configured agent CLI
            cmd,
            cwd=self.ws,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
        )
        self._spawn_t = time.monotonic()
        logger.info("%s: launched %s (pid %d)", self.agent_name, cmd[0], self._proc.pid)

    def reset(self) -> None:
        """Level boundary: drop transition tracking.

        Cross-level (prev, action, next) pairs are not game dynamics — they
        would pollute transitions.jsonl and hide the replay level divider.
        """
        self._prev = None
        self._last_action = None

    def shutdown(self) -> None:
        """Signal done and stop the CLI agent process (idempotent)."""
        with contextlib.suppress(OSError):  # pragma: no cover
            self._write_turn({"done": True})
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self._proc.kill()
        # Rewrite the CLI's own trace into our transcript schema so replay.html
        # renders the run's inner story like any API-agent run.
        with contextlib.suppress(Exception):
            from .convert import convert_agent_log

            n, tokens = convert_agent_log(self.ws, _brief(), model=self.model_display)
            self.tokens_total = tokens  # read by result.json after shutdown
            logger.info(
                "%s: converted agent.log -> transcript.jsonl (%d lines, %d tokens)",
                self.agent_name,
                n,
                tokens,
            )

    # -- the bridge --------------------------------------------------------------

    def act(self, obs: Observation) -> Action:
        """Publish the observation, then block until the agent submits an action."""
        self._log_transition(obs)
        self._publish(obs)
        if self._proc is None:
            self._spawn(_MISSION)
        entry = self._next_action()
        self._sync_transcript()
        self._prev = obs
        self._last_action = str(entry.get("action", ""))
        if self.trace:
            print(
                f"  {self.game_id} step {obs.step}  [{self.agent_name}] "
                f"→ {self._last_action}  {str(entry.get('reason', ''))[:80]}",
                flush=True,
            )
        return self._parse(self._last_action, obs)

    def is_finished(self, obs: Observation) -> bool:
        """Stop on a win only; a dead CLI process is respawned, not fatal."""
        return obs.is_win

    def _sync_transcript(self) -> None:
        """Refresh transcript.jsonl from agent.log after every action.

        The live replay.html rebuild (cli collector) renders from
        transcript.jsonl; without a per-step sync a CLI run has no page
        until shutdown. Best-effort: a sync failure must never cost a run.
        """
        with contextlib.suppress(Exception):
            from .convert import convert_agent_log

            convert_agent_log(self.ws, _brief(), model=self.model_display)

    def _publish(self, obs: Observation) -> None:
        """Write frames + turn.json for the agent to read."""
        fdir = os.path.join(self.ws, "frames")
        os.makedirs(fdir, exist_ok=True)
        if self._prev is not None:
            with open(os.path.join(fdir, "prev.json"), "w") as f:
                json.dump(self._prev.grid, f)
        with open(os.path.join(fdir, "latest.json"), "w") as f:
            json.dump(obs.grid, f)
        with contextlib.suppress(Exception):  # rendering is best-effort
            to_image(obs.grid, step=obs.step, scale=8).save(os.path.join(fdir, "latest.png"))
        self._write_turn(
            {
                "step": obs.step,
                "levels_completed": obs.levels_completed,
                "win_levels": obs.win_levels,
                "state": obs.state.name,
                "available_actions": [a.name for a in obs.available_actions],
            }
        )

    def _write_turn(self, payload: dict) -> None:
        """Atomically replace state/turn.json (the agent polls it)."""
        path = os.path.join(self.ws, "state", "turn.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, path)

    def _next_action(self) -> dict:
        """Block until a new line lands in actions.jsonl (bounded by the timeout).

        Raises:
            RuntimeError: agent died or went silent — better to end the run
                loudly than burn the budget waiting.
        """
        deadline = time.monotonic() + TURN_TIMEOUT_S
        while time.monotonic() < deadline:
            with open(self._actions_path) as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            if len(lines) > self._consumed:
                self._consumed += 1
                return json.loads(lines[self._consumed - 1])
            if self._proc is not None and self._proc.poll() is not None:
                self._respawn_or_raise()
                deadline = time.monotonic() + TURN_TIMEOUT_S
            time.sleep(_POLL_S)
        raise RuntimeError(f"{self.agent_name} submitted nothing for {TURN_TIMEOUT_S:.0f}s")

    def _respawn_or_raise(self) -> None:
        """Relaunch an agent whose conversation ended before the run did.

        Raises:
            RuntimeError: the respawn budget is spent, or the CLI is in an
                instant-exit crash loop (auth/quota outage — e.g. "usage
                limit reached"): unrecoverable, so fail fast with the CLI's
                own last error instead of burning 50 futile relaunches.
        """
        fast = time.monotonic() - self._spawn_t < 15
        self._fast_exits = self._fast_exits + 1 if fast else 0
        if self._respawns >= MAX_RESPAWNS or self._fast_exits >= 3:
            why = self._last_cli_error() or "no error output"
            raise RuntimeError(
                f"{self.agent_name} unrecoverable after {self._respawns} respawns: {why}"
            )
        self._respawns += 1
        logger.warning(
            "%s: conversation ended mid-run — respawn %d/%d",
            self.agent_name,
            self._respawns,
            MAX_RESPAWNS,
        )
        self._spawn(_RESUME)

    def _last_cli_error(self) -> str:
        """The most recent error message in agent.log (crash-loop diagnosis)."""
        try:
            with open(os.path.join(self.ws, "agent.log"), errors="ignore") as f:
                lines = f.read().splitlines()
        except OSError:  # pragma: no cover
            return ""
        for ln in reversed(lines):
            if '"error"' in ln or "error" in ln[:40].lower():
                return ln.strip()[:300]
        return ""

    def _parse(self, action: str, obs: Observation) -> Action:
        """'ACTIONn' / 'ACTIONn:x,y' -> Action (click coords required for ACTION6)."""
        from arcengine import GameAction

        base, _, coords = action.partition(":")
        if base == "ACTION6":
            x, y = (int(v) for v in coords.split(","))
            return Action.click(x, y, reasoning=f"{self.agent_name}")
        ga = getattr(GameAction, base, None)
        if ga is None or not obs.can(ga):
            ga = GameAction.ACTION1
        return Action.simple(ga, reasoning=f"{self.agent_name}")

    def _log_transition(self, obs: Observation) -> None:
        """Append the (prev, action, next) triple"""
        if self._prev is None or not self._last_action:
            return
        rec = {"prev": self._prev.grid, "action": self._last_action, "next": obs.grid,
               "level": obs.levels_completed, "step": obs.step}
        try:
            with open(os.path.join(self.ws, "transitions.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:  # pragma: no cover
            logger.warning("%s: could not log transition: %s", self.agent_name, e)


@register_policy("claude-code")
class ClaudeCodePolicy(CliAgentPolicy):
    """Claude Code (headless `claude -p`) playing through the file bridge."""

    agent_name = "claude-code"
    model_env = "ARC_CLAUDE_MODEL"
    default_model = "fable"  # Claude Fable 5 — the strongest plan model (verified alias)
    # Max interleaved thinking budget — the CLI reads this from its environment.
    extra_env = {"MAX_THINKING_TOKENS": "31999"}

    def agent_cmd(self, prompt: str) -> list[str]:
        cmd = [
            os.getenv("ARC_CLAUDE_BIN", "claude"),
            "-p",
            prompt,
            "--permission-mode",
            "acceptEdits",
            "--output-format",
            "stream-json",
            "--verbose",
            "--settings",
            "guard_settings.json",
        ]
        if self.model:
            cmd += ["--model", self.model]
        return cmd


@register_policy("codex")
class CodexPolicy(CliAgentPolicy):
    """OpenAI Codex CLI (`codex exec`) playing through the file bridge."""

    agent_name = "codex"
    model_env = "ARC_CODEX_MODEL"
    # Deliberately NO default -m: explicit slugs 404 on the subscription backend
    # (only config-default resolution maps them to servable variants); the user's
    # ~/.codex/config.toml pin (gpt-5.6-luna) is the effective default.
    default_model = ""
    default_effort = "xhigh"  # verified accepted on this plan

    def _permission_overrides(self) -> list[str]:
        """Closed-by-default Codex filesystem/network permission profile."""
        filesystem = ['":minimal"="read"', '":workspace_roots"="write"']
        if sys.platform == "darwin":
            filesystem.append(f'"{_MACOS_COMMAND_LINE_TOOLS}"="read"')
        profile = (
            f"permissions.{_CODEX_PROFILE}={{"
            'workspace_roots={"."=true},'
            f"filesystem={{{','.join(filesystem)}}},"
            "network={enabled=false}"
            "}"
        )
        return [
            "-c",
            profile,
            "-c",
            f'default_permissions="{_CODEX_PROFILE}"',
            "-c",
            'approval_policy="never"',
        ]

    def _prepare_workspace(self) -> None:
        """Keep shell startup, temp files, and tool config inside the run."""
        for rel in ("state/.tmp", ".home", ".xdg", ".cache"):
            os.makedirs(os.path.join(self.ws, rel), exist_ok=True)
        lines = [
            'export TMPDIR="$PWD/state/.tmp"',
            'export TMP="$TMPDIR"',
            'export TEMP="$TMPDIR"',
            'export GIT_CONFIG_GLOBAL=/dev/null',
            'export GIT_CONFIG_NOSYSTEM=1',
            'export XDG_CONFIG_HOME="$PWD/.xdg"',
            'export XDG_CACHE_HOME="$PWD/.cache"',
        ]
        if sys.platform == "darwin":
            lines.insert(0, f'export PATH="{_MACOS_COMMAND_LINE_TOOLS}/usr/bin:$PATH"')
        with open(os.path.join(self.ws, ".zprofile"), "w") as f:
            f.write("\n".join(lines) + "\n")

    def agent_env(self) -> dict[str, str]:
        """Isolate shell-visible home/config paths while preserving Codex auth."""
        codex_home = os.getenv("CODEX_HOME") or os.path.join(
            os.path.expanduser("~"), ".codex"
        )
        tmp = os.path.join(self.ws, "state", ".tmp")
        env = {
            **super().agent_env(),
            "CODEX_HOME": codex_home,
            "HOME": os.path.join(self.ws, ".home"),
            "ZDOTDIR": self.ws,
            "TMPDIR": tmp,
            "TMP": tmp,
            "TEMP": tmp,
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "XDG_CONFIG_HOME": os.path.join(self.ws, ".xdg"),
            "XDG_CACHE_HOME": os.path.join(self.ws, ".cache"),
        }
        if sys.platform == "darwin":
            env["PATH"] = (
                f"{_MACOS_COMMAND_LINE_TOOLS}/usr/bin:"
                f"{os.environ.get('PATH', '')}"
            )
        return env

    def _verify_confinement(self) -> None:
        """Fail before play unless local reads work and repo reads are denied."""
        codex = os.getenv("ARC_CODEX_BIN", "codex")
        base = [
            codex,
            "sandbox",
            *self._permission_overrides(),
            "--permission-profile",
            _CODEX_PROFILE,
            "--cd",
            self.ws,
            "--",
            "/usr/bin/head",
            "-c",
            "1",
        ]
        env = {**os.environ, **self.agent_env()}
        allowed = subprocess.run(  # noqa: S603 - fixed sandbox preflight
            [*base, "BRIEF.md"], capture_output=True, text=True, env=env, check=False
        )
        if allowed.returncode != 0:
            why = (allowed.stderr or allowed.stdout).strip()[:300]
            raise RuntimeError(f"Codex confinement blocked the workspace itself: {why}")

        canary = os.path.abspath(__file__)
        denied = subprocess.run(  # noqa: S603 - fixed sandbox preflight
            [*base, canary], capture_output=True, text=True, env=env, check=False
        )
        if denied.returncode == 0:
            raise RuntimeError("Codex confinement preflight could read outside the workspace")

        with open(os.path.join(self.ws, "state", "confinement.json"), "w") as f:
            json.dump(
                {
                    "profile": _CODEX_PROFILE,
                    "workspace": os.path.realpath(self.ws),
                    "filesystem": "workspace + minimal OS runtime",
                    "network": "disabled",
                    "approval_escalation": "disabled",
                    "outside_read_probe": "blocked",
                },
                f,
                indent=2,
            )

    def agent_cmd(self, prompt: str) -> list[str]:
        cmd = [
            os.getenv("ARC_CODEX_BIN", "codex"),
            "exec",
            "--ignore-rules",
            "--strict-config",
            "--skip-git-repo-check",
            "--cd",
            self.ws,
            "--json",
            *self._permission_overrides(),
            "--disable",
            "apps",
            "--disable",
            "browser_use",
            "--disable",
            "computer_use",
            "--disable",
            "image_generation",
            "--disable",
            "plugins",
            # codex >= 0.144 ignores `--disable web_search` (deprecated
            # features.web_search key; web search is on by default) — the
            # top-level config key is the only spelling that actually
            # disables the server-side tool. Verified: the old flag alone
            # still fetched live web results.
            "-c",
            'web_search="disabled"',
        ]
        if self.model:
            cmd += ["-m", self.model]
        if self.reasoning_effort:
            cmd += ["-c", f"model_reasoning_effort={self.reasoning_effort}"]
        cmd.append(prompt)
        return cmd
