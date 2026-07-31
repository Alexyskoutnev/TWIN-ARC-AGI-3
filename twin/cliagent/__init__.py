"""twin.cliagent — external coding-agent CLIs as game-playing policies.

Registers ``claude-code`` and ``codex``: the agent is a real agentic CLI
(Claude Code headless / Codex exec) spawned in the run workspace, acting
through a file bridge instead of our function-calling loop. Same scoring,
artifacts, and audits as the API agents.

Layout:
  brief.py  — the mission prompt + the seeded submit.py bridge script
  policy.py — CliAgentPolicy (bridge loop) + the two registered CLIs
"""

from .policy import ClaudeCodePolicy, CodexPolicy  # noqa: F401 — import registers

__all__ = ["ClaudeCodePolicy", "CodexPolicy"]
