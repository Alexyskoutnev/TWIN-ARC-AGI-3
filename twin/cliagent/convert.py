"""Convert a CLI agent's own log into twin's transcript.jsonl schema.

Claude Code (--output-format stream-json) and Codex (--json) emit their full
inner traces — thinking, tool calls, results — in their own event formats.
This module rewrites them into the transcript schema replay_detail parses, so
CLI-agent runs get the same replay.html (inner traces, "what it wrote",
action splitting) as the API agents.

Action boundaries: CLI agents submit via ``python3 submit.py ACTION…`` bash
calls; each such call is paired with the corresponding state/actions.jsonl
entry and re-emitted as a synthetic ``submit_action`` tool call — the marker
parse_transcript splits actions on.
"""

from __future__ import annotations

import json
import os
from typing import Any

# CLI tool names -> our schema (argument keys included).
_TOOL_MAP = {
    "Bash": ("bash_exec", {"command": "command"}),
    "Write": ("write_file", {"file_path": "path", "content": "content"}),
    "Edit": ("edit_file", {"file_path": "path", "old_string": "old_str", "new_string": "new_str"}),
}


def convert_agent_log(ws: str, brief: str, model: str = "cli-agent") -> tuple[int, int]:
    """Build <ws>/transcript.jsonl from <ws>/agent.log (+ actions.jsonl).

    Args:
        ws: The run workspace.
        brief: The mission prompt (recorded as the run_config system).
        model: Display label recorded in the run_config event.

    Returns:
        (lines written, total tokens harvested from the CLI's usage events) —
        (0, 0) if there was no agent log.
    """
    log_path = os.path.join(ws, "agent.log")
    if not os.path.exists(log_path):
        return 0, 0
    turn_sum, cum_max = 0, 0
    actions = _read_actions(ws)
    lines: list[dict] = [
        {
            "role": "_event",
            "event": "run_config",
            "model": "cli-agent",
            "system": brief,
            "tools": ["cli bridge: submit.py + the agent CLI's own tools"],
        }
    ]
    with open(log_path, errors="ignore") as f:
        for raw in f:
            raw = raw.strip()
            if not raw.startswith("{"):
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            lines.extend(_convert_event(event, actions))
            per_turn, cumulative = _harvest_tokens(event)
            turn_sum += per_turn
            cum_max = max(cum_max, cumulative)
    # Anthropic reports PER-TURN usage on each assistant message (sum them);
    # some CLIs emit a single cumulative usage event (take the max). The run
    # total is whichever is larger — never the last turn alone.
    tokens = max(turn_sum, cum_max)
    lines.extend(_synthetic_submit(a) for a in actions)  # unmatched leftovers
    lines.append({"role": "_event", "event": "token_usage", "total_tokens": tokens})
    with open(os.path.join(ws, "transcript.jsonl"), "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    return len(lines), tokens


def _sum_tokens(usage: dict) -> int:
    return sum(int(v) for k, v in usage.items()
              if k.endswith("_tokens") and isinstance(v, int | float))


def _harvest_tokens(event: dict) -> tuple[int, int]:
    """(per_turn, cumulative) token counts from one CLI event.

    Anthropic (Claude Code) puts PER-TURN usage on every ``assistant`` message
    — these must be SUMMED, not maxed (the lone ``result`` event's top-level
    usage is only the final turn, ~1/50th of the run). Other CLIs may emit a
    single cumulative usage event; those are returned as ``cumulative``.
    """
    msg = event.get("message") or {}
    if event.get("type") == "assistant" and isinstance(msg.get("usage"), dict):
        return _sum_tokens(msg["usage"]), 0
    usage = event.get("usage")
    if isinstance(usage, dict):
        return 0, _sum_tokens(usage)
    return 0, 0


def _read_actions(ws: str) -> list[dict]:
    """The submitted-actions queue (consumed as submit.py calls are seen)."""
    path = os.path.join(ws, "state", "actions.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _synthetic_submit(entry: dict) -> dict:
    """An actions.jsonl entry as a submit_action tool call (action boundary)."""
    action = str(entry.get("action", ""))
    args: dict[str, Any] = {"action": action.split(":")[0], "reason": entry.get("reason", "")}
    if action.startswith("ACTION6:"):
        try:
            x, y = action.split(":", 1)[1].split(",")
            args.update({"x": int(x), "y": int(y)})
        except ValueError:
            pass
    return {
        "role": "assistant",
        "tool_calls": [{"function": {"name": "submit_action", "arguments": json.dumps(args)}}],
    }


def _convert_event(event: dict, actions: list[dict]) -> list[dict]:
    """One CLI log event -> zero or more transcript lines."""
    if event.get("type") in ("assistant", "user") and isinstance(event.get("message"), dict):
        return _convert_claude(event, actions)
    item = event.get("item") or event.get("msg")
    if isinstance(item, dict):
        return _convert_codex(item, actions)
    return []


def _convert_claude(event: dict, actions: list[dict]) -> list[dict]:
    """Claude Code stream-json: assistant content blocks / user tool results."""
    out: list[dict] = []
    for block in event["message"].get("content") or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind in ("text", "thinking"):
            text = block.get("text") or block.get("thinking") or ""
            if text.strip():
                out.append({"role": "assistant", "content": text})
        elif kind == "tool_use":
            out.extend(_tool_use_lines(block, actions))
        elif kind == "tool_result":
            out.append({"role": "tool", "content": _result_text(block)})
    return out


def _tool_use_lines(block: dict, actions: list[dict]) -> list[dict]:
    """A CLI tool call, plus a synthetic submit_action when it ran submit.py."""
    name = str(block.get("name", ""))
    inp = block.get("input") or {}
    mapped, keymap = _TOOL_MAP.get(name, (name, {}))
    args = {ours: inp.get(theirs) for theirs, ours in keymap.items()} if keymap else dict(inp)
    lines = [
        {
            "role": "assistant",
            "tool_calls": [{"function": {"name": mapped, "arguments": json.dumps(args)}}],
        }
    ]
    if "submit.py" in str(inp.get("command", "")) and actions:
        lines.append(_synthetic_submit(actions.pop(0)))
    return lines


def _result_text(block: dict) -> str:
    """Flatten a Claude tool_result content block to text."""
    c = block.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(str(b.get("text", "")) for b in c if isinstance(b, dict))
    return ""


def _convert_codex(item: dict, actions: list[dict]) -> list[dict]:
    """Codex --json items: agent messages, reasoning, command executions."""
    kind = item.get("type")
    if kind in ("agent_message", "reasoning"):
        text = str(item.get("text") or item.get("message") or "")
        return [{"role": "assistant", "content": text}] if text.strip() else []
    if kind == "command_execution":
        if item.get("status") == "in_progress":  # started+completed both logged; keep one
            return []
        cmd = str(item.get("command", ""))
        lines: list[dict] = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "bash_exec", "arguments": json.dumps({"command": cmd})}}
                ],
            },
            {"role": "tool", "content": str(item.get("aggregated_output", ""))[:2000]},
        ]
        if "submit.py" in cmd and actions:
            lines.append(_synthetic_submit(actions.pop(0)))
        return lines
    return []
