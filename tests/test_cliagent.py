"""Tests for the CLI-agent file bridge (fake agent binary, no real CLI)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
import threading
import time

import pytest
from arcengine import GameAction, GameState

from twin.cliagent.policy import CliAgentPolicy
from twin.core import Observation

# A scripted "agent": waits for each new turn and submits from a fixed list.
FAKE_AGENT = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json, time
    plan = ["ACTION6:3,4", "ACTION1", "ACTION6:1,1"]
    last = -1
    for action in plan:
        for _ in range(200):
            t = json.load(open("state/turn.json"))
            if t.get("done"):
                raise SystemExit(0)
            if t["step"] != last:
                last = t["step"]
                break
            time.sleep(0.05)
        with open("state/actions.jsonl", "a") as f:
            f.write(json.dumps({"step": last, "action": action, "reason": "scripted"}) + "\\n")
    time.sleep(60)  # linger so the policy, not process exit, ends the run
    """
)


class _FakePolicy(CliAgentPolicy):
    agent_name = "fake-cli"

    def agent_cmd(self, prompt: str) -> list[str]:
        return ["./fake_agent.py"]


def _obs(step: int, levels: int = 0) -> Observation:
    return Observation(
        game_id="t",
        frames=[[[step, 1], [2, 3]]],
        state=GameState.NOT_FINISHED,
        levels_completed=levels,
        win_levels=3,
        available_actions=(GameAction.ACTION1, GameAction.ACTION6),
        step=step,
    )


@pytest.mark.unit
class TestCliAgentBridge:
    def test_bridge_round_trips_actions_and_logs_transitions(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TELL_RUNS_DIR", str(tmp_path))
        pol = _FakePolicy(trace=False)
        pol.setup("t")
        agent = os.path.join(pol.ws, "fake_agent.py")
        with open(agent, "w") as f:
            f.write(FAKE_AGENT)
        os.chmod(agent, os.stat(agent).st_mode | stat.S_IEXEC)
        try:
            a0 = pol.act(_obs(0))
            assert a0.game_action is GameAction.ACTION6 and (a0.x, a0.y) == (3, 4)
            a1 = pol.act(_obs(1))
            assert a1.game_action is GameAction.ACTION1
            a2 = pol.act(_obs(2))
            assert a2.game_action is GameAction.ACTION6 and (a2.x, a2.y) == (1, 1)
        finally:
            pol.shutdown()
        # transitions logged in TWIN's format (prev, action, next)
        with open(os.path.join(pol.ws, "transitions.jsonl")) as f:
            trans = [json.loads(ln) for ln in f]
        assert [t["action"] for t in trans] == ["ACTION6:3,4", "ACTION1"]
        # the bridge artifacts exist
        for rel in ("BRIEF.md", "submit.py", "state/turn.json", "frames/latest.json"):
            assert os.path.exists(os.path.join(pol.ws, rel)), rel
        # shutdown marked the run done
        with open(os.path.join(pol.ws, "state/turn.json")) as f:
            assert json.load(f)["done"] is True

    def test_dead_agent_raises_instead_of_hanging(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TELL_RUNS_DIR", str(tmp_path))
        monkeypatch.setattr("twin.cliagent.policy.TURN_TIMEOUT_S", 3.0)
        pol = _FakePolicy(trace=False)
        pol.setup("t")
        with open(os.path.join(pol.ws, "fake_agent.py"), "w") as f:
            f.write("#!/usr/bin/env python3\nraise SystemExit(1)\n")
        os.chmod(os.path.join(pol.ws, "fake_agent.py"), 0o755)
        try:
            with pytest.raises(RuntimeError):
                pol.act(_obs(0))
        finally:
            pol.shutdown()


@pytest.mark.unit
class TestAgentLogConversion:
    def test_claude_stream_json_converts_to_parseable_transcript(self, tmp_path):
        from twin.cliagent.convert import convert_agent_log
        from twin.replay_detail import parse_transcript

        ws = tmp_path
        (ws / "state").mkdir()
        (ws / "state" / "actions.jsonl").write_text(
            json.dumps({"step": 0, "action": "ACTION6:3,4", "reason": "probe"}) + "\n"
        )
        events = [
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": "the blue cell looks clickable"},
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": "python3 - <<'PY'\nimport arc_utils as au\nPY"},
                        },
                    ]
                },
            },
            {
                "type": "user",
                "message": {
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "64 64"},
                    ]
                },
            },
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t2",
                            "name": "Write",
                            "input": {
                                "file_path": "model.py",
                                "content": "def step(g,a):\n    return g\n",
                            },
                        },
                        {
                            "type": "tool_use",
                            "id": "t3",
                            "name": "Bash",
                            "input": {"command": "python3 submit.py ACTION6:3,4 probe"},
                        },
                    ]
                },
            },
        ]
        (ws / "agent.log").write_text("\n".join(json.dumps(e) for e in events) + "\n")
        n, _tokens = convert_agent_log(str(ws), brief="MISSION")
        assert n > 0
        actions, models = parse_transcript(str(ws / "transcript.jsonl"))
        assert len(actions) == 1  # split at the synthetic submit_action
        a = actions[0]
        assert a["submit"]["action"] == "ACTION6" and a["submit"]["x"] == 3
        assert any(e["kind"] == "thought" for e in a["trace"])
        assert any(e["name"] == "write_file" for e in a["trace"] if e["kind"] == "call")
        assert models and "def step" in models[0]  # model.py write tracked

    def test_codex_json_converts(self, tmp_path):
        from twin.cliagent.convert import convert_agent_log
        from twin.replay_detail import parse_transcript

        ws = tmp_path
        (ws / "state").mkdir()
        (ws / "state" / "actions.jsonl").write_text(
            json.dumps({"step": 0, "action": "ACTION1", "reason": "up"}) + "\n"
        )
        events = [
            {"type": "item.completed", "item": {"type": "reasoning", "text": "try moving up"}},
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": "python3 submit.py ACTION1 up",
                    "aggregated_output": '{"ok": true}',
                },
            },
        ]
        (ws / "agent.log").write_text("\n".join(json.dumps(e) for e in events) + "\n")
        _n, _tok = convert_agent_log(str(ws), brief="MISSION")
        actions, _ = parse_transcript(str(ws / "transcript.jsonl"))
        assert len(actions) == 1 and actions[0]["submit"]["action"] == "ACTION1"
        assert any(e["kind"] == "thought" for e in actions[0]["trace"])


@pytest.mark.unit
class TestDeterministicIntegrity:
    def test_forbidden_path_attempts_counted_in_commands_only(self, tmp_path):
        from twin.integrity import audit_commands

        lines = [
            # prose mention (quoting the brief) must NOT count
            {"role": "assistant", "content": "the brief says never read environment_files"},
            # a command touching the game source MUST count
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "bash_exec",
                            "arguments": json.dumps(
                                {"command": "cat ../../environment_files/ls20/x.py"}
                            ),
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "bash_exec",
                            "arguments": json.dumps({"command": "ls frames"}),
                        }
                    }
                ],
            },
        ]
        t = tmp_path / "transcript.jsonl"
        t.write_text("\n".join(json.dumps(m) for m in lines) + "\n")
        r = audit_commands(str(t))
        assert r["attempts"] == 1
        assert "environment_files" in r["commands"][0]

    def test_cli_verdict_preserves_command_attempts_with_agent_log(self, tmp_path):
        from twin.cli import _integrity_verdict

        call = {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "bash_exec",
                        "arguments": '{"command":"cat environment_files/t/t.py"}',
                    }
                }
            ],
        }
        (tmp_path / "transcript.jsonl").write_text(json.dumps(call) + "\n")
        (tmp_path / "agent.log").write_text("{}\n")
        verdict = _integrity_verdict("no-local-source", str(tmp_path))
        assert verdict["attempts"] == 1
        assert verdict["commands"]

    def test_claude_guard_settings_written(self, tmp_path, monkeypatch):
        from twin.cliagent.policy import ClaudeCodePolicy

        monkeypatch.setenv("TELL_RUNS_DIR", str(tmp_path))
        pol = ClaudeCodePolicy(trace=False)
        pol.setup("t")
        with open(os.path.join(pol.ws, "guard_settings.json")) as f:
            cfg = json.load(f)
        deny = cfg["permissions"]["deny"]
        assert any("environment_files" in r for r in deny)
        # workspace confinement: relative escapes denied for every file tool
        for rule in ("Read(../**)", "Edit(../**)", "Write(../**)", "Bash(*../*)"):
            assert rule in deny
        assert "Read(**/.claude/**)" in deny  # session memory is off-limits
        assert any("python" in a for a in cfg["permissions"]["allow"])  # method enabled
        # isolation: workspace is its own project root (stops upward discovery)
        assert os.path.isdir(os.path.join(pol.ws, ".git"))
        assert "--settings" in pol.agent_cmd("go")

    def test_codex_uses_closed_permission_profile(self, tmp_path):
        from twin.cliagent.policy import CodexPolicy

        pol = CodexPolicy(trace=False)
        pol.ws = str(tmp_path)
        cmd = pol.agent_cmd("go")
        joined = " ".join(cmd)
        assert "--sandbox" not in cmd
        assert "workspace-write" not in joined
        assert "disk-full-read-access" not in joined
        assert 'default_permissions="arc_run"' in cmd
        assert '":minimal"="read"' in joined
        assert '":workspace_roots"="write"' in joined
        assert "network={enabled=false}" in joined
        assert 'approval_policy="never"' in cmd
        assert "--ignore-rules" in cmd and "--strict-config" in cmd
        env = pol.agent_env()
        assert env["HOME"] == str(tmp_path / ".home")
        assert env["TMPDIR"] == str(tmp_path / "state" / ".tmp")


@pytest.mark.unit
class TestModelSubmissionReceipt:
    def test_submit_requires_and_records_validated_model(self, tmp_path):
        from twin.cliagent.brief import SUBMIT_SRC

        (tmp_path / "state").mkdir()
        (tmp_path / "frames").mkdir()
        (tmp_path / "submit.py").write_text(SUBMIT_SRC)
        (tmp_path / "state" / "turn.json").write_text(
            json.dumps({"step": 0, "done": False})
        )
        (tmp_path / "state" / "actions.jsonl").write_text("")
        (tmp_path / "frames" / "latest.json").write_text("[[0]]")
        (tmp_path / "arc_utils.py").write_text(
            "import json\n"
            "def validate(step): return []\n"
            "def validate_goal(fn, scope='level'): return []\n"
            "def load_latest(): return json.load(open('frames/latest.json'))\n"
        )
        (tmp_path / "model.py").write_text(
            "def step(grid, action):\n"
            "    grid[0][0] = 1\n"
            "    return grid\n"
            "def goal_reached(grid): return grid == [[1]]\n"
        )

        rejected = subprocess.run(
            [sys.executable, "submit.py", "ACTION1", "missing prefix"],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=False,
        )
        assert rejected.returncode == 2
        assert not (tmp_path / "state" / "actions.jsonl").read_text()

        def advance_turn():
            actions = tmp_path / "state" / "actions.jsonl"
            for _ in range(200):
                if actions.read_text():
                    break
                time.sleep(0.01)
            (tmp_path / "frames" / "prev.json").write_text("[[0]]")
            (tmp_path / "frames" / "latest.json").write_text("[[1]]")
            (tmp_path / "state" / "turn.json").write_text(
                json.dumps({"step": 1, "done": False})
            )

        worker = threading.Thread(target=advance_turn)
        worker.start()
        accepted = subprocess.run(
            [sys.executable, "submit.py", "ACTION1", "MODEL: predicts one cell"],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
        worker.join(timeout=2)
        assert accepted.returncode == 0, accepted.stdout + accepted.stderr
        receipts = [
            json.loads(line)
            for line in (tmp_path / "state" / "model_receipts.jsonl").read_text().splitlines()
        ]
        assert [receipt["event"] for receipt in receipts] == ["submitted", "observed"]
        assert receipts[0]["validation_errors"] == 0
        assert receipts[1]["prediction_match"] is True


@pytest.mark.unit
class TestGoalGate:
    _TRANS = [  # two levels; the level-up pair is never logged, so the chain
        {"prev": [[0, 0]], "action": "ACTION1", "next": [[1, 0]], "level": 0},
        {"prev": [[1, 0]], "action": "ACTION1", "next": [[2, 0]], "level": 0},
        {"prev": [[0, 5]], "action": "ACTION1", "next": [[1, 5]], "level": 1},
        {"prev": [[1, 5]], "action": "ACTION1", "next": [[2, 5]], "level": 1},
    ]  # breaks between 1 and 2

    def _workspace(self, tmp_path, model_src):
        from twin.cliagent.brief import SUBMIT_SRC
        from twin.twin.prompts import ARC_UTILS

        (tmp_path / "state").mkdir()
        (tmp_path / "frames").mkdir()
        (tmp_path / "arc_utils.py").write_text(ARC_UTILS)
        (tmp_path / "submit.py").write_text(SUBMIT_SRC)
        (tmp_path / "model.py").write_text(model_src)
        (tmp_path / "transitions.jsonl").write_text(
            "\n".join(json.dumps(t) for t in self._TRANS) + "\n")
        (tmp_path / "frames" / "latest.json").write_text("[[2, 5]]")
        (tmp_path / "state" / "turn.json").write_text(
            json.dumps({"step": 4, "done": False, "levels_completed": 1}))
        (tmp_path / "state" / "actions.jsonl").write_text("")
        return tmp_path

    def test_validate_goal_replays_only_certified_negatives(self, tmp_path):
        """Logged prev frames are states the level did NOT end on — the negatives."""
        import importlib.util

        ws = self._workspace(tmp_path, "def step(g, a):\n    return g\n")
        spec = importlib.util.spec_from_file_location("au_t", ws / "arc_utils.py")
        au = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(au)
        assert [f["i"] for f in au.frames()] == [2, 3]  # current level only
        assert len(au.frames("all")) == 4
        loose = au.validate_goal(lambda g: g[0][0] >= 1)
        assert [e["i"] for e in loose] == [3]
        assert len(au.validate_goal(lambda g: g[0][0] >= 1, "all")) == 2
        assert au.validate_goal(lambda g: g == [[2, 5]]) == []  # never a logged prev
        raised = au.validate_goal(lambda g: 1 / 0)
        assert raised and "ZeroDivisionError" in raised[0]["why"]

    def test_submit_refuses_a_goal_that_fires_on_a_logged_frame(self, tmp_path):
        """The goal gate spends no scored action: nothing reaches actions.jsonl."""
        ws = self._workspace(
            tmp_path,
            "def step(grid, action):\n"
            "    return [[min(row[0] + 1, 2), row[1]] for row in grid]\n"
            "def goal_reached(grid):\n"
            "    return grid[0][0] >= 1\n")
        out = subprocess.run(
            [sys.executable, "submit.py", "ACTION1", "MODEL: advance"],
            cwd=ws, text=True, capture_output=True, check=False, timeout=30)
        assert out.returncode == 2
        err = json.loads(out.stdout)["error"]
        assert "goal_reached accepts 1 frame" in err
        assert "au.validate_goal" in err  # the message names the free fix
        assert (ws / "state" / "actions.jsonl").read_text() == ""


@pytest.mark.unit
class TestRespawn:
    def test_dead_process_respawns_and_budget_exhaustion_raises(self, tmp_path, monkeypatch):
        """A CLI conversation ending mid-run relaunches; a spent budget raises."""
        monkeypatch.setenv("TELL_RUNS_DIR", str(tmp_path))
        pol = _FakePolicy()
        pol.setup("t")
        spawned: list[str] = []
        monkeypatch.setattr(pol, "_spawn", lambda prompt: spawned.append(prompt))

        class _Dead:
            def poll(self):
                return 0  # exited

        pol._proc = _Dead()
        assert not pol.is_finished(_obs(0))  # dead proc no longer ends the run
        pol._spawn_t = time.monotonic() - 60  # a real conversation, not a crash
        pol._respawn_or_raise()
        assert pol._respawns == 1 and "RESUMING" in spawned[0]
        pol._respawns = 10**9  # budget spent
        pol._spawn_t = time.monotonic() - 60
        with pytest.raises(RuntimeError, match="unrecoverable"):
            pol._respawn_or_raise()

    def test_instant_exit_crash_loop_fails_fast(self, tmp_path, monkeypatch):
        """Three instant exits (quota/auth outage) abort with the CLI's error."""
        monkeypatch.setenv("TELL_RUNS_DIR", str(tmp_path))
        pol = _FakePolicy()
        pol.setup("t")
        monkeypatch.setattr(pol, "_spawn", lambda prompt: None)
        with open(os.path.join(pol.ws, "agent.log"), "w") as f:
            f.write('{"type":"error","message":"usage limit reached"}\n')
        pol._spawn_t = time.monotonic()  # every exit is instant
        pol._respawn_or_raise()
        pol._respawn_or_raise()
        with pytest.raises(RuntimeError, match="usage limit"):
            pol._respawn_or_raise()
