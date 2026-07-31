"""Per-action forensic reconstruction of a run from its transcript + transitions.

The transcript.jsonl captures everything (every write_file with full model.py
content, every bash_exec incl. au.validate/au.plan, every submit_action, all
reasoning), so we can replay how the LLM's world model evolved step by step —
no re-run needed.

Produces, under <run>/replay/:
  models/vNN.py + vNN.diff   every model.py version written, with diff from the previous
  action_NN/                 per game action: action/reasoning/bash txt, prev.png + next.png
                             (state before/after), model.py (twin at that action) + model.diff
  ../replay.html             one-page timeline: prev->after frames, twin diff, validate/plan
                             badges, reasoning — per action

Built automatically at the end of every agentic run; rebuild any older run with
``twin replay-detail [RUN_DIR]`` (default: latest run with a transcript).
"""

from __future__ import annotations

import difflib
import glob
import html
import json
import os
import re
import sys
from typing import Any

from .render import to_image  # official 16-color palette (matches trajectory.gif)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_text(path: str, text: str) -> None:
    """Write ``text`` to ``path`` atomically (live pages are re-read every 15s)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Transcript parsing — transcript.jsonl -> (actions, model versions)
# ---------------------------------------------------------------------------


def _fresh_action() -> dict:
    """One record per real game action.

    parse_transcript's output unit — consumed by tests and
    paper/gen_trace_analysis.py, so the keys are contract.
    """
    return {
        "reasoning": [],
        "bash": [],
        "trace": [],  # ordered inner story: thoughts, tool calls, tool results
        "validated": False,
        "planned": False,
        "model_writes": 0,
        "submit": None,
        "model_at": None,
        "plan_pos": None,
    }


def _plan_step_args(action_str: str) -> dict:
    """'ACTION6:x,y' (plan-executor event form) -> submit_action-style args."""
    args: dict[str, str | int] = {"action": action_str.split(":")[0]}
    if action_str.startswith("ACTION6:"):
        try:
            x, y = action_str.split(":", 1)[1].split(",")
            args.update({"x": int(x), "y": int(y)})
        except ValueError:
            pass
    return args


def _heredoc_model(cmd: str) -> str | None:
    """Extract model.py content from a `... > model.py <<'MARK' ... MARK` command.

    Agents often rewrite the twin this way instead of via write_file — the
    heredoc body in the logged command IS the new model version.
    """
    m = re.search(r">\s*model\.py\s+<<\s*'?([A-Za-z_][A-Za-z0-9_]*)'?\s*\n", cmd)
    if not m:
        return None
    marker, rest = m.group(1), cmd[m.end() :]
    end = re.search(rf"^{re.escape(marker)}\s*$", rest, re.M)
    return rest[: end.start()].rstrip("\n") if end else None


def _close_plan_step(cur: dict, m: dict, cur_model: str | None) -> dict:
    """Finalize ``cur`` as one real game action executed by the plan executor."""
    cur.update(
        {
            "submit": _plan_step_args(str(m.get("action", ""))),
            "planned": True,
            "model_at": cur_model,
            "plan_pos": f"{m.get('i')}/{m.get('n')}",
        }
    )
    return cur


def _apply_bash(cur: dict, cmd: str, cur_model: str | None, models: list[str]) -> str | None:
    """Record a bash_exec call on ``cur``; heredoc model.py rewrites count as writes.

    Returns:
        The (possibly updated) current model.py content.
    """
    cur["bash"].append(cmd)
    mdl = _heredoc_model(cmd)
    if mdl is not None:
        cur_model = mdl
        models.append(mdl)
        cur["model_writes"] += 1
    if "validate" in cmd:
        cur["validated"] = True
    if ".plan(" in cmd or "au.plan" in cmd:
        cur["planned"] = True
    return cur_model


def _bash_summary(cmd: str) -> str:
    """Readable one-liner for a shell command: unwrap the `zsh -lc "…"` wrapper and
    any python heredoc so the au.* calls show through instead of shell plumbing."""
    c = cmd.strip()
    m = re.match(r'^\S*(?:zsh|bash|sh)\s+-l?c\s+"(.*)"\s*$', c, re.S)
    if m:
        c = m.group(1).strip()
    body = None
    hd = re.search(r"<<'?(\w+)'?\n(.*?)\n\1\b", c, re.S)  # python heredoc body
    if hd:
        body = hd.group(2)
    else:
        pc = re.search(r'python3?\s+-c\s+["\'](.*)["\']\s*$', c, re.S)
        if pc:
            body = pc.group(1)
    if body is not None:
        lines = [ln.strip() for ln in body.strip().splitlines() if ln.strip()]
        return "python » " + " · ".join(lines)[:220]
    return " ".join(c.split())[:160]


def _result_summary(content: str) -> str:
    """Compact a tool result: a submit.py / turn JSON becomes a one-line status
    (so the huge changes(x,y,old,new) array is not dumped); other text is headed."""
    s = str(content).strip()
    if s.startswith("{"):
        try:
            d = json.loads(s)
        except Exception:
            d = None
        if isinstance(d, dict) and ("turn" in d or "changed_cells" in d or "ok" in d):
            t = d.get("turn") or {}
            parts: list[str] = []
            if "ok" in d:
                parts.append("ok" if d["ok"] else "REJECTED")
            if d.get("error"):
                parts.append("error: " + " ".join(str(d["error"]).split())[:90])
            if "changed_cells" in d:
                parts.append(f"+{d['changed_cells']} cells")
            if t.get("levels_completed") is not None:
                parts.append(f"L{t['levels_completed']}/{t.get('win_levels', '?')}")
            if t.get("step") is not None:
                parts.append(f"step {t['step']}")
            if t.get("state"):
                parts.append(str(t["state"]))
            return "  ·  ".join(parts)
    return " ".join(s.split())[:300]


def _call_detail(name: str, args: dict) -> str:
    """One-line human summary of a tool call's arguments."""
    if name == "bash_exec":
        return _bash_summary(str(args.get("command", "")))
    if name in ("write_file", "edit_file"):
        return str(args.get("path", "?"))
    if name in ("submit_action", "submit_plan"):
        return str(args.get("action") or args.get("actions") or "")[:100]
    return ""


def _attach_result(cur: dict, content: str) -> None:
    """Attach a tool-result message to its (last unresolved) call in the trace."""
    for e in reversed(cur["trace"]):
        if e.get("kind") == "call" and e.get("result") is None:
            e["result"] = _result_summary(content)
            return


def _apply_tool_calls(
    m: dict, cur: dict, cur_model: str | None, actions: list[dict], models: list[str]
) -> tuple[dict, str | None]:
    """Fold one assistant message's tool calls into the action being built.

    Appends to ``actions``/``models`` in place.

    Returns:
        The (possibly fresh) current action record and current model.py content.
    """
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = fn.get("name")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:  # noqa: BLE001 — malformed args: treat as empty
            args = {}
        entry: dict[str, Any] = {
            "kind": "call",
            "name": str(name),
            "detail": _call_detail(str(name), args),
            "result": None,
        }
        # Keep what the LLM actually wrote — a write's content is the point.
        if name == "write_file":
            entry["body"] = str(args.get("content", ""))
        elif name == "edit_file":
            entry["body"] = (
                f"--- old_str\n{args.get('old_str', '')}\n+++ new_str\n{args.get('new_str', '')}"
            )
        cur["trace"].append(entry)
        if name == "write_file" and "model.py" in str(args.get("path", "")):
            cur_model = str(args.get("content", ""))
            models.append(cur_model)
            cur["model_writes"] += 1
        elif name == "edit_file" and "model.py" in str(args.get("path", "")):
            old = str(args.get("old_str", ""))
            if cur_model is not None and old and cur_model.count(old) == 1:
                cur_model = cur_model.replace(old, str(args.get("new_str", "")), 1)
                models.append(cur_model)
                cur["model_writes"] += 1
        elif name == "bash_exec":
            cur_model = _apply_bash(cur, str(args.get("command", "")), cur_model, models)
        elif name == "submit_action":
            cur["submit"] = args
            cur["model_at"] = cur_model
            actions.append(cur)
            cur = _fresh_action()
    return cur, cur_model


def parse_transcript(path: str) -> tuple[list[dict], list[str]]:
    """Walk the transcript, splitting it into game actions.

    A new action closes at each submit_action or plan_step event (submit_plan
    executes several real actions per LLM turn).

    Args:
        path: Path to a transcript.jsonl file.

    Returns:
        (actions, models): one dict per game action (keys as in _fresh_action)
        and every model.py version written, in order.
    """
    actions: list[dict] = []
    models: list[str] = []
    cur = _fresh_action()
    cur_model: str | None = None
    with open(path) as fh:
        for line in fh:
            m = json.loads(line)
            if m.get("role") == "_event" and m.get("event") == "plan_step":
                actions.append(_close_plan_step(cur, m, cur_model))
                cur = _fresh_action()
            elif m.get("role") == "assistant":
                if m.get("content"):
                    cur["reasoning"].append(m["content"])
                    cur["trace"].append({"kind": "thought", "text": str(m["content"])})
                cur, cur_model = _apply_tool_calls(m, cur, cur_model, actions, models)
            elif m.get("role") == "tool" and isinstance(m.get("content"), str):
                _attach_result(cur, m["content"])
    return actions, models


# ---------------------------------------------------------------------------
# Rendering — page chrome (CSS/JS) and HTML fragment builders
# ---------------------------------------------------------------------------

# Two-pane debugger chrome: dark action-list sidebar (left), light detail pane
# (right). One accent color; system-ui; no external resources (file:// page).
_CSS = """<style>
:root{
  --acc:#2f6fed;--ink:#1b2330;--mut:#66707f;--line:#e4e7ec;--card:#fff;--bg:#f6f7f9;
  --ok:#2da44e;--warn:#d97708;
  --sb-bg:#12151d;--sb-line:#242a38;--sb-ink:#c9d0dc;--sb-mut:#7d8698;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;font:13px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
  color:var(--ink);background:var(--bg)}
a{color:var(--acc);text-decoration:none}
a:hover{text-decoration:underline}
.app{display:flex;height:100vh;overflow:hidden}
/* ---- sidebar ---- */
.side{width:300px;min-width:300px;background:var(--sb-bg);color:var(--sb-ink);
  display:flex;flex-direction:column}
.side-head{padding:14px 16px 12px;border-bottom:1px solid var(--sb-line)}
.side-title{display:flex;align-items:center;justify-content:space-between;
  font-size:14px;font-weight:600;color:#fff}
.side-sub{font-size:11px;color:var(--sb-mut);margin-top:2px}
.live{display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:700;
  letter-spacing:.08em;color:#4ade80}
.live i{width:6px;height:6px;border-radius:50%;background:#4ade80;
  animation:pulse 1.6s ease-in-out infinite}
@keyframes pulse{50%{opacity:.2}}
.side-list{flex:1;overflow-y:auto;padding:6px 8px 14px}
.sgrp{font-size:10px;font-weight:600;letter-spacing:.09em;text-transform:uppercase;
  color:var(--sb-mut);margin:12px 8px 4px}
.srow{display:flex;align-items:center;gap:8px;padding:5px 8px;border-radius:6px;
  color:var(--sb-ink);text-decoration:none;border-left:2px solid transparent}
.srow:hover{background:#1a1f2b;text-decoration:none}
.srow.on{background:#202839;border-left-color:var(--acc);color:#fff}
.sn{font:10.5px var(--mono);color:var(--sb-mut);width:20px;text-align:right;flex:none}
.sl{flex:1;font:11.5px var(--mono);white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis}
.slt{flex:1;font-size:12px;font-weight:600}
.schip{font-size:10px;color:var(--sb-mut)}
.sd{display:flex;gap:4px;flex:none}
.dot{width:6px;height:6px;border-radius:50%;background:#2c3344}
.dot.v.on{background:var(--ok)}
.dot.p.on{background:var(--acc)}
.dot.e.on{background:var(--warn)}
.side-foot{padding:9px 16px;border-top:1px solid var(--sb-line);
  font-size:10.5px;color:var(--sb-mut)}
button.navbtn{font:11px var(--mono);background:#222937;border:1px solid #333c4f;
color:#c8d0dd;border-radius:4px;padding:1px 7px;cursor:pointer}
button.navbtn:hover{background:#2c3546}
kbd{font:10px var(--mono);background:#222937;border:1px solid #333c4f;
  border-radius:4px;padding:1px 5px;color:#aab3c2}
/* ---- main pane ---- */
.main{flex:1;overflow-y:auto}
.panel{display:none;padding:22px 30px 44px;max-width:1140px}
.panel.sel{display:block}
.panel:target{display:block}
.main:has(.panel:target) .panel.sel:not(:target){display:none}
.ph{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:2px 0 6px}
.ph h2{font-size:17px;font-weight:650;margin:0}
.acode{font:12.5px var(--mono);background:#e9eef8;color:#274b9f;
  border:1px solid #d4dff3;border-radius:6px;padding:2px 8px}
.chip{font-size:11px;color:var(--mut);background:#eceef2;border-radius:999px;
  padding:2px 9px}
.badges{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin:6px 0 2px}
.badge{font-size:11px;padding:2px 9px;border-radius:999px;
  border:1px solid var(--line);background:#f2f4f7;color:#98a2b3}
.badge.y{background:#e8f6ec;border-color:#c4e6cd;color:#1a7f37}
.arts{margin-left:auto;font-size:11px;color:var(--mut)}
.arts a{font-family:var(--mono)}
.meta{color:var(--mut);font-size:12px;margin:6px 0}
.meta b{color:var(--ink);font-weight:600}
.livechip{font-size:10px;font-weight:700;letter-spacing:.06em;color:#1a7f37;
  background:#e8f6ec;border:1px solid #c4e6cd;border-radius:999px;padding:1px 7px}
.lvlup{background:#e9f7ee;border:1px solid #c4e6cd;color:#1a7f37;border-radius:8px;
  padding:8px 14px;margin:0 0 14px;font-size:12px}
/* ---- cards ---- */
.sec{background:var(--card);border:1px solid var(--line);border-radius:10px;
  margin:14px 0;overflow:hidden}
.sec-h{display:flex;align-items:baseline;gap:8px;padding:9px 14px;
  border-bottom:1px solid #eef1f4;font-size:12px;font-weight:600;color:#404a59}
.sec-h .mut{font-weight:400;color:var(--mut)}
details.sec>summary{padding:9px 14px;font-size:12px;font-weight:600;color:#404a59;
  cursor:pointer}
details.sec[open]>summary{border-bottom:1px solid #eef1f4}
.sys{margin:0;padding:12px 14px;white-space:pre-wrap;font:11px/1.6 var(--mono);
  color:#404a59;max-height:50vh;overflow:auto}
.empty{padding:10px 14px;color:var(--mut);font-size:12px}
/* frames */
.frames{display:flex;gap:18px;align-items:center;padding:16px;flex-wrap:wrap}
.frames figure{margin:0}
.frames figcaption{font-size:10px;font-weight:600;letter-spacing:.07em;
  text-transform:uppercase;color:var(--mut);margin-bottom:6px}
.imgwrap{position:relative;display:inline-block;line-height:0}
.frames img{display:block;image-rendering:pixelated;width:340px;max-width:100%;
  border:1px solid var(--line);border-radius:6px}
.click{position:absolute;width:16px;height:16px;margin:-8px 0 0 -8px;
  border:2.5px solid var(--acc);border-radius:50%;pointer-events:none;
  box-shadow:0 0 0 2px #fff,inset 0 0 0 1.5px #fff}
.farrow{color:#b3bac6;font-size:20px}
/* diff */
.pm{font:11px var(--mono);font-weight:400}
.pm .add{color:#1a7f37}
.pm .del{color:#c0392b}
.diff{max-height:340px;overflow:auto;background:#fbfcfe;padding:6px 0}
.dl{font:11px/1.55 var(--mono);white-space:pre;padding:0 12px}
.da{background:#e9f7ee}
.dd{background:#fdecec}
.dh{background:#eef2f8;color:#5b6472}
.dm{color:#98a2b3}
/* trace */
.trace{padding:10px 14px;max-height:52vh;overflow:auto}
.th{font-style:italic;color:#3c4a66;background:#f4f7fd;border-left:3px solid #c9d8f4;
  border-radius:0 6px 6px 0;padding:6px 10px;margin:8px 0;white-space:pre-wrap}
.tc{font:11px/1.6 var(--mono);margin:7px 0 0;color:#333c4b}
.tc b{color:#274b9f}
.tr{font:11px/1.5 var(--mono);color:#8a93a3;white-space:pre-wrap;margin:1px 0 0 14px}
details.wrote{margin:2px 0 4px 14px}
details.wrote>summary{cursor:pointer;font:11px var(--mono);color:#4a7dff}
details.wrote>pre{font:11px/1.55 var(--mono);background:#f6f7f9;border:1px solid #e5e8ee;
border-radius:6px;padding:8px 10px;max-height:320px;overflow:auto;white-space:pre-wrap;margin:4px 0}
.why{padding:10px 14px;color:#404a59;font-size:12.5px;white-space:pre-wrap}
/* overview */
.board{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;
  padding:12px 18px;min-width:118px}
.tile b{display:block;font-size:22px;font-weight:650;color:var(--ink)}
.tile span{font-size:11px;color:var(--mut)}
table.sb{border-collapse:collapse;min-width:380px}
.sb th{font-size:10px;font-weight:600;letter-spacing:.07em;text-transform:uppercase;
  color:var(--mut);text-align:left;padding:7px 16px;border-bottom:1px solid #eef1f4}
.sb td{font-size:12px;padding:6px 16px;border-bottom:1px solid #f2f4f7;
  font-variant-numeric:tabular-nums}
.sb tr:last-child td{border-bottom:0}
</style>"""

# Selection logic: location.hash (#a12) is the source of truth so LIVE
# auto-refresh restores the selection; with no hash a live page follows the
# latest action. Arrow keys step through the sidebar order.
_PAGE_JS = """
(function () {
  "use strict";
  var IDS = __IDS__;
  var LIVE = __LIVE__;
  function show(id) {
    if (IDS.indexOf(id) < 0) id = "overview";
    var ps = document.querySelectorAll(".panel");
    for (var i = 0; i < ps.length; i++) ps[i].classList.toggle("sel", ps[i].id === id);
    var rs = document.querySelectorAll(".srow");
    for (var j = 0; j < rs.length; j++)
      rs[j].classList.toggle("on", rs[j].getAttribute("href") === "#" + id);
    var on = document.querySelector(".srow.on");
    if (on) on.scrollIntoView({ block: "nearest" });
    var main = document.querySelector(".main");
    if (main) main.scrollTop = 0;
  }
  function current() {
    var p = document.querySelector(".panel.sel");
    return p ? p.id : "overview";
  }
  function step(dir) {
    var i = IDS.indexOf(current());
    if (i < 0) i = 0;
    i += dir;
    if (i < 0 || i >= IDS.length) return;
    location.hash = "#" + IDS[i];
  }
  window.addEventListener("hashchange", function () {
    show(location.hash.slice(1) || "overview");
  });
  document.addEventListener("keydown", function (e) {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    step(e.key === "ArrowRight" ? 1 : -1);
  });
  var bp = document.getElementById("nav-prev");
  var bn = document.getElementById("nav-next");
  if (bp) bp.addEventListener("click", function () { step(-1); });
  if (bn) bn.addEventListener("click", function () { step(1); });
  var h = location.hash.slice(1);
  if (h && IDS.indexOf(h) >= 0) show(h);
  else if (LIVE && IDS.length > 1) show(IDS[IDS.length - 1]);
  else show("overview");
})();
"""

_LEVEL_BANNER = (
    '<div class="lvlup"><b>Level complete</b> — the game auto-advanced to the next '
    "level's start frame before this action (standard ARC-AGI-3 behavior; this "
    "boundary is deliberately NOT logged as a dynamics transition).</div>"
)


def _diff(a: str | None, b: str | None) -> str:
    return "".join(
        difflib.unified_diff(
            (a or "").splitlines(keepends=True), (b or "").splitlines(keepends=True), "prev", "curr"
        )
    )


def _diff_html(d: str) -> str:
    """Unified-diff text -> colorized HTML lines (green adds, red removes)."""
    classes = (("+++", "dm"), ("---", "dm"), ("+", "da"), ("-", "dd"), ("@@", "dh"))
    out = []
    for ln in d.splitlines():
        c = next((cls for pfx, cls in classes if ln.startswith(pfx)), "dc")
        out.append(f'<div class="dl {c}">{html.escape(ln, quote=False) or " "}</div>')
    return "".join(out)


def _diff_sec(d: str) -> str:
    """The twin-diff section card: +N/−N tally header over a scrollable body."""
    lines = d.splitlines()
    if not lines:
        return (
            '<div class="sec"><div class="sec-h">Twin diff '
            '<span class="mut">vs previous action</span></div>'
            '<div class="empty">no world-model change this action</div></div>'
        )
    adds = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    dels = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
    return (
        '<div class="sec"><div class="sec-h">Twin diff '
        '<span class="mut">vs previous action</span>'
        f'<span class="pm"><span class="add">+{adds}</span> '
        f'<span class="del">−{dels}</span></span></div>'
        f'<div class="diff">{_diff_html(d)}</div></div>'
    )


def _badge(ok: bool, lbl: str) -> str:
    return f'<span class="badge {"y" if ok else "n"}">{lbl}</span>'


def _action_label(a: dict) -> str:
    sub = a.get("submit") or {}
    act = sub.get("action", "?")
    if act == "ACTION6":
        act = f"ACTION6:{sub.get('x', '?')},{sub.get('y', '?')}"
    return act


def _frame_pngs(adir: str, trans: list[dict], i: int | None) -> tuple[str, str] | None:
    """Render the before/after frames of transition i into adir.

    Returns:
        The html-relative (prev, next) paths, or None when unavailable.
    """
    if i is None or i >= len(trans):
        return None
    prev_p, next_p = os.path.join(adir, "prev.png"), os.path.join(adir, "next.png")
    try:
        # Idempotent: transcript indices are stable (append-only), so existing
        # frames stay valid — skipping them keeps per-step live rebuilds cheap.
        if not (os.path.exists(prev_p) and os.path.exists(next_p)):
            to_image(trans[i]["prev"], scale=4).save(prev_p)
            to_image(trans[i]["next"], scale=4).save(next_p)
    except Exception:  # noqa: BLE001 — a bad frame must not sink the page
        return None
    rel = os.path.basename(os.path.dirname(adir)) + "/" + os.path.basename(adir)
    return f"{rel}/prev.png", f"{rel}/next.png"


def _write_action_artifacts(
    adir: str, act: str, a: dict, model: str | None, diff_text: str
) -> None:
    """Plain-text/py artifacts per action — greppable without the HTML page."""
    _write_text(os.path.join(adir, "model.py"), model or "")
    _write_text(os.path.join(adir, "model.diff"), diff_text)
    _write_text(os.path.join(adir, "action.txt"), act)
    _write_text(os.path.join(adir, "reasoning.txt"), "\n---\n".join(a["reasoning"]))
    _write_text(os.path.join(adir, "bash.txt"), "\n".join(a["bash"]))


def _why_sec(a: dict) -> str:
    """The best available 'why' for this action, as a section card.

    Prefer the model's own message text; reasoning-heavy models (gpt-5.x) often
    emit none, so fall back to the ``reason`` argument they attach to the
    submit call itself.
    """
    text = a["reasoning"][-1] if a["reasoning"] else ""
    if not text:
        text = str((a.get("submit") or {}).get("reason", "") or "")
    body = html.escape(text[:1200], quote=False)
    if not body:
        note = " — plan-executor step; see the action that submitted the plan"
        body = f"<i>none given{note if a['plan_pos'] else ''}</i>"
    return f'<div class="sec"><div class="sec-h">Reasoning</div><div class="why">{body}</div></div>'


def _trace_entry(e: dict) -> str:
    """One inner-trace entry: an italic thought or a mono tool call + result."""
    if e["kind"] == "thought":
        return f'<div class="th">{html.escape(e["text"][:2000], quote=False)}</div>'
    out = (
        f'<div class="tc"><b>{html.escape(e["name"])}</b> '
        f"{html.escape(e['detail'], quote=False)}</div>"
    )
    body = e.get("body")
    if body:
        n = len(body)
        out += (
            f"<details class='wrote'><summary>what it wrote ({n:,} chars)</summary>"
            f"<pre>{html.escape(body[:8000], quote=False)}"
            f"{'…' if n > 8000 else ''}</pre></details>"
        )
    if e.get("result"):
        out += f'<div class="tr">→ {html.escape(e["result"], quote=False)}</div>'
    return out


def _trace_sec(a: dict) -> str:
    """The full inner story behind this action, pre-expanded and scrollable.

    Every thought, every tool call with its result — what the agent looked at
    and concluded between scored moves.
    """
    if not a["trace"]:
        return (
            '<div class="sec"><div class="sec-h">Inner trace</div>'
            '<div class="empty">no LLM turn — this action was executed by the plan '
            "executor from an earlier submitted plan</div></div>"
        )
    n_th = sum(1 for e in a["trace"] if e["kind"] == "thought")
    n_tc = len(a["trace"]) - n_th
    body = "".join(_trace_entry(e) for e in a["trace"][:60])
    if len(a["trace"]) > 60:
        body += f'<div class="empty">… +{len(a["trace"]) - 60} more entries</div>'
    return (
        f'<div class="sec"><div class="sec-h">Inner trace <span class="mut">{n_th} thought(s) · '
        f"{n_tc} tool call(s) — what the agent looked at and concluded</span></div>"
        f'<div class="trace">{body}</div></div>'
    )


def _click_overlay(a: dict, trans: list[dict], i: int | None) -> str:
    """Accent-ring marker over the before frame at this action's click position.

    Positioned in percent of the actual grid dimensions of transition i (levels
    differ in size — never assume 64x64). Empty when the submit has no x/y or
    no transition was logged.
    """
    sub = a.get("submit") or {}
    if i is None or i >= len(trans) or "x" not in sub or "y" not in sub:
        return ""
    grid = trans[i].get("prev") or []
    if not grid or not grid[0]:
        return ""
    try:
        left = (float(sub["x"]) + 0.5) / len(grid[0]) * 100
        top = (float(sub["y"]) + 0.5) / len(grid) * 100
    except (TypeError, ValueError):
        return ""
    title = f"click ({sub['x']},{sub['y']})"
    return f'<i class="click" style="left:{left:.2f}%;top:{top:.2f}%" title="{title}"></i>'


def _frames_sec(frames: tuple[str, str] | None, overlay: str) -> str:
    """Before/after frame section; the before frame carries the click marker."""
    if not frames:
        return (
            '<div class="sec"><div class="sec-h">Frames</div>'
            '<div class="empty">no frame logged for this action</div></div>'
        )
    hint = ' <span class="mut">ring marks the click</span>' if overlay else ""
    return (
        f'<div class="sec"><div class="sec-h">State before → after{hint}</div>'
        '<div class="frames">'
        f'<figure><figcaption>Before</figcaption><span class="imgwrap">'
        f'<img src="{frames[0]}" alt="before">{overlay}</span></figure>'
        '<div class="farrow">→</div>'
        f'<figure><figcaption>After</figcaption><span class="imgwrap">'
        f'<img src="{frames[1]}" alt="after"></span></figure>'
        "</div></div>"
    )


def _artifact_links(i: int, frames: tuple[str, str] | None) -> str:
    """Links to the raw on-disk artifacts of replay/action_NN/."""
    rel = f"replay/action_{i:02d}"
    names = (["prev.png", "next.png"] if frames else []) + [
        "action.txt",
        "reasoning.txt",
        "bash.txt",
        "model.py",
        "model.diff",
    ]
    links = " · ".join(f'<a href="{rel}/{n}">{n}</a>' for n in names)
    return f'<span class="arts">raw: {links}</span>'


def _action_panel(
    i: int,
    act: str,
    a: dict,
    frames: tuple[str, str] | None,
    diff_text: str,
    level_up: bool,
    overlay: str,
) -> str:
    """One right-pane detail panel for a game action (hidden until selected)."""
    sub = a.get("submit") or {}
    clicked = (
        f'<span class="chip">clicked ({sub["x"]},{sub["y"]})</span>'
        if "x" in sub and "y" in sub
        else ""
    )
    plan = (
        f'<span class="chip">plan {html.escape(str(a["plan_pos"]))}</span>' if a["plan_pos"] else ""
    )
    badges = (
        _badge(a["validated"], "validated twin")
        + _badge(a["planned"], "planned")
        + _badge(a["model_writes"] > 0, f"model edited ×{a['model_writes']}")
    )
    return (
        f'<section class="panel" id="a{i:02d}">{_LEVEL_BANNER if level_up else ""}'
        f'<div class="ph"><h2>Action {i:02d}</h2><code class="acode">{html.escape(act)}</code>'
        f"{clicked}{plan}</div>"
        f'<div class="badges">{badges}{_artifact_links(i, frames)}</div>'
        f"{_frames_sec(frames, overlay)}{_diff_sec(diff_text)}{_trace_sec(a)}{_why_sec(a)}"
        "</section>"
    )


# ---------------------------------------------------------------------------
# Rendering — sidebar (action list) and overview panel
# ---------------------------------------------------------------------------


def _dot(on: bool, cls: str, title: str) -> str:
    """Tiny status dot for a sidebar row (filled when ``on``)."""
    return f'<i class="dot {cls}{" on" if on else ""}" title="{title}"></i>'


def _sidebar_row(i: int, a: dict) -> str:
    """One sidebar row per action: number, label, validated/planned/edited dots."""
    dots = (
        _dot(a["validated"], "v", "validated twin")
        + _dot(a["planned"], "p", "planned")
        + _dot(a["model_writes"] > 0, "e", f"model edited ×{a['model_writes']}")
    )
    return (
        f'<a class="srow" href="#a{i:02d}"><span class="sn">{i:02d}</span>'
        f'<span class="sl">{html.escape(_action_label(a))}</span>'
        f'<span class="sd">{dots}</span></a>'
    )


def _sidebar_rows(actions: list[dict], boundaries: set[int]) -> str:
    """Overview row + all action rows, with level-boundary group separators."""
    rows = [
        '<a class="srow on" href="#overview"><span class="slt">Overview</span>'
        '<span class="schip">scoreboard · config</span></a>'
    ]
    lvl = 0
    if actions:
        rows.append('<div class="sgrp">Level 0</div>')
    for i, a in enumerate(actions):
        if i in boundaries:
            lvl += 1
            rows.append(f'<div class="sgrp">Level {lvl} · advanced</div>')
        rows.append(_sidebar_row(i, a))
    return "".join(rows)


def _sidebar_head(res: dict, n_actions: int, live: bool) -> str:
    """Compact run header at the top of the sidebar (game/model/levels/actions)."""
    live_html = '<span class="live"><i></i>LIVE</span>' if live else ""
    game = html.escape(str(res.get("game") or "replay"))
    sub = html.escape(f"{res.get('policy') or '?'} · {res.get('model') or '?'}")
    levels = f"{res.get('levels_completed', 0)}/{res.get('win_levels', '?')} levels"
    return (
        f'<div class="side-head"><div class="side-title"><span>{game}</span>{live_html}</div>'
        f'<div class="side-sub">{sub}</div>'
        f'<div class="side-sub">{html.escape(levels)} · {n_actions} actions</div></div>'
    )


def _sidebar(res: dict, actions: list[dict], boundaries: set[int], live: bool) -> str:
    """The fixed left sidebar: run header, scrollable action list, key hints."""
    foot = (
        '<div class="side-foot"><button id="nav-prev" class="navbtn">←</button> '
        '<button id="nav-next" class="navbtn">→</button> step through actions · '
        "click a row to inspect</div>"
    )
    return (
        f'<nav class="side">{_sidebar_head(res, len(actions), live)}'
        f'<div class="side-list">{_sidebar_rows(actions, boundaries)}</div>{foot}</nav>'
    )


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _write_model_versions(rep: str, models: list[str]) -> None:
    """Write every model.py version (plus a diff from its predecessor)."""
    for i, mc in enumerate(models):
        _write_text(os.path.join(rep, "models", f"v{i:02d}.py"), mc)
        if i:
            _write_text(os.path.join(rep, "models", f"v{i:02d}.diff"), _diff(models[i - 1], mc))


def _load_transitions(path: str) -> list[dict]:
    """transitions.jsonl -> list of transition dicts ([] when absent)."""
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def _run_config_section(path: str) -> str:
    """Collapsible 'what the LLM was given' section: system prompt + tools.

    Reads the run_config _event logged at conversation start; absent on runs
    from before it existed.
    """
    try:
        with open(path) as fh:
            for line in fh:
                m = json.loads(line)
                if m.get("role") == "_event" and m.get("event") == "run_config":
                    tools = ", ".join(m.get("tools", []))
                    sysp = html.escape(str(m.get("system", "")), quote=False)
                    return (
                        f'<details class="sec"><summary>What the LLM was given — system '
                        f"prompt ({len(sysp):,} chars) · tools: {html.escape(tools)}</summary>"
                        f'<pre class="sys">{sysp}</pre></details>'
                    )
                if m.get("role") != "_event":
                    break  # config is logged first; stop scanning once messages start
    except (OSError, ValueError):
        pass
    return ""


def _game_baselines(run: str) -> list[int]:
    """Human per-level action baselines from the game's metadata (ground truth)."""
    game = os.path.basename(os.path.dirname(os.path.abspath(run)))
    for mp in glob.glob(
        os.path.join(ROOT, "environment_files", game.split("-")[0], "*", "metadata.json")
    ):
        try:
            with open(mp) as f:
                return json.load(f).get("baseline_actions", [])
        except OSError:
            continue
    return []


def _load_result(run: str) -> dict:
    """result.json as a dict; identity synthesized from the run path when absent.

    Live runs have no result.json until their first level completes — the
    sidebar must still show game/policy/model, which the standard run layout
    (<root>/<game>/<timestamp>_<policy>_<model>) always encodes.
    """
    try:
        with open(os.path.join(run, "result.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        parts = os.path.basename(os.path.abspath(run)).split("_", 2)
        return {
            "game": os.path.basename(os.path.dirname(os.path.abspath(run))).split("-")[0],
            "policy": parts[2].rsplit("_", 1)[0] if len(parts) > 2 else "?",
            "model": parts[2].rsplit("_", 1)[-1] if len(parts) > 2 else "?",
        }


def _per_level_table(run: str, res: dict) -> str:
    """Agent-vs-human ground-truth table, one row per level ('' when no data)."""
    baselines = _game_baselines(run)
    per_level = {lv.get("level"): lv for lv in res.get("per_level", [])}
    if not baselines and not per_level:
        return ""
    rows = ["<tr><th>level</th><th>human (ground truth)</th><th>agent</th><th>RHAE</th></tr>"]
    for i in range(max(len(baselines), len(per_level))):
        lv = per_level.get(i, {})
        human = baselines[i] if i < len(baselines) else lv.get("baseline_steps", "?")
        agent = lv.get("agent_steps", "—")
        rhae = f"{lv['rhae']:.2f}" if lv.get("rhae") is not None else "—"
        rows.append(f"<tr><td>L{i}</td><td>{human}</td><td>{agent}</td><td>{rhae}</td></tr>")
    total = res.get("rhae_total")
    if total is not None:
        rows.append(
            f'<tr style="font-weight:600;border-top:2px solid #cfd5df">'
            f"<td>official RHAE</td><td colspan=2>level-weighted mean over ALL "
            f"{res.get('win_levels', '?')} levels — uncompleted score 0 but count "
            f"in the denominator</td><td>{total:.3f}</td></tr>"
        )
    return (
        '<div class="sec"><div class="sec-h">Per-level — agent vs human ground truth</div>'
        '<table class="sb">' + "".join(rows) + "</table></div>"
    )


def _live_tokens(tpath: str) -> int:
    """Token total from the transcript's token_usage event (live CLI runs).

    result.json only learns tokens at shutdown; the converter records the
    running total in the transcript so live pages can show real spend.
    """
    total = 0
    try:
        with open(tpath, errors="ignore") as f:
            for line in f:
                if '"token_usage"' in line:
                    try:
                        total = int(json.loads(line).get("total_tokens") or 0)
                    except (ValueError, TypeError):
                        continue
    except OSError:
        return 0
    return total


def _scoreboard(run: str, actions: list[dict], models: list[str]) -> str:
    """Run-evaluation overview: config line, stat tiles, per-level table."""
    res = _load_result(run)
    cfg = ""
    if res:
        eff = res.get("reasoning_effort")
        eff = f" · effort {html.escape(str(eff))}" if eff else ""
        cfg = (
            f'<p class="meta">model <b>{html.escape(str(res.get("model", "?")))}</b>'
            f" · policy <b>{html.escape(str(res.get('policy', '?')))}</b>"
            f" · game <b>{html.escape(str(res.get('game', '?')))}</b>{eff}"
            f" · started {html.escape(str(res.get('timestamp', '?')))}</p>"
        )
    planned = sum(1 for a in actions if a["planned"])
    frac = f"{100 * planned / len(actions):.0f}%" if actions else "—"
    levels = f"{res.get('levels_completed', 0)}/{res.get('win_levels', '?')}"
    tokens = res.get("total_tokens") or _live_tokens(os.path.join(run, "transcript.jsonl"))
    tok = f"{tokens / 1e6:.2f}M" if isinstance(tokens, int | float) and tokens else "—"
    cached = res.get("cached_tokens")
    if tok != "—" and isinstance(cached, int | float) and cached and tokens:
        tok += f" · {100 * cached / tokens:.0f}% cached"
    stale = "" if res.get("complete") else " (at last level save)"
    tiles = (
        cfg + f'<div class="board">'
        f'<div class="tile"><b>{len(actions)}</b><span>scored actions so far</span></div>'
        f'<div class="tile"><b>{levels}</b><span>levels completed</span></div>'
        f'<div class="tile"><b>{frac}</b><span>plan-driven actions</span></div>'
        f'<div class="tile"><b>{len(models)}</b><span>twin versions</span></div>'
        f'<div class="tile"><b>{tok}</b><span>LLM tokens{stale}</span></div>'
        f"</div>"
    )
    return tiles + _per_level_table(run, res)


def _level_boundaries(run: str, actions: list[dict], trans: list[dict]) -> set[int]:
    """Action indices that start a new level.

    Only the harness's per-level step counts (result.json, saved
    incrementally) are trusted: frame discontinuity is NOT a valid signal —
    death/reset (ls20) breaks frame continuity without advancing a level.
    """
    cuts, acc = set(), 0
    for lv in _load_result(run).get("per_level") or []:
        acc += int(lv.get("agent_steps") or 0)
        if 0 < acc < len(actions):
            cuts.add(acc)
    return cuts


def _trans_map(run: str, n_actions: int, trans: list[dict]) -> list[int | None]:
    """Action index -> transitions.jsonl index (None = transition not logged).

    CLI policies skip the level-winning transition (a cross-level pair is not
    game dynamics), so transitions run one short per completed level and a
    naive trans[i] shows the WRONG frames after the first level. API runs log
    1:1 — detected by length and mapped straight through.
    """
    if len(trans) >= n_actions:
        return list(range(n_actions))
    wins, acc = set(), 0
    for lv in _load_result(run).get("per_level") or []:
        acc += int(lv.get("agent_steps") or 0)
        wins.add(acc - 1)
    out: list[int | None] = []
    j = 0
    for i in range(n_actions):
        out.append(None if i in wins else j)
        j += i not in wins
    return out


def _overview_panel(
    run: str, tpath: str, actions: list[dict], models: list[str], live: bool
) -> str:
    """Panel 0 (default selection): scoreboard, ground-truth table, run config."""
    livep = (
        '<p class="meta"><span class="livechip">LIVE</span> run in progress — this page '
        "auto-refreshes every 15s and follows the latest action.</p>"
        if live
        else ""
    )
    summary = (
        f'<p class="meta">{len(actions)} game actions · {len(models)} world-model version(s) '
        "written. Each action: state before → after, what the twin code changed, and whether "
        "the agent validated/planned against the twin that step. Raw artifacts: "
        '<a href="replay/">replay/</a> · <a href="replay/models/">replay/models/</a></p>'
    )
    return (
        '<section class="panel sel" id="overview">'
        '<div class="ph"><h2>Run overview</h2>'
        f'<code class="acode">{html.escape(os.path.relpath(run, ROOT))}</code></div>'
        f"{livep}{_scoreboard(run, actions, models)}{summary}{_run_config_section(tpath)}"
        "</section>"
    )


def _assemble_page(
    run: str, actions: list[dict], boundaries: set[int], panels: list[str], live: bool
) -> str:
    """The full self-contained replay.html: sidebar + panels + inline JS."""
    res = _load_result(run)
    ids = ["overview"] + [f"a{i:02d}" for i in range(len(actions))]
    js = _PAGE_JS.replace("__IDS__", json.dumps(ids)).replace(
        "__LIVE__", "true" if live else "false"
    )
    head = [
        '<!doctype html><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>replay — {html.escape(str(res.get('game') or 'run'))}</title>",
        _CSS,
    ]
    if live:
        head.append('<meta http-equiv="refresh" content="15">')
    body = (
        f'<div class="app">{_sidebar(res, actions, boundaries, live)}'
        f'<main class="main">{"".join(panels)}</main></div>'
        f"<script>{js}</script>"
    )
    return "\n".join([*head, body])


def build_replay(run: str, live: bool = False) -> tuple[int, int]:
    """Reconstruct <run>/replay/ + <run>/replay.html.

    Args:
        run: Run directory containing transcript.jsonl.
        live: Mid-run mode — the page auto-refreshes every 15s, carries a LIVE
            badge, and (when no action is pinned via #hash) follows the latest
            action, so an open browser tab tracks the run as it plays. The
            final post-run build (live=False) replaces it with the static page.

    Returns:
        (n_actions, n_models) — game actions found and model versions written.
    """
    tpath = os.path.join(run, "transcript.jsonl")
    if not os.path.exists(tpath):
        raise FileNotFoundError(f"no transcript.jsonl in {run}")
    rep = os.path.join(run, "replay")
    os.makedirs(os.path.join(rep, "models"), exist_ok=True)
    actions, models = parse_transcript(tpath)
    trans = _load_transitions(os.path.join(run, "transitions.jsonl"))
    _write_model_versions(rep, models)
    boundaries = _level_boundaries(run, actions, trans)
    tmap = _trans_map(run, len(actions), trans)
    panels = [_overview_panel(run, tpath, actions, models, live)]
    prev_model = None
    for i, a in enumerate(actions):
        adir = os.path.join(rep, f"action_{i:02d}")
        os.makedirs(adir, exist_ok=True)
        act, d = _action_label(a), _diff(prev_model, a.get("model_at"))
        _write_action_artifacts(adir, act, a, a.get("model_at"), d)
        frames = _frame_pngs(adir, trans, tmap[i])
        panels.append(
            _action_panel(i, act, a, frames, d, i in boundaries, _click_overlay(a, trans, tmap[i]))
        )
        prev_model = a.get("model_at")
    page = _assemble_page(run, actions, boundaries, panels, live)
    _write_text(os.path.join(run, "replay.html"), page)
    return len(actions), len(models)


def latest_run() -> str | None:
    """Most recently modified run directory under runs/ that has a transcript."""
    cands = sorted(
        glob.glob(os.path.join(ROOT, "runs/**/transcript.jsonl"), recursive=True),
        key=os.path.getmtime,
    )
    return os.path.dirname(cands[-1]) if cands else None


def main(argv: list[str] | None = None) -> int:
    """Standalone entry (`python -m twin.replay_detail [RUN_DIR]`).

    The `twin replay-detail` subcommand in cli.py calls build_replay
    directly.
    """
    run = (argv or sys.argv[1:] or [None])[0] or latest_run()
    if not run:
        print("no run with a transcript found")
        return 1
    n_a, n_m = build_replay(run)
    print(
        f"replay -> {os.path.relpath(run, ROOT)}/replay.html  ({n_a} actions, {n_m} model versions)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
