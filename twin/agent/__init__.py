"""twin.agent — shared run infrastructure used by the CLI (codex) path.

Only the pieces the winning Codex file-bridge policy needs live here now: the
per-run workspace/sandbox (``make_workspace`` + ``handle_*``) and the generic
prompt blocks (``ARC_UTILS`` etc.). The old SDK tool-loop (ToolAgentPolicy,
Conversation, PlanExecutor, litellm client) was the reference implementation
that never produced the headline results; it lives in
``_attic/reduced-2026-07-18/`` if needed.
"""

from .prompts import ARC_UTILS, EXECUTE_SUFFIX, LEGEND
from .workspace import handle_bash, handle_edit, handle_write, make_workspace

__all__ = [
    "make_workspace",
    "handle_bash",
    "handle_edit",
    "handle_write",
    "ARC_UTILS",
    "LEGEND",
    "EXECUTE_SUFFIX",
]
