"""twin.twin — the world-model-as-code prompt kit (arc_utils + brief text).

The winning system is the Codex CLI policy, which imports ``ARC_UTILS`` from
``prompts.py`` and writes it into each run's workspace as ``arc_utils.py``. The
old SDK ``TwinPolicy`` (a subclass of the removed ToolAgentPolicy) and the
offline ``evo`` repair lived here too; both are archived in
``_attic/reduced-2026-07-18/`` — they were the reference implementation, not the
system that produced the headline results.
"""

from .prompts import ARC_UTILS  # noqa: F401 — the au.* helper source

__all__ = ["ARC_UTILS"]
