"""Shared helpers for the experiment/ analyses.

Everything here treats golden/ and environment_files/ as READ-ONLY:

* Learned twins (model.py) are never executed inside their golden run
  directory.  Some models read files next to themselves (ar25 reads its
  transitions.jsonl) and one writes (wa30 creates a sqlite cache under
  state/), so :class:`TwinModel` stages a copy of the run's small files into
  a throwaway temp dir and imports the model there.
* The ground-truth engines under environment_files/ are loaded through the
  repo's own offline play stack (`twin.arc.ArcEnv` -> `arc_agi.Arcade`
  OFFLINE), i.e. exactly the environment the golden runs were played on.
  :class:`GroundTruth` replays a run's full action log and refuses to serve
  branches unless the replay reproduced every logged transition bit-exactly.

Ground truth is used POST-HOC only; the deny-listing of environment_files/
applies to the playing agent, not to this offline analysis.
"""

from __future__ import annotations

import atexit
import copy
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden" / "runs"
ENV_DIR = ROOT / "environment_files"

sys.path.insert(0, str(ROOT))

logging.disable(logging.INFO)  # silence arc_agi scorecard chatter

Grid = list[list[int]]

SIMPLE_ACTIONS = ["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5"]


# --------------------------------------------------------------------------
# run discovery / artifact loading
# --------------------------------------------------------------------------

def golden_runs(family: str = "codex") -> dict[str, Path]:
    """{game: run_dir} for the banked golden runs of one family."""
    out: dict[str, Path] = {}
    for game_dir in sorted((GOLDEN / family).iterdir()):
        if not game_dir.is_dir():
            continue
        runs = sorted(d for d in game_dir.iterdir() if d.is_dir())
        if runs:
            out[game_dir.name] = runs[-1]
    return out


def load_result(run: Path) -> dict:
    return json.loads((run / "result.json").read_text())


def load_transitions(run: Path) -> list[dict]:
    out = []
    with open(run / "transitions.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_actions(run: Path) -> list[dict]:
    out = []
    with open(run / "state" / "actions.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_receipt_modes(run: Path) -> dict[int, str]:
    """{step: 'MODEL'|'PROBE'} from state/model_receipts.jsonl."""
    modes: dict[int, str] = {}
    p = run / "state" / "model_receipts.jsonl"
    if not p.exists():
        return modes
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get("event") == "submitted" and "step" in e:
                modes[e["step"]] = e.get("mode", "?")
    return modes


def load_receipts(run: Path) -> list[dict]:
    out = []
    p = run / "state" / "model_receipts.jsonl"
    if not p.exists():
        return out
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------
# grids and actions
# --------------------------------------------------------------------------

def parse_action(s: str) -> tuple[str, int | None, int | None]:
    """'ACTION6:38,24' -> ('ACTION6', 38, 24); 'ACTION2' -> ('ACTION2', None, None)."""
    if ":" in s:
        name, xy = s.split(":", 1)
        x, y = xy.split(",")
        return name, int(x), int(y)
    return s, None, None


def grid_compare(a: Grid | None, b: Grid | None) -> tuple[bool, float]:
    """(exact, fraction of agreeing cells).  Shape mismatch counts every
    missing cell as a disagreement; a None side scores 0."""
    if a is None or b is None:
        return False, 0.0
    h = max(len(a), len(b))
    total = agree = 0
    for y in range(h):
        ra = a[y] if y < len(a) else []
        rb = b[y] if y < len(b) else []
        w = max(len(ra), len(rb))
        total += w
        for x in range(min(len(ra), len(rb))):
            if ra[x] == rb[x]:
                agree += 1
    if total == 0:
        return False, 0.0
    return agree == total, agree / total


def copy_grid(g: Grid) -> Grid:
    return [row[:] for row in g]


# --------------------------------------------------------------------------
# learned twin (model.py), staged outside golden/
# --------------------------------------------------------------------------

_STAGE_ROOT = Path(tempfile.mkdtemp(prefix="twin_experiment_stage_"))
atexit.register(lambda: shutil.rmtree(_STAGE_ROOT, ignore_errors=True))

# Files a model.py has been observed to read (or write) relative to itself.
_STAGE_FILES = ["model.py", "arc_utils.py", "transitions.jsonl"]
_STAGE_DIRS = ["state"]


class TwinModel:
    """A golden run's final model.py, imported from a staged copy.

    step(grid, action) / goal_reached(grid) are wrapped defensively: the
    input grid is always copied first (au.validate convention) and any
    exception is recorded and surfaces as prediction None.
    """

    def __init__(self, game: str, run: Path):
        self.game = game
        self.run = run
        self.stage = _STAGE_ROOT / f"{game}_{abs(hash(str(run))) % 10**8}"
        if not self.stage.exists():
            self.stage.mkdir(parents=True)
            for name in _STAGE_FILES:
                src = run / name
                if src.exists():
                    shutil.copy(src, self.stage / name)
            for name in _STAGE_DIRS:
                src = run / name
                if src.exists():
                    shutil.copytree(src, self.stage / name, dirs_exist_ok=True)
        self.step_errors = 0
        self.goal_errors = 0
        self._load()

    def _load(self) -> None:
        modname = f"twin_model_{self.game}_{id(self)}"
        spec = importlib.util.spec_from_file_location(modname, self.stage / "model.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        old_cwd = os.getcwd()
        sys.path.insert(0, str(self.stage))
        try:
            os.chdir(self.stage)
            spec.loader.exec_module(mod)
        finally:
            os.chdir(old_cwd)
            sys.path.remove(str(self.stage))
        self._mod = mod

    def step(self, grid: Grid, action: str) -> Grid | None:
        try:
            out = self._mod.step(copy_grid(grid), action)
            if not isinstance(out, list):
                raise TypeError(f"step returned {type(out).__name__}")
            return out
        except Exception:
            self.step_errors += 1
            return None

    def goal_reached(self, grid: Grid) -> bool:
        try:
            return bool(self._mod.goal_reached(copy_grid(grid)))
        except Exception:
            self.goal_errors += 1
            return False


# --------------------------------------------------------------------------
# ground-truth engine, replayed and verified against the golden log
# --------------------------------------------------------------------------

@dataclass
class StepRecord:
    """One submitted action of the replayed run."""
    step: int
    action: str                    # wire string, e.g. 'ACTION6:38,24'
    level_before: int              # levels_completed before the action
    grid_before: Grid
    grid_after: Grid
    level_after: int
    state_after: str               # GameState name
    available: tuple[str, ...]     # available simple/complex action names before
    logged: bool                   # True if this (prev,action,next) is in transitions.jsonl


@dataclass
class BranchResult:
    grid: Grid
    state: str                     # GameState name
    levels_completed: int


class GroundTruth:
    """Verified replay of a golden run inside the real (offline) engine.

    After construction, ``self.verified`` says whether replaying the run's
    state/actions.jsonl reproduced every logged transition bit-exactly (it
    tries every downloaded version of the game and keeps the first that
    does).  ``records[i]`` describes submitted action i; ``snapshot(i)``
    returns a pristine deep copy of the engine just BEFORE action i, and
    ``branch(snap, action)`` steps a copy of that snapshot.
    """

    def __init__(self, game: str, run: Path, snapshot_steps: set[int] | None = None):
        self.game = game
        self.run = run
        self.verified = False          # full-run bit-exact replay
        self.verified_records = 0      # leading records whose log agreement held
        self.version = None
        self.records: list[StepRecord] = []
        self.mismatch_step: int | None = None
        self.filled_actions = 0        # empty logged action strings recovered
        self._snaps: dict[int, object] = {}
        self._final_env = None
        actions = load_actions(run)
        trans = load_transitions(run)
        best = None
        for gid in self._candidate_ids(game):
            res = self._try_replay(gid, actions, trans, snapshot_steps or set())
            if res is None:
                continue
            if best is None or res["verified_records"] > best["verified_records"]:
                best = res
            if res["full"]:
                break
        if best is not None:
            self.verified = best["full"]
            self.verified_records = best["verified_records"]
            self.version = best["gid"]
            self.records = best["records"]
            self.mismatch_step = best["mismatch_step"]
            self.filled_actions = best["filled"]
            trusted = {r.step for r in best["records"][:best["verified_records"]]}
            self._snaps = {k: v for k, v in best["snaps"].items() if k in trusted}

    @staticmethod
    def _candidate_ids(game: str) -> list[str]:
        # Short id first: the offline Arcade resolves it to the latest
        # downloaded version, which is what `twin play` used.  Fall back to
        # every explicit version dir.
        ids = [game]
        gdir = ENV_DIR / game
        if gdir.is_dir():
            for v in sorted(d.name for d in gdir.iterdir() if d.is_dir()):
                ids.append(f"{game}-{v}")
        return ids

    def _try_replay(self, gid: str, actions: list[dict], trans: list[dict],
                    snapshot_steps: set[int]) -> dict | None:
        """Replay ``actions`` in engine version ``gid``, checking every
        aligned logged transition bit-exactly.

        Returns a dict with the replay records and the length of the
        verified prefix.  The prefix ends at the first step where either an
        aligned transition's next frame differs from the engine, or the log
        fails to align even though the step stayed inside the level (the
        harness only drops level-crossing / reset transitions, so a
        non-crossing misalignment means the replay silently diverged).

        Two logging artifacts of the runtime are mirrored here: the play
        loop auto-submits RESET after a death without writing it to
        actions.jsonl (visible as step-number gaps), and a few tn36 entries
        have an empty action string, recovered from the aligned transition.
        """
        from twin.arc import ArcEnv
        from twin.core import Action
        from arcengine import GameAction
        from arc_agi import OperationMode

        try:
            env = ArcEnv(gid, operation_mode=OperationMode.OFFLINE,
                         environments_dir=str(ENV_DIR))
        except Exception:
            return None
        obs = env.reset()
        records: list[StepRecord] = []
        snaps: dict[int, object] = {}
        ti = 0
        filled = 0
        mismatch_step = None
        verified_records = None
        for a in actions:
            s = a["action"]
            step_i = a.get("step", len(records))
            while obs.needs_reset:
                obs = env.step(Action(GameAction.RESET))
            prev = copy_grid(obs.grid)
            if s == "":
                if (verified_records is None and ti < len(trans)
                        and trans[ti]["prev"] == prev):
                    s = trans[ti]["action"]
                    filled += 1
                else:
                    if verified_records is None:
                        verified_records = len(records)
                        mismatch_step = step_i
                    break  # cannot continue without knowing the action
            name, x, y = parse_action(s)
            if step_i in snapshot_steps:
                snaps[step_i] = copy.deepcopy(env._env._game)
            lvl = obs.levels_completed
            avail = tuple(ga.name for ga in obs.available_actions)
            try:
                if x is not None:
                    act = Action(GameAction[name], x=x, y=y)
                else:
                    act = Action(GameAction[name])
                obs = env.step(act)
            except Exception:
                if verified_records is None:
                    verified_records = len(records)
                    mismatch_step = step_i
                break
            aligned = (ti < len(trans) and trans[ti]["action"] == s
                       and trans[ti]["prev"] == prev)
            crossed = (obs.levels_completed != lvl or obs.state.name != "NOT_FINISHED"
                       or obs.full_reset)
            if aligned:
                if trans[ti]["next"] != obs.grid and verified_records is None:
                    verified_records = len(records)
                    mismatch_step = step_i
                ti += 1
            elif not crossed and verified_records is None:
                # a within-level step should have been logged: silent desync
                verified_records = len(records)
                mismatch_step = step_i
            records.append(StepRecord(
                step=step_i, action=s, level_before=lvl, grid_before=prev,
                grid_after=copy_grid(obs.grid), level_after=obs.levels_completed,
                state_after=obs.state.name, available=avail, logged=aligned))
        full = verified_records is None and ti == len(trans)
        if verified_records is None:
            if ti == len(trans):
                verified_records = len(records)
            else:  # tail transitions unconsumed: trust through the last aligned one
                logged_idx = [i for i, r in enumerate(records) if r.logged]
                verified_records = (logged_idx[-1] + 1) if logged_idx else 0
        self._final_env = env
        return {"gid": gid, "records": records, "snaps": snaps, "full": full,
                "verified_records": verified_records, "filled": filled,
                "mismatch_step": mismatch_step}

    # -- branching ----------------------------------------------------------

    def snapshot(self, step: int):
        """Pristine engine snapshot just before submitted action ``step``."""
        return self._snaps.get(step)

    def branch(self, snap: object, action: str) -> BranchResult | None:
        """Deep-copy ``snap``, perform ``action``, return the resulting frame."""
        from arcengine import ActionInput, GameAction
        name, x, y = parse_action(action)
        game = copy.deepcopy(snap)
        data = {"x": x, "y": y} if x is not None else {}
        try:
            fd = game.perform_action(ActionInput(id=GameAction[name], data=data),
                                     raw=True)
        except Exception:
            return None
        return self._to_branch(fd)

    def branch_seq(self, snap: object, actions: list[str],
                   stop_level: int | None = None) -> list[BranchResult]:
        """Deep-copy ``snap`` once and run a whole action sequence on it.

        Stops early when levels_completed exceeds ``stop_level`` or the game
        ends.  Returns the per-action results actually executed."""
        from arcengine import ActionInput, GameAction
        game = copy.deepcopy(snap)
        out: list[BranchResult] = []
        for s in actions:
            name, x, y = parse_action(s)
            data = {"x": x, "y": y} if x is not None else {}
            try:
                fd = game.perform_action(ActionInput(id=GameAction[name], data=data),
                                         raw=True)
            except Exception:
                break
            r = self._to_branch(fd)
            out.append(r)
            if r.state in ("WIN", "GAME_OVER"):
                break
            if stop_level is not None and r.levels_completed > stop_level:
                break
        return out

    def branch_snapshot(self, snap: object, actions: list[str]):
        """Deep-copy ``snap``, run ``actions`` on the copy, return the copy
        (for building BFS nodes in the true engine)."""
        from arcengine import ActionInput, GameAction
        game = copy.deepcopy(snap)
        for s in actions:
            name, x, y = parse_action(s)
            data = {"x": x, "y": y} if x is not None else {}
            game.perform_action(ActionInput(id=GameAction[name], data=data), raw=True)
        return game

    @staticmethod
    def _to_branch(fd) -> BranchResult:
        frame = fd.frame
        last = frame[-1]
        if hasattr(last, "tolist"):
            last = last.tolist()
        return BranchResult(grid=[list(map(int, row)) for row in last],
                            state=fd.state.name,
                            levels_completed=int(fd.levels_completed))


# --------------------------------------------------------------------------
# the fixed planner (mirror of au.plan in twin/twin/prompts.py)
# --------------------------------------------------------------------------

def plan_bfs(grid: Grid, step_fn, goal_fn, actions: list[str],
             max_depth: int = 8, max_nodes: int = 20000,
             timeout_s: float | None = None,
             first_action: str | None = None):
    """Breadth-first search inside the twin; mirrors au.plan exactly
    (depth 8, 20,000 nodes, state dedup, unit cost, shortest plan returned).

    Extras over au.plan, both documented in the writeup:
      * ``timeout_s``  wall-clock cap; returns ('timeout', None) when hit.
      * ``first_action``  forces the first move (used to enumerate
        alternative routes); the forced child seeds the queue.
    Returns (status, plan) with status in {'goal', 'none', 'timeout'}.
    """
    t0 = time.monotonic()

    def key(g):
        return tuple(tuple(r) for r in g)

    if goal_fn(grid):
        return "goal", []
    seen = {key(grid)}
    q: deque = deque()
    nodes = 0
    if first_action is not None:
        ng = step_fn(grid, first_action)
        if ng is None:
            return "none", None
        nodes += 1
        if goal_fn(ng):
            return "goal", [first_action]
        seen.add(key(ng))
        q.append((ng, [first_action]))
    else:
        q.append((grid, []))
    while q and nodes < max_nodes:
        if timeout_s is not None and time.monotonic() - t0 > timeout_s:
            return "timeout", None
        g, path = q.popleft()
        if len(path) >= max_depth:
            continue
        for a in actions:
            ng = step_fn(g, a)
            nodes += 1
            if ng is None:
                continue
            k = key(ng)
            if k in seen:
                continue
            seen.add(k)
            npath = path + [a]
            if goal_fn(ng):
                return "goal", npath
            q.append((ng, npath))
    return "none", None


# --------------------------------------------------------------------------
# deterministic sampling
# --------------------------------------------------------------------------

def even_sample(n: int, k: int) -> list[int]:
    """k indices evenly spaced over range(n) (all of them when n <= k)."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def distinct_actions_used(actions: list[dict]) -> list[str]:
    """Distinct action strings in submission order (RESET excluded)."""
    seen: dict[str, None] = {}
    for a in actions:
        s = a["action"]
        if s.startswith("RESET"):
            continue
        seen.setdefault(s)
    return list(seen)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", path)
