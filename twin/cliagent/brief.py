"""Briefing + bridge script for CLI coding agents (Claude Code / Codex).

The CLI agent is an autonomous coding agent spawned in the run workspace. It
does not get function-calling tools from us — its whole interface to the game
is the file bridge:

  * ``state/turn.json``     — written by the harness each step (frame ready)
  * ``state/actions.jsonl`` — the agent appends one line per action
  * ``submit.py``           — convenience wrapper: submit + wait + print delta

BRIEF is the task prompt (the CLI agent's equivalent of the TWIN system
prompt); SUBMIT_SRC is the bridge script seeded into the workspace.
"""

BRIEF = """\
# Mission: solve this ARC-AGI-3 game in as FEW submitted actions as possible

You are playing an UNKNOWN multi-level grid puzzle game through a file bridge
in this directory. No rules are given — infer them from observation.

## Scoring (read carefully)
Only submitted game actions count against you — all reasoning, file reading,
and code execution here are FREE. Efficiency per level is scored against a
human baseline, so think long, act rarely.

## The bridge (your only way to act)
- `frames/latest.json` — current grid (list of rows of ints 0-15);
  `frames/prev.json` — previous grid; `frames/latest.png` — rendered image.
- `state/turn.json` — {"step", "levels_completed", "win_levels", "state",
  "available_actions"}; refreshed after every action.
- Act with: `python3 submit.py ACTION6:x,y "why"` (or ACTION1..ACTION5).
  Prefix the reason with `MODEL:` for a model-derived action or `PROBE:` for
  an irreducible information-gathering action. The bridge rejects actions
  without a runnable, transition-valid model and records prediction receipts.
- The run ends when state is WIN or the harness writes {"done": true}.
  When you see done, stop working and exit.

## Method (world-model-as-code — model-based RL, learned at test time)
The toolbox is perception plus THREE primitives; everything is built from them:
  au.load_latest() / au.load_prev() / au.diff() / au.find(grid, color)   # see
  au.validate(step)                     -> CONSISTENCY: [] means the twin reproduces ALL data
  au.validate_goal(goal_reached)        -> CONSISTENCY for the GOAL: [] means your win-test
                                           never fires on a frame you already acted from
  au.plan(grid, step, goal_reached)     -> CONTROL: the SHORTEST action path in your twin
  au.explore(grid, step, goal_reached)  -> what to PROBE next (the active-learning query)

Why it works: a submitted action is only ever worth its cost to (a) EXECUTE a
validated plan (`MODEL:`) or (b) BUY the one fact you cannot deduce for free
(`PROBE:`). Everything else — reasoning, simulating, validating — is free, so
never spend an action on something the twin could have told you.

1. Build model.py — a runnable copy of the game: step(grid, action) -> grid and
   goal_reached(grid) -> bool. Unknown effects start as honest no-ops. After EVERY
   edit run au.validate(step) and repair until it returns [] (it replays every
   transition you have caused). Model at the OBJECT level (colors/shapes you locate
   with au.find), NEVER by hard-coding coordinates — a pile of per-state special
   cases that replays history is memorization, not a model; it fails on the first
   unseen state.
2. WHEN STUCK, ask au.explore(grid, step, goal_reached). It diagnoses your wall for
   free and returns what to PROBE next, tagged by kind:
   - "dynamics_gap": your twin is WRONG on some (action x object). Validate is
     necessary but NOT sufficient — a model can fit the data you have yet be wrong
     on an UNTRIED action, and that is where hidden errors hide. explore ranks the
     worst (action x object) and tells you to repair the rule, SPLIT it with a
     before-state feature (same action, differing effects), or probe once to
     confirm a rule seen once. Fix the top one, re-validate.
   - "goal_candidate": your twin is RIGHT (validate == []) but no plan reaches a
     goal — the wall is the GOAL, not the dynamics. explore returns reachable
     states that look like PROGRESS (a color vanishing/appearing, a compact burst,
     a scene shift). Drive the CHEAPEST with submit.py and watch for a level-up: a
     level-up is your first reward example -> write goal_reached from it, then get
     au.validate_goal(goal_reached) == [] — it replays the predicate over every
     frame you acted from without ending the level (including the next scene's
     ENTRY frame). submit.py enforces this: recognizing the NEXT level instead of
     the goal mechanic is a cheat the harness catches for free.
3. Before every `MODEL:` submission, get au.validate(step) == [] and
   au.validate_goal(goal_reached) == [], take the action
   from an au.plan(...) result, and state the predicted effect. Use `PROBE:` only
   for the target au.explore names; state the hypothesis, then repair + validate
   right after observing.
4. RETIRE DEAD HYPOTHESES and BREAK LOOPS: the same setup -> trigger -> recover
   macro run 3 times on one level with no level-up is falsified — stop. Zero
   goal-predicted submissions over ~100 actions on one level means your GOAL model
   is the wall, not your dynamics.
5. WEAK / OVERFIT TWIN? A rule that fits early levels but breaks later was fit to
   one level's quirks: rebuild the failing level's mechanics from its own
   transitions alone, then re-generalize until au.validate(step) == [] on ALL levels.
6. MEMORY.md IS YOUR CRASH INSURANCE — your session can die anytime and the next
   sees ONLY this file. Flush it at EVERY level-up and every ~50 steps: confirmed
   mechanics, inferred goal, the current level's hypothesis list with per-family
   failure counts, an 'Ad hoc / unexplained' debt list. Keep scripts in tools/.
7. Levels are a curriculum: on a new level, refactor into general rules that still
   validate on ALL logged transitions, then re-explore only what changed.

## Integrity (non-negotiable)
Work ONLY inside this directory. Never read the game's source code
(environment_files/, ground_truth/, or the twin harness) — the run is
audited afterwards and a leak invalidates it. Your world model must be
inferred from the transitions you observe.
"""

SUBMIT_SRC = '''\
#!/usr/bin/env python3
"""Submit one game action and wait for the result: python3 submit.py ACTION6:x,y [reason].

This script is the ONLY channel that spends a scored game action, so it doubles as
the enforcement point of the whole method: it refuses to act unless a validated
world-model backs the action, and it records a falsifiable prediction for every
action it lets through. The reasoning behind each guard is commented inline.
"""
import copy, hashlib, json, os, sys, time

def _grid_hash(grid) -> str:
    data = json.dumps(grid, separators=(",", ":"), sort_keys=False).encode()
    return hashlib.sha256(data).hexdigest()

def _model_receipt(action: str, reason: str, step: int):
    # Guard 1 - force an explicit act-vs-probe intent. A scored action is either a
    # MODEL: move your twin predicts (executing a validated plan) or a PROBE:
    # deliberate experiment to resolve ambiguity. Tagging it keeps the one scarce
    # resource - real actions - spent on purpose, never on a blind guess.
    mode = reason.split(":", 1)[0] if ":" in reason else ""
    if mode not in {"MODEL", "PROBE"}:
        raise ValueError("reason must begin MODEL: or PROBE:")
    # Guard 2 - no acting without a twin. You cannot spend an action until you have
    # started building model.py; this enforces "model first, act second" instead of
    # learning by trial-and-error on the scored channel.
    if not os.path.exists("model.py") or os.path.getsize("model.py") == 0:
        raise ValueError("model.py must be implemented before submitting")
    import arc_utils as au
    import model
    # Guard 3 - THE GATE (the load-bearing invariant). au.validate replays step()
    # over every transition you have caused; a non-empty result means the twin
    # contradicts something you already observed, so any plan built on it is
    # untrustworthy. Refusing here is why every action that reaches the game comes
    # from a model that reproduces all of reality seen so far.
    errors = au.validate(model.step)
    if errors:
        raise ValueError(f"model does not validate: {errors[:3]}")
    # Guard 3b - the GOAL side of the same invariant. Every logged transition is
    # the game saying its prev frame was NOT solved: you acted there and the
    # level went on. au.validate_goal replays goal_reached over those certified
    # negatives; a hit proves the predicate is too loose, and a loose goal wastes
    # every action on a route to a state that solves nothing. Free to detect and
    # free to fix, so it is refused here instead of paid for.
    if not hasattr(model, "goal_reached"):
        raise ValueError("model.py must define goal_reached(grid) -> bool")
    goal_errors = au.validate_goal(model.goal_reached)
    if goal_errors:
        raise ValueError(
            f"goal_reached accepts {len(goal_errors)} frame(s) you already acted "
            f"from without ending the level (first: {goal_errors[0]}). Those frames "
            "are certified negatives - the game itself said they are not solved. "
            "Tighten goal_reached until au.validate_goal(model.goal_reached) == [] "
            "(free, no action spent), then resubmit."
        )
    current = au.load_latest()
    predicted = model.step(copy.deepcopy(current), action)
    # Guard 4 - the twin must return a well-formed grid. A wrong shape/type is a
    # broken model, not merely an inaccurate one; its prediction is meaningless, so
    # reject rather than log a garbage receipt.
    if not isinstance(predicted, list) or len(predicted) != len(current):
        raise ValueError("model.step returned an invalid grid")
    if any(not isinstance(row, list) or len(row) != len(current[y])
           for y, row in enumerate(predicted)):
        raise ValueError("model.step changed the grid shape")
    # The receipt is the twin's COMMITTED prediction for this action - how many
    # cells it expects to change, whether it expects the level to complete, and a
    # hash of the exact predicted grid. Recorded BEFORE the real frame arrives, so
    # comparing it to the outcome later is an honest pass/fail test of the model.
    changed = sum(predicted[y][x] != current[y][x]
                  for y in range(len(current)) for x in range(len(current[y])))
    goal = bool(model.goal_reached(copy.deepcopy(predicted)))
    return ({"event": "submitted", "step": step, "mode": mode,
             "action": action, "validation_errors": 0,
             "goal_validation_errors": 0,
             "predicted_changed_cells": changed, "predicted_goal": goal,
             "prediction_sha256": _grid_hash(predicted), "reason": reason[:300]},
            predicted)

def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python3 submit.py ACTION6:x,y [reason]"); return 2
    turn = json.load(open("state/turn.json"))
    if turn.get("done"):
        print("run is over — stop submitting"); return 1
    step = turn["step"]
    reason = " ".join(sys.argv[2:])[:300]
    # Run every guard FIRST. If the twin does not validate (or model/reason is
    # missing) no action is emitted and no scored action is spent - the mistake is
    # caught for free and handed back for repair. This IS the free/scored boundary.
    try:
        receipt, predicted = _model_receipt(sys.argv[1], reason, step)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)})); return 2
    with open("state/model_receipts.jsonl", "a") as f:
        f.write(json.dumps(receipt) + "\\n")
    # Appending to actions.jsonl is what actually SPENDS the scored action: the
    # harness watches this file and steps the real game. Everything above was free;
    # this single append is the irreversible commit.
    with open("state/actions.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "action": sys.argv[1],
                            "reason": reason}) + "\\n")
    for _ in range(300):  # 150s: returns control to the agent long before any watchdog;
        time.sleep(0.5)   # on "timed out waiting", just re-check state/turn.json and retry
        t = json.load(open("state/turn.json"))
        if t.get("done") or t["step"] > step:
            prev = json.load(open("frames/prev.json"))
            cur = json.load(open("frames/latest.json"))
            ch = [(x, y, prev[y][x], cur[y][x])
                  for y in range(min(len(prev), len(cur)))
                  for x in range(min(len(prev[y]), len(cur[y])))
                  if prev[y][x] != cur[y][x]]
            # The observed receipt closes the loop. prediction_match is the FREE
            # online test of the twin: True means the model predicted reality
            # exactly (progress you can trust); False means this action just earned
            # a counterexample that pins down exactly where the twin is wrong.
            outcome = {"event": "observed", "submitted_step": step,
                       "observed_step": t.get("step"), "action": sys.argv[1],
                       "actual_sha256": _grid_hash(cur),
                       "prediction_match": predicted == cur,
                       "actual_changed_cells": len(ch)}
            with open("state/model_receipts.jsonl", "a") as f:
                f.write(json.dumps(outcome) + "\\n")
            print(json.dumps({"ok": True, "turn": t, "changed_cells": len(ch),
                              "changes(x,y,old,new)": ch[:120]}))
            return 0
    print(json.dumps({"ok": False, "error": "timed out waiting for the game to step"}))
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
'''
