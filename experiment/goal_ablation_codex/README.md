# Goal-setting ablation, arm 2: codex chooses the action

A reviewer asked what TWIN would do if, instead of planning to a discovered
goal predicate, it simply "prompt[ed] codex to take an action whenever you
can't find a plan achieving the goal (include the current source code of the
world model, plus the latest observation in the prompt)".

This directory runs exactly that, as an offline counterfactual inside the
real game engines, with live `codex exec` calls choosing every action. The
sibling arm (uniform random actions) lives in `experiment/goal_ablation/`.

```bash
uv run python experiment/goal_ablation_codex/run_codex_ablation.py
```

The script is resumable: levels already banked in `results.json` with a
terminal status are skipped on re-invocation.

---

## Method

Per level of each subset game, from the level's own starting state:

1. **Branch state.** The level-start engine state comes from the golden run's
   engine-verified replay (`experiment/common.GroundTruth`, the same
   machinery the world-model-accuracy and plan-choice analyses use). All five
   subset runs replay their full action log bit-exactly, so every level start
   is inside the verified prefix. The snapshot is deep-copied before use;
   `golden/` and `environment_files/` are never written.
2. **Staged prompt.** At every step a fresh staging directory is created
   *outside the repository* (`mkdtemp(prefix="gridtask_")` in the system temp
   dir, so no parent path names the repo or the game) holding only:
   - `model.py` — the banked twin, with `goal_reached` replaced by a
     reject-all stub and every occurrence of the game id redacted;
   - `observation.txt` — the current 64x64 grid, one row per line, one hex
     digit per cell, plus the engine's currently available actions and the
     click-coordinate convention;
   - `transitions.jsonl` — **empty**, and only for the two models
     (`sb26`, `lp85`) that read a file of that name next to themselves, so
     that importing the model does not crash. No observed transition is ever
     staged.
3. **Call.** `codex exec` runs with that directory as its working root,
   `-s read-only`, `--ephemeral`, `--skip-git-repo-check`,
   `-c web_search="disabled"` (codex >= 0.144 ignores the `--disable` flag)
   and `-c model_reasoning_effort="low"`. The prompt is fixed and verbatim
   the reviewer's phrasing; it is stored in `results.json` under
   `prompt_template`.
4. **Parse and step.** The first token matching the action grammar and legal
   in the current state is taken. On a parse failure the call is retried once
   with a stricter suffix; a second failure falls back to a no-op simple
   action, which is still counted as a spent action. The chosen action is
   then executed in the REAL engine.
5. **Termination.** The level ends on completion (`levels_completed`
   increments, or `WIN`), or at the step cap. A death (`GAME_OVER`) triggers
   an automatic `RESET`, mirroring the play harness, which is logged
   separately and does not consume a codex call.

---

## Disclosure: what was removed, and what necessarily remains

**`goal_reached` is stubbed.** The staged `model.py` has its top-level
`goal_reached` function (docstring and body) replaced by

```python
def goal_reached(grid):
    # ABLATED: the learned goal predicate is withheld in this condition.
    return False
```

The learned goal predicate *is* the component under ablation. Leaving it in
the file would hand codex the discovered goal in executable source form and
the experiment would measure nothing. The stub is verified per game
(`goal_stubbed: true` in `results.json`) and the staged source is
re-compiled before use.

Two honest consequences:

- **Helper functions survive.** Predicates built on shared helpers keep those
  helpers, because they are part of the dynamics model the reviewer asked to
  include. Only the predicate itself is withheld.
- **`cd82`'s `step` calls `goal_reached` internally** to emit the next-level
  frame. With the stub, that model can no longer simulate the level
  transition. This is a real consequence of ablating the predicate, not a
  staging artifact, and it makes the arm slightly weaker on that one game.

**Prose in the model source still leaks goal information.** This is the most
important caveat and it is inherent to the reviewer's proposal, not to our
implementation: the world model's *source code* is the prompt, and a
code-writing agent documents what it learned. `ft09`'s module docstring, for
instance, still says the active card's centre glyph "specifies their target
colors: glyph 0 -> tile 8, glyph 2 -> tile 9" — a natural-language statement
of the goal. `lp85` and `r11l` carry weaker hints in comments ("The two
target colors are distinct (11 and 12)", "Preserve a solved white ring
underneath this stationary ball"). Stripping all such prose would no longer
be "the current source code of the world model". So this arm should be read
as a **generous upper bound** on the reviewer's proposal, not a clean
goal-free control. The random arm in `experiment/goal_ablation/` is the
lower bound.

**The game id is redacted.** Two staged models named their game in a
docstring (`sb26`, `r11l`); every case-insensitive occurrence is rewritten to
`GAME` before staging. Redaction counts are in `results.json`.

---

## Integrity

codex never sees `environment_files/`, `scripts/ground_truth/`, the golden run
directory, the run's `transitions.jsonl`, the replay artifacts, or the game
id. Two mechanisms record that this held:

- **Staging manifest.** Every invocation logs the exact staged file list with
  each file's sha256 and byte count, in `codex_calls.jsonl` and (per step) in
  `results.json`. The only file sets observed are
  `{model.py, observation.txt}` and
  `{model.py, observation.txt, transitions.jsonl}`, the latter always with
  sha256 `e3b0c442…b855`, the hash of the empty string.
- **Leak scan.** The full stdout and stderr of every call is scanned for
  `environment_files`, `ground_truth`, `arcpilot`, `golden/runs`, `arcengine`,
  `arc_agi` and every subset game id. Any hit is counted per level in
  `results.json` (`leak_hits`) and per call in `codex_calls.jsonl`.

---

## Subset and caps

| Setting | Value | Why |
|---|---|---|
| Games | `ft09`, `cd82`, `sb26`, `lp85`, `r11l` | short-level games where a 40-action budget is meaningful; keeps the codex bill bounded |
| Levels | 34 (6 + 6 + 8 + 8 + 6) | every level of every subset game |
| Step cap | 40 codex-chosen actions per level | |
| Seeds | 1 | codex sampling is the only randomness |
| Reasoning effort | `low` | |
| Concurrency | 3 concurrent codex calls | |
| Global kill switch | 100 minutes wall clock | levels not reached are marked `incomplete_time_budget` |

Levels are queued **interleaved by level index** (all level 0s, then all
level 1s, …) so that a run stopped by the kill switch yields comparable
coverage across games rather than one finished game and four untouched ones.

The reported run was stopped at 81 minutes, before the 100-minute switch
fired, on an external request to finalise for the paper deadline. The effect
is the same: 17 of 34 levels ran and the rest are marked
`incomplete_time_budget`. Re-invoking the script resumes from the banked
levels; `--finalize` alone re-marks and re-aggregates without spending calls.

---

## Results

**Smoke test passed.** Three end-to-end `codex exec` calls on one `ft09`
level-1 state returned in 20.4 s, 19.9 s and 20.6 s (mean 20.3 s, well under
the 90 s threshold that would have halved the subset); all three parsed to
the same legal action `ACTION6:20,14`, and the real engine accepted it. The
full subset was therefore kept.

**The run was stopped before all 34 levels were reached.** 17 of 34 levels
ran, consuming 300 codex calls; the other 17 are marked
`incomplete_time_budget` in `results.json` and nothing is reported for them.
Because levels are queued interleaved by index, the levels that ran are the
low-index prefix of every game: `ft09` and `cd82` levels 0-3, `sb26` levels
0-3, `lp85` levels 0-2, `r11l` levels 0-1.

| Game | Levels run / total | Completed within 40 actions | Codex actions on completed | median | TWIN actions, same levels | median | TWIN actions, all levels | Codex calls |
|---|---|---|---|---|---|---|---|---|
| `ft09` | 4 / 6 | **4** | 4, 7, 14, 21 | 14 | 4, 7, 14, 21 | 14 | 80 | 46 |
| `cd82` | 4 / 6 | 2 | 5, 6 | 6 | 13, 6 | 13 | 93 | 91 |
| `sb26` | 4 / 8 | **4** | 11, 19, 15, 15 | 15 | 9, 28, 15, 15 | 15 | 137 | 60 |
| `lp85` | 3 / 8 | 1 | 5 | 5 | 5 | 5 | 104 | 85 |
| `r11l` | 2 / 6 | **2** | 3, 15 | 15 | 5, 11 | 11 | 85 | 18 |
| **total** | **17 / 34** | **13** | | | | | 499 | **300** |

The two totals in the last two columns are not comparable: 499 is TWIN's
action count over all 34 levels of the five games, while the 300 codex calls
bought only the 17 levels that ran. The four levels that ran but did not
complete all exhausted the 40-action cap: `cd82` levels 2 and 3, `lp85`
levels 1 and 2.

**Call statistics.** 300 codex calls are attributed to the 17 banked levels.
`codex_calls.jsonl` holds 370, because three levels were in flight when the
run was stopped; their 70 calls are logged but their levels count as
`incomplete_time_budget` and contribute nothing to the table. Median latency
28.2 s, mean 32.2 s, max 154.4 s. Every one of the 370 replies parsed to a
legal action on the first attempt: 0 retries and 0 no-op fallbacks, and every
call exited 0. 0 leak-scan hits across all 370.

**Reading the numbers.** Handed the converged twin's source and the current
frame, one-shot codex completed 13 of the 17 levels it reached, and on the
levels it completed it spent about as many actions as TWIN did (medians 14
vs 14 on `ft09`, 15 vs 15 on `sb26`, 6 vs 13 on `cd82`, 15 vs 11 on `r11l`).
On `ft09` the two match on the *count* for all four levels (4, 7, 14, 21) —
not on the actions themselves, which differ. The likeliest reading is that
`ft09` levels have a forced cost: each editable macro tile needs a fixed
number of colour-cycle clicks to reach its target, so the shortest completion
is pinned by the level and both find it. This experiment does not measure the
true shortest completion, so that reading is inference from the twin's own
description of the puzzle, not a measurement; the plan-choice analysis is
where true-shortest lengths are computed.

The per-game action medians are also selected: they average only the levels
codex finished, so a game where it finished the two easy levels and failed
the two hard ones (`cd82`) shows a flattering median. `cd82`'s median of 6
codex actions is over levels 0 and 1 only; on levels 2 and 3 it spent 40 and
still did not finish, against TWIN's 25 and 20.

Two things this does *not* show, and the limitations below expand on both.
It does not show that prompting for an action is as good as planning to a
goal: the twin's own source prose still describes the goal in several of
these games, so codex is not operating without one. And it is not an
end-to-end efficiency comparison with TWIN, because TWIN's action counts
include the probes it spent learning the model that this arm is handed for
free. What the numbers do support is narrower and still useful: with an
accurate world model in hand, the residual difficulty of the early levels of
these five games is low enough that a one-shot LLM policy clears most of
them, so the goal predicate is not the binding constraint there.

Where it fails is not simply "the long levels". `cd82` 2 and 3 are long for
TWIN too (25 and 20 actions), but `lp85` 1 is a level TWIN cleared in 8, and
codex still burned 40 without finishing — while `lp85` 0, which TWIN cleared
in 5, codex cleared in 5. With only 17 levels run and one seed, that is a
single suggestive case, not a characterised failure mode; identifying one
would need the rest of the subset.

---

## Limitations

- **Subset, not the campaign.** Five of twenty-five games, chosen for short
  levels. Nothing here speaks to the long-horizon games.
- **Partial level coverage — half the subset.** 17 of 34 levels ran, and
  because levels are attempted in index order across all games, the 17 are
  the *easy prefix* of every game (levels 0-3 at best, 0-1 for `r11l`). The
  13 completions are therefore a completion rate on the easiest half of an
  already easy-by-design subset, and it should not be read as 76% of the
  subset. Incomplete levels are marked `incomplete_time_budget`, not
  silently dropped, and nothing is reported for them.
- **Per-game medians are conditioned on success.** The action medians average
  only the levels codex finished, so a game where it finished the easy levels
  and failed the hard ones reports a flattering median. See `cd82`.
- **Single seed.** One trajectory per level. codex sampling is the only
  source of variance and it is not estimated.
- **One-shot prompting is weaker than an interactive agent.** Each call is a
  fresh `codex exec` with no memory of previous steps, no scratchpad, and no
  ability to accumulate a hypothesis across the level. A reviewer imagining a
  persistent agent that keeps reasoning across actions would be imagining
  something stronger than what is measured here. Conversely, the world model
  it reads is the *final* converged twin (see next point), which a real
  agent would not have at step 1.
- **The TWIN column is not a like-for-like efficiency comparison.** TWIN's
  per-level action count includes the probes it spent *learning* the model;
  this arm starts from the finished twin. Codex using fewer actions on a
  level therefore does not mean it is more efficient than TWIN end to end —
  it means that, handed a converged world model, a one-shot LLM policy can
  often reach the level exit. The comparison that isolates goal-setting is
  against the random arm, and against the plan-choice analysis's
  true-shortest completions.
- **The goal is partly readable in the model's prose.** See the disclosure
  above. This arm is an upper bound.
- **`goal_reached` stubbing perturbs `cd82`'s `step`.** See the disclosure
  above.

---

## Files

| File | Contents |
|---|---|
| `run_codex_ablation.py` | the runner (resumable) |
| `results.json` | config, verbatim prompt and observation templates, per-level per-step actions and latencies, per-step staging manifests, aggregates |
| `codex_calls.jsonl` | one record per codex invocation: reply, latency, return code, staged file manifest with hashes, leak-scan verdict |
