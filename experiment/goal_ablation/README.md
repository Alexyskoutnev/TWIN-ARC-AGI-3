# Goal-setting ablation, arm 1: random actions when there is no goal

**Question.** A reviewer asked what the goal machinery buys, proposing the
control "random actions when you can't find a goal achieving plan". Without
goal discovery the twin's goal predicate stays reject-all, so `au.plan` never
returns a route and every step falls through to exploration; with probe
ranking gone too, what is left is a uniform draw from the available actions.
This measures that arm.

**Method.** The arm is simulated offline, inside the real game engines, with
no LLM anywhere in the loop. For each level of each of the 25 games, the
golden run is replayed in the offline engine and checked bit-exactly against
its `transitions.jsonl` (`experiment/common.py`); the deep-copied engine
snapshot taken just before the run's first submitted action with
`levels_completed == L` is the start of level L. From that snapshot the arm
plays uniformly random actions drawn from the run's own alphabet for that
level (every simple action the run used anywhere plus every click the agent
used on that level, no cap), with a budget of 2x the published human baseline
for the level (`paper/opine_ref.py` HUMAN_PL), which is the campaign's
per-game budget rule applied per level. On GAME_OVER the harness's auto-RESET
is submitted, restoring the level to its clean start and keeping the level
counter; RESET counts as a scored action, matching the harness's own
accounting (banked `result.json` per-level steps sum to `total_steps` =
logged actions + RESETs, e.g. wa30 724 = 723 + 1) and the benchmark scorecard
(`Card.inc_reset_count` also increments the action count). Five seeds per
level (0..4), each RNG keyed by (game, level, seed) so nothing depends on
scheduling. **Scoring convention:** a level counts as completed when at least
3 of the 5 seeds complete it, and its action count is the median over the
completing seeds; the per-game score is the validated ARC-AGI-3 formula
`100 * min(1, sum_i (i+1) * min(1.15, (h_i/a_i)^2) / sum_{i=1..L} i)`,
generalised to non-contiguous completions, with uncompleted and
not-measurable levels contributing 0 while their weight stays in the
denominator; the generalised function agrees with `opine_ref.score` on all 25
reference games. The simulation departs from the live ablation in two known
directions and neither is hidden: it is **weaker** than a live
no-goal-discovery run, which would still carry a goal predicate learned from
an earlier level's completion into the next level (a transfer per-level
snapshots cannot express), and **stronger** than a genuinely uninformed
random policy, because it draws from the winning run's own action alphabet
instead of the full action space.

**Ground-truth usage statement.** As in the other analyses, the real engines
(`environment_files/`, loaded through `twin.arc.ArcEnv`) are used post hoc
only, to grade and counterfactually re-play already-banked runs; no agent saw
them during play, and this experiment involves no agent at all. `golden/` is
read-only; everything written lives under `experiment/goal_ablation/`.

Reproduction (from the repo root; deterministic, two full runs produce
byte-identical `results.json` apart from timings):

```bash
uv run python experiment/goal_ablation/run_goal_ablation.py   # ~35 s, 5 processes
```

---

## Results

159,865 scored actions, 1,266 of them auto-RESETs, were simulated across 174
measurable levels x 5 seeds.

| System | Benchmark score | Levels cleared |
|---|---|---|
| TWIN (banked campaign) | **93.3** | 179/183 |
| plain Codex, same agent without the twin harness | 61.1 | 148/183 |
| **goal ablation, random arm** (this analysis) | **1.06** | **5** of 174 measurable |

(The plain-Codex row is the paper's frozen ablation; recomputing it from the
banked per-level rows gives 61.2 and 147 levels, discrepancy #7 in
`experiment/README.md`.)

The random arm clears **5 levels under the median-seed convention and 11
under a permissive any-seed reading**, out of 174 measurable levels; its mean
per-game score is **1.06** (2.79 if every level cleared by even one of five
seeds is credited at that seed's action count). Twenty-one of 25 games score
exactly 0.0. The mean per-level completion rate is 3.6%. Eight of the eleven
levels it ever clears are a level 0 or 1; the three exceptions (lp85 4,
lp85 7, su15 5) are one- or two-seed flukes that the median-seed convention
discards. The ranking of the four non-zero games is not a difficulty ordering
but an action-space ordering: the games where the arm scores anything are
exactly the games whose reconstructed alphabet is tiny.

| game | random score | levels (median-seed) | levels (any-seed) | measurable | TWIN score | TWIN levels |
|---|---|---|---|---|---|---|
| ar25 | 0.0 | 0/8 | 1/8 | 8/8 | 100.0 | 8/8 |
| bp35 | 0.0 | 0/9 | 0/9 | 9/9 | 100.0 | 9/9 |
| cd82 | 0.0 | 0/6 | 1/6 | 6/6 | 100.0 | 6/6 |
| cn04 | 0.0 | 0/6 | 0/6 | 6/6 | 100.0 | 6/6 |
| dc22 | 0.0 | 0/6 | 0/6 | 5/6 | 97.1 | 6/6 |
| ft09 | **5.5** | 1/6 | 1/6 | 6/6 | 100.0 | 6/6 |
| g50t | 0.0 | 0/7 | 0/7 | 7/7 | 90.2 | 7/7 |
| ka59 | 0.0 | 0/7 | 0/7 | 7/7 | 73.3 | 7/7 |
| lf52 | 0.0 | 0/10 | 0/10 | 10/10 | 100.0 | 10/10 |
| lp85 | **3.2** | 1/8 | 3/8 | 8/8 | 100.0 | 8/8 |
| ls20 | 0.0 | 0/7 | 0/7 | 7/7 | 100.0 | 7/7 |
| m0r0 | 0.0 | 0/6 | 0/6 | 6/6 | 100.0 | 6/6 |
| r11l | **5.5** | 1/6 | 1/6 | 6/6 | 100.0 | 6/6 |
| re86 | 0.0 | 0/8 | 0/8 | 8/8 | 100.0 | 8/8 |
| s5i5 | 0.0 | 0/8 | 0/8 | 8/8 | 100.0 | 8/8 |
| sb26 | 0.0 | 0/8 | 0/8 | 8/8 | 100.0 | 8/8 |
| sc25 | 0.0 | 0/6 | 0/6 | 4/6 | 32.7 | 3/6 |
| sk48 | 0.0 | 0/8 | 0/8 | 8/8 | 87.2 | 8/8 |
| sp80 | 0.0 | 0/6 | 1/6 | 6/6 | 82.1 | 5/6 |
| su15 | 0.0 | 0/9 | 1/9 | 9/9 | 100.0 | 9/9 |
| tn36 | 0.0 | 0/7 | 0/7 | 1/7 | 69.7 | 7/7 |
| tr87 | 0.0 | 0/6 | 0/6 | 6/6 | 100.0 | 6/6 |
| tu93 | 0.0 | 0/9 | 0/9 | 9/9 | 100.0 | 9/9 |
| vc33 | **12.3** | 2/7 | 2/7 | 7/7 | 100.0 | 7/7 |
| wa30 | 0.0 | 0/9 | 0/9 | 9/9 | 100.0 | 9/9 |

For dc22, sc25 and tn36 the random score is a lower bound in a second sense:
their unmeasurable levels (below) contribute 0 to the denominator-weighted
sum. The mean over only the 22 fully measurable games is 1.20.

Every level the arm ever cleared, with the alphabet it was drawing from:

| game | level | seeds completing | median actions | human | TWIN | alphabet | counts for score |
|---|---|---|---|---|---|---|---|
| ar25 | 0 | 1/5 | 64 | 32 | 15 | 4 | no |
| cd82 | 1 | 1/5 | 14 | 8 | 6 | 6 | no |
| ft09 | 0 | 5/5 | 37 | 43 | 4 | 4 | yes |
| lp85 | 0 | 5/5 | 5 | 17 | 5 | 1 | yes |
| lp85 | 4 | 2/5 | 38.5 | 41 | 11 | 4 | no |
| lp85 | 7 | 1/5 | 289 | 159 | 24 | 5 | no |
| r11l | 0 | 3/5 | 14 | 22 | 5 | 4 | yes |
| sp80 | 0 | 2/5 | 74 | 39 | 11 | 5 | no |
| su15 | 5 | 1/5 | 15 | 31 | 22 | 19 | no |
| vc33 | 0 | 5/5 | 6 | 7 | 4 | 2 | yes |
| vc33 | 1 | 5/5 | 9 | 18 | 8 | 2 | yes |

The alphabet column is the finding. Ten of the eleven cleared levels have an
alphabet of at most 6 actions and the five that score have at most 4;
lp85 0, where the agent's whole level was one repeated click, leaves the
"random" arm an alphabet of size 1 and therefore no choice to make. The
median measurable level offers 7 actions and the largest 44. So the arm's
entire non-zero score comes from the concession made in its favour rather
than from random search solving anything; against the true action space
(4,096 clicks plus the simple actions) even these completions would be
expected to vanish, though that is an inference, not something measured here.
Deaths are the other
reason it stalls: 109 of 174 levels killed at least one seed, 1,266 auto-
RESETs were spent, and games with a death timer (wa30 dies every ~70 actions
on level 8, identically under all five seeds) burn a fixed share of budget on
restarts. The comparison the reviewer asked for therefore reads: goal
discovery plus probe ranking is worth **93.3 vs 1.06** on this benchmark's
score and **179 vs 5** levels, and the harness ablation that keeps the coding
agent but removes the twin (61.1) sits between the two, which is the more
informative middle point.

**Controls.** Before any level is measured, the agent's own action sequence
for that level is replayed from the same deep-copied level-start snapshot
under the same RESET and counting rules. It must complete the level and cost
exactly what the harness banked for it. A control exists for the 174 levels
the runs completed inside their verified replay prefixes; 174 of 174
reproduce the harness's per-level action count exactly, and 171 of 174
complete the level.
The 174 measured levels are those 171 plus dc22 4, sc25 3 and sp80 5, the
three levels their runs never completed and for which no control can exist.
The three control failures are all tn36, and they are an engine
artifact, not an analysis choice: on tn36 a level-completing click behaves
differently inside `copy.deepcopy` of the game object than in the live engine
(verified directly: at tn36's first completion the live engine increments
`levels_completed` and the deep copy does not, while the six preceding
actions match frame for frame). tn36 completions are therefore not observable
by any snapshot-branching analysis, so its levels are marked not measurable.
**This affects the plan-choice analysis too**: its finding that "tn36's
`goal_reached` accepts states the engine does not count as level completions"
rests on 3 of 3 tn36 chosen plans failing in the engine, and those three
levels are 0, 1 and 3, exactly the three that fail the deep-copy control
here; its engine-side BFS also returned "no completing sequence exists" for
tn36 level 0, where the agent's own 7 actions demonstrably complete it live.
The tn36 rows of `results_choice.json` should be treated as artifacts and
re-checked before the paper repeats that explanation.

Not measurable, 9 of 183 levels: tn36 0, 1, 3 (deep-copy completion control
fails), tn36 4 (no control available on a game that fails the control
elsewhere), tn36 5 and 6 and dc22 5 (level start not reached inside the
verified replay prefix: tn36 verifies 228 of 472 records, dc22 358 of 1,218),
sc25 4 and 5 (the run cleared 3 levels and never reached them). No level hit
the 120 s wall cap and no submission was rejected by the engine.

---

## Limitations

1. **The alphabet is the run's own and strongly favours the ablation.** It is
   the winning run's simple actions plus the clicks that run used on that
   level: a set the agent found by looking at the screen, curated by
   hindsight, and 1 to 44 actions wide instead of the ~4,101 the real action
   space offers on click games. Every level the arm clears is a level with a
   tiny alphabet, so the reported 1.06 is an upper bound on a genuinely
   uninformed random policy.
2. **Per-level restarts differ from a live budgeted run.** Each level is
   simulated independently from its own verified start state with its own
   2x-human budget. A live run has one budget for the whole game and would
   never see level 4 after failing level 0, so the levels-cleared counts here
   are more generous than a sequential run would be (`score_random_prefix` in
   `results.json` reports the truncated-at-first-failure reading; it is also
   1.06 because the arm's completions are already prefix-shaped).
3. **No cross-level goal-predicate transfer.** The live variant of this
   ablation would still inherit a goal predicate learned when an earlier
   level completed, and could plan toward it on the next level. Per-level
   snapshots cannot express that, so this arm is a lower bound on the live
   ablation; the two bounds bracket it from opposite sides with limitation 1.
4. **Ground truth is used post hoc, in simulation only**, and only to grade
   already-banked runs; nothing here influenced any play. No LLM is used
   anywhere in this experiment.
5. Levels outside a run's verified replay prefix, levels the run never
   reached, and tn36's deep-copy-opaque completions are excluded rather than
   scored, so dc22, sc25 and tn36 report lower bounds.
6. `paper/opine_ref.py` reproduces 24 of its 25 published OPINE-World scores
   today (dc22: 85.0 computed vs 82.6 published), a pre-existing discrepancy
   in that reference file. It does not affect this analysis, which only uses
   its HUMAN_PL rows and its formula, but it does contradict that file's
   docstring.

---

## Inventory

```
experiment/goal_ablation/
  run_goal_ablation.py   -> results.json (per-seed, per-level, per-game,
                            aggregates, exact config)
  README.md              this file
```
