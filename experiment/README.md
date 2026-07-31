# Results analyses: world-model accuracy, plan choice, compute

Three analyses of the banked 25-game TWIN campaign, built for the paper's
Results section. Everything is recomputed from the audited artifacts in
`golden/runs/` and the repo's own offline game engines; every number printed
here also lives in a machine-readable `results.json` next to the script that
produced it.

| Analysis | Question | Directory |
|---|---|---|
| 1. World-model accuracy | Did the learned `model.py` converge to the real engine, beyond the data it saw? | `world_model_accuracy/` |
| 2. Plan choice | Does planning inside the twin propose the actions the agent took, and pick plans that are valid and optimal in the real game? | `plan_choice/` |
| 3. Compute | What did the scores cost in tokens, actions, and wall clock, against the baselines? | `compute/` |

**Ground-truth usage statement.** Analyses 1 and 2 step the real game
engines (`environment_files/`, loaded through the repo's offline play stack
`twin.arc.ArcEnv`). Ground truth is used post hoc only, to grade the
already-banked runs; no agent ever saw it during play, and the campaign's
integrity audit screens the banked runs for exactly that. All golden
artifacts are treated as read-only: learned models are executed from staged
temp copies because two of them read or write files next to themselves
(ar25 reads its `transitions.jsonl`, wa30 writes a sqlite cache).

**Engine replay verification.** Before any ground-truth measurement, each
golden run's full action log is replayed in the offline engine and checked
bit-exactly against every logged transition (`experiment/common.py`). 22 of
25 runs reproduce their log exactly, end to end, including the harness's
unlogged auto-RESET submissions after deaths. The other three are used only
up to their last verified action: sc25 684 of 685, dc22 358 of 1,218, tn36
228 of 472 (tn36 also has 15 empty action strings in `actions.jsonl`,
steps 215 to 229, recovered from the aligned transitions). Measurements
never branch from an unverified state.

Reproduction (from the repo root; deterministic up to per-game wall-clock
time boxes, which are recorded in each `results.json`):

```bash
uv run python experiment/world_model_accuracy/run_world_model_accuracy.py  # ~6 min
uv run python experiment/world_model_accuracy/make_wm_figures.py
uv run python experiment/plan_choice/run_plan_recovery.py                  # ~30 min, 4 processes
uv run python experiment/plan_choice/run_plan_choice.py                    # ~30 min, 4 processes
uv run python experiment/plan_choice/make_plan_figures.py
uv run python experiment/compute/run_compute.py
uv run python experiment/compute/make_compute_figures.py
```

---

## 1. World-model accuracy: the twin vs the real engine

**Question.** Replay fidelity on the run's own log is enforced by the
harness, so it cannot distinguish a general model from a memorized one. The
real test is behavioral agreement beyond the log: at states the run visited,
take actions the agent did NOT take, step both the learned `model.py` and
the true engine, and compare the next frames cell by cell.

**Method.** For each golden run: (i) offline replay fidelity of the final
banked twin over its own full `transitions.jsonl`; (ii) an off-log sweep: at
up to 100 evenly spaced visited states (engine snapshots from the verified
replay), branch on every available simple action plus up to 8 clicks drawn
from the run's own click vocabulary, excluding the action actually taken;
step twin and engine on the identical (state, action) and compare; (iii) the
same comparison on the taken action (on-log control); (iv) acting-time
accuracy recomputed from the hash-committed receipts
(`state/model_receipts.jsonl`), including the first-seen split. Probes that
end a level or the game are scored separately (the harness never logs
crossing frames, so the twin has no way to learn them). 20,888 branch
evaluations total, 150 s per-game time box (never hit).

![World-model accuracy](world_model_accuracy/fig_wm_accuracy.png)

*Per game (left), the twin's on-log accuracy at acting time (open, from
receipts) vs the FINAL twin's off-log exact-frame agreement with the real
engine (filled). Right, the pooled ladder. The asterisk marks sp80, whose
model keeps chronological call counters and is not measurable off-log (see
limitations).*

**Results.** Pooled over 25 games:

| Measurement | n | Exact frames | Cell agreement |
|---|---|---|---|
| Final twin replays its own log | 11,314 | **99.4%** (11,246) | 0.9996 |
| Final twin vs engine, on-log states | 2,354 | 95.4% | 0.9981 |
| Final twin vs engine, **off-log** actions | 20,790 | **65.3%** | 0.9950 |
| off-log excluding order-sensitive sp80 | 19,583 | **68.6%** | 0.9954 |
| off-log, level/game-crossing probes | 98 | 12.2% | 0.9009 |
| Twin at acting time, on-log (receipts) | 10,739 | 79.4% | n/a |

Three different quantities, kept apart deliberately: **99.4%** is the final
twin on its own training data (the harness's `au.validate` gate, recomputed;
not perfect everywhere: cn04 banks 191/255, r11l 76/79, wa30 712/713).
**79.4%** is the twin *at the moment of acting*, on the actions it actually
took (recomputed receipts; first-seen pairs 79.7%, 7,944 of 9,962). And
**65.3%** (68.6% excluding sp80) is the *final* twin judged off its own
data against the true engine, the closest thing to "did the code converge
to the engine". Cell-level agreement stays above 0.99 even where exact
frames fail, i.e. errors are local (a sprite, a counter), not global.

Per game (off-log n in the last column):

| game | replay fidelity | online MODEL (receipts) | off-log exact | off-log cell | n |
|---|---|---|---|---|---|
| ar25 | 246/246 | 236/251 = 94.0% | 91.2% | 0.9994 | 1205 |
| bp35 | 506/506 | 350/377 = 92.8% | 92.5% | 0.9940 | 939 |
| cd82 | 87/87 | 30/81 = 37.0% | 56.7% | 0.9999 | 1145 |
| cn04 | 191/255 | 139/222 = 62.6% | 63.1% | 0.9961 | 1215 |
| dc22 | 1211/1211 | 794/1009 = 78.7% | 59.6% | 0.9991 | 1140 |
| ft09 | 74/74 | 55/70 = 78.6% | 88.9% | 0.9999 | 639 |
| g50t | 570/570 | 499/544 = 91.7% | 48.5% | 0.9830 | 400 |
| ka59 | 1123/1123 | 543/992 = 54.7% | 57.8% | 0.9998 | 1107 |
| lf52 | 819/819 | 800/815 = 98.2% | 71.1% | 0.9917 | 1151 |
| lp85 | 96/96 | 28/96 = 29.2% | 73.8% | 0.9981 | 800 |
| ls20 | 508/508 | 384/512 = 75.0% | 73.7% | 0.9985 | 300 |
| m0r0 | 230/230 | 120/229 = 52.4% | 65.0% | 0.9987 | 1206 |
| r11l | 76/79 | 52/81 = 64.2% | 72.1% | 0.9517 | 675 |
| re86 | 740/740 | 665/735 = 90.5% | 85.4% | 0.9969 | 396 |
| s5i5 | 340/340 | 186/301 = 61.8% | 57.9% | 0.9985 | 800 |
| sb26 | 129/129 | 125/134 = 93.3% | 72.6% | 0.9981 | 893 |
| sc25 | 665/665 | 533/636 = 83.8% | 55.9% | 0.9987 | 1126 |
| sk48 | 744/744 | 495/752 = 65.8% | 75.4% | 0.9984 | 1112 |
| sp80 (*) | 1001/1001 | 940/1018 = 92.3% | 11.8% | 0.9898 | 1207 |
| su15 | 120/120 | 52/107 = 48.6% | 63.1% | 0.9848 | 797 |
| tn36 | 447/447 | 445/468 = 95.1% | 80.2% | 0.9964 | 792 |
| tr87 | 156/156 | 106/142 = 74.6% | 48.0% | 0.9995 | 300 |
| tu93 | 219/219 | 161/215 = 74.9% | 98.8% | 1.0000 | 253 |
| vc33 | 236/236 | 200/229 = 87.3% | 72.8% | 0.9999 | 800 |
| wa30 | 712/713 | 590/723 = 81.6% | 9.9% | 0.9917 | 392 |

The spread is the finding. tu93 (98.8%), bp35 (92.5%) and ar25 (91.2%)
carry twins that behave like the engine on moves they never took; the code
generalized. wa30 (9.9%) is the opposite pole: its model consults a receipts
database keyed by observed history, a lookup table that replays its log
perfectly and knows almost nothing off it. Off-log agreement also keeps
rising after acting stops on several games (lp85 29.2% online vs 73.8%
off-log final; cd82 37.0% vs 56.7%): the twin kept improving with evidence
the earlier predictions had already paid for.

**Limitations.** (1) The probe action set is drawn from the run's own click
vocabulary plus available simple actions; truly novel clicks the agent never
tried anywhere are under-sampled. (2) sp80's model.py keeps module-level
call counters and self-documents that it must be stepped in chronological
replay order; the interleaved sweep breaks it (its on-log sweep agreement
drops to 13.7% while in-order replay is 100%), so its 11.8% is an artifact
of statefulness, not a model-quality estimate. It is flagged
(`order_sensitive`) and excluded from the 68.6% headline. wa30's low score,
by contrast, is a genuine property of a lookup-table model and is kept.
(3) Cell agreement is dominated by static background (most of a 64x64 frame
never changes), which is why it stays near 0.995 even for weak twins; use
the exact-frame rate for claims. (4) dc22 and tn36 branch only from their
verified replay prefixes. (5) States are visited states of the winning
trajectory; agreement in unreachable regions is not measured. (6) The
release notes mark five runs (lf52, sk48, sp80, tn36, wa30) as seeded from
an earlier run of the same game; the off-log pathologies found here
concentrate in that set (sp80's chronological counters, wa30's lookup
table), which the paper's authors may want to connect when discussing them.

---

## 2. Plan choice: planning inside the twin vs the real game

Two sub-analyses, both using the method's own fixed planner, a mirror of
`au.plan` (breadth-first search, depth 8, 20,000 nodes, state dedup, unit
cost) run inside the banked final `model.py`.

### 2a. Next-action recovery

**Question.** At states of the winning runs, does BFS inside the twin
propose the action the agent actually took next?

**Method.** Up to 30 evenly spaced verified states per winning run. Action
alphabet per state: every simple action the run used plus the clicks the
agent used on that level (cap 40, taken action always included). The
receipts label each state MODEL (plan-following) or PROBE (deliberate
experiment), and the planner has a wall cap of 10 s per state (the five
slowest models cannot exhaust 20,000 nodes in reasonable time; wall-capped
states are excluded from denominators as "undecided" and reported). A
depth-8 planner can only find a plan when the goal is within 8 steps, so
recovery is also conditioned on the true distance to level completion.

![Plan recovery](plan_choice/fig_plan_recovery.png)

*Left, per-game recovery on planner-decided states, plan-following vs probe
states. Right, recovery of plan-following actions by position within a
level and across a run's levels: planning bites near level completions,
where the goal enters the fixed depth-8 horizon.*

**Results.** 690 sampled states across the 23 winning runs; the planner
terminated ("decided") on 55.4% of them within the wall cap. The three
findings, in causal order:

1. **Finding a plan is a horizon question, not a model question.** At
   plan-following states whose level completion is truly within 8 actions,
   BFS finds a plan in **84.3%** of decided cases (107 of 127); when the
   goal is beyond the depth-8 horizon, plan-found collapses to 10.2% (20 of
   197), as it must. Full-length level planning is not what the agent does
   either; it plans in segments.
2. **When a plan exists, it is the agent's plan.** Over all 123 non-empty
   plans found at plan-following states, the BFS first action matches the
   action the agent actually submitted in **80.5%** (99 of 123), and in
   **73.2%** (90 of 123) the ENTIRE plan equals the agent's realized next
   moves, action for action (mean plan length 3.0). Within the true
   horizon, first-action recovery is 86.5% (90 of 104).
3. **Probes are not plans, and the split shows it.** At probe states the
   planner's proposal matches the agent's action in only 4 of 12 cases;
   unconditional recovery is 16.0% on plan-following states vs 5.6% on
   probes. The receipts' MODEL/PROBE distinction is behaviorally real.

The within-level evolution restates the horizon effect: on decided
plan-following states, recovery is 11 to 12% in the early and middle thirds
of a level and 52% in the final third. Across a run's levels, recovery is
highest in the first third of levels (38%), which are shorter and thus more
often inside the horizon, and it does not decay late (30%), where the final
twin has the most evidence. Per game, decided-state recovery spans 100% on
small samples (lp85 11 of 11; ft09, ka59, lf52, sb26 on 2 to 5 states) and
71.4% for su15 (n=14), down to dc22 5.0% (n=20) and bp35 0% (n=22); all
rows are in `results_recovery.json`.

**Limitations.** (1) The alphabet is reconstructed from the run's own
actions; the live agent passed its own screen-derived candidate sets, which
we cannot recover. (2) Wall caps replace au.plan's unbounded wall time;
recovery on wall-capped (undecided) states is unknown, and the five slow
models contribute fewer decided states. (3) Recovery compares against a
single BFS shortest plan; a different but equally short valid first move
counts as a miss, so this is a lower bound on plan agreement.

### 2b. Plan validity and optimality in the real engine

**Question.** When the twin proposes several routes to the goal, is its
chosen (shortest-in-twin) plan valid in the real game, and is it the best
of the candidates?

**Method.** For each completed level of the 23 winning runs, branch from
the verified state h = min(6, segment length) submitted actions before the
level completed, so a full plan to the goal is within the planner's range
(planning whole levels from their start is out of range for most levels;
the agent itself plans in segments). Chosen plan: BFS shortest inside the
twin (20 s cap). Alternatives: BFS re-run with the first action forced to a
different move (up to 8 firsts, 6 s each), keeping the 5 shortest distinct
alternatives; alphabet: the run's simple actions, the executed tail's
clicks, and up to 6 distractor clicks from the same level (cap 16).
Every candidate is then executed in the real engine from a deep-copied
snapshot (valid = the level completes by the end of the plan), and the true
shortest completion is searched in the engine itself (BFS over deep-copied
engine states, 4,000 nodes, 25 s, depth cap chosen+2).

![Plan choice](plan_choice/fig_plan_choice.png)

*Left, the twin's chosen plan executed in the real engine: valid vs
invalid, and for valid plans the realized cost minus the engine's true
shortest ("n.d." = true shortest not determined within search caps).
Right, levels where alternative candidate plans existed: is the chosen plan
also the best one when everything is executed in the engine?*

**Results.** Of 166 completed levels, the twin produced a full endgame plan
on 102 (61.4% coverage; the rest are planner "none"/wall-cap at this
horizon, concentrated in bp35, sb26, lf52). Two of the 102 were empty
plans, the twin's goal firing already at the branch state (a goal-overreach
symptom); of the 100 executed chosen plans, **82 completed the level in the
real engine (82%)**. Where the
engine-side BFS certified a true shortest (80 levels), the chosen plan
matched it exactly on **78 (97.5%)**, with one +2 and one +3 exception
(both su15); mean realized gap 0.06 actions. On the 44 levels with at least
two executed candidates, the chosen plan was also the engine-best candidate
on 29 (65.9%); across the 8 levels where candidate quality strictly varied
on both sides, mean Kendall tau-b between twin-predicted and
engine-realized plan quality is 0.67.

The 18 invalid chosen plans are informative: wa30 (4 of its 5 planned
levels) and tn36 (all 3) dominate. wa30's lookup-table twin proposes
5-step plans where the engine's true shortest is 6, and tn36's
`goal_reached` accepts states the engine does not count as level
completions. Plan failure traces back to exactly the model pathologies
found in analysis 1, not to the planner.

**Limitations.** (1) Coverage is 61.4% of levels and the horizon is the
last 6 actions of each level; full-level planning is not claimed. (2)
"True shortest" is certified only within the engine BFS caps (alphabet 16,
4,000 nodes, depth chosen+2); "n.d." means not determined, not
nonexistent. (3) Candidate sets average 2.0 plans per level, so rank
agreement rests on few levels (44 with rivals, 8 rankable); treat tau as
qualitative. (4) sc25 and sp80 (losses) are excluded; dc22 and tn36
contribute only levels inside their verified replay prefixes.

---

## 3. Compute: what the scores cost

**Question.** The benchmark scores only submitted actions; thinking is
free. What did each system actually spend?

**Method.** TWIN and the matched plain-Codex ablation are recomputed from
their banked `result.json` files (token counts come from the agent session
rollouts; the same 25 games, the same base model, the only difference is
the TWIN harness). EWM (baseline1) per-game tokens and USD cost are the
published run's, from `website/data.json`; they are not recomputable here.
All mean scores are re-derived from per-level actions with the validated
benchmark formula (`paper/opine_ref.py`). OPINE-World publishes no token
counts and is therefore absent from token figures.

![Compute Pareto](compute/fig_compute_pareto.png)

*Benchmark score vs tokens per game (log x). Small dots are single games,
large markers sit at each system's campaign mean, thin lines connect the
same game's TWIN and EWM runs. TWIN reaches 93.3 on 2.60B total tokens;
EWM reaches 63.8 on 20.0B (7.7x more); the same agent without the twin
harness (ablation) spends 1.06B for 61.2. TWIN uses fewer tokens than EWM
on 24 of 25 games (exception: ka59).*

**Results.**

| System | Score | Won | Levels | Tokens | Wall | Scored actions | Tokens/action |
|---|---|---|---|---|---|---|---|
| TWIN | **93.3** | 23/25 | 179/183 | **2,600,484,036** (2.60B) | 91.4 h | 11,614 | 223,909 |
| ablation (same agent, no twin) | 61.2 | 13/25 | 147/183 | 1,063,275,065 (1.06B) | 43.3 h (24 games) | 22,224 | 47,843 |
| EWM (published run) | 63.8 | 14/25 | 146/183 | 20,044,893,221 (20.0B) | n/a | 28,035 | 714,995 |

The token story is asymmetric in both directions. Against EWM: 7.7x fewer
tokens for 29.5 more score points, fewer tokens on 24 of 25 games, and the
published EWM run cost $13,300 (sum of its per-game costs, $23 to $2,079).
Against the ablation: TWIN spends 2.4x the tokens of the same agent without
the harness and 4.7x the tokens per scored action (223,909 vs 47,843), and
that extra thinking buys 32.1 score points while taking roughly half the
scored actions (11,614 vs 22,224). The spend follows
difficulty, not size: ka59 alone burns 625.3M tokens, 24.0% of the campaign
for 9.8% of its actions, and the per-game range spans 5.1M (sb26) to 625.3M.
98.16% of TWIN's tokens are cached-context reads (47.8M non-cached), which
is what makes the long validate-plan-act loops affordable.

![Per-game tokens](compute/fig_tokens_pergame.png)

*Tokens per game, log scale, sorted by TWIN spend. ka59 is the only game
where TWIN out-spends EWM.*

![Intensity](compute/fig_intensity.png)

*Left, tokens per scored action (bars: campaign aggregate; dots: games).
Right, wall hours per game for the two runs executed here (the published
EWM run's wall clock is not available; the ablation is missing one game's
timing, sp80).*

Per game:

| game | TWIN tok | TWIN score | abl. tok | abl. score | EWM tok | EWM score | EWM $ |
|---|---|---|---|---|---|---|---|
| ar25 | 24.5M | 100.0 | 9.0M | 100.0 | 74.8M | 100.0 | 51 |
| bp35 | 161.8M | 100.0 | 81.7M | 2.5 | 3,027.8M | 17.3 | 2079 |
| cd82 | 34.9M | 100.0 | 5.3M | 98.3 | 189.1M | 100.0 | 128 |
| cn04 | 97.3M | 100.0 | 12.2M | 100.0 | 433.1M | 100.0 | 293 |
| dc22 | 269.4M | 97.1 | 58.2M | 55.5 | 582.5M | 36.4 | 383 |
| ft09 | 16.8M | 100.0 | 17.4M | 54.8 | 153.9M | 95.1 | 109 |
| g50t | 115.5M | 90.2 | 86.3M | 33.7 | 225.9M | 100.0 | 157 |
| ka59 | 625.3M | 73.3 | 25.5M | 52.9 | 471.2M | 63.0 | 309 |
| lf52 | 46.1M | 100.0 | 134.2M | 12.4 | 2,578.8M | 34.9 | 1638 |
| lp85 | 27.0M | 100.0 | 21.0M | 82.0 | 205.1M | 100.0 | 137 |
| ls20 | 191.9M | 100.0 | 48.6M | 9.9 | 630.3M | 98.3 | 420 |
| m0r0 | 77.3M | 100.0 | 9.6M | 100.0 | 1,702.4M | 71.6 | 1089 |
| r11l | 34.5M | 100.0 | 47.6M | 58.4 | 123.5M | 74.3 | 91 |
| re86 | 98.7M | 100.0 | 24.7M | 99.9 | 407.4M | 26.4 | 262 |
| s5i5 | 94.0M | 100.0 | 11.2M | 100.0 | 392.2M | 0.7 | 265 |
| sb26 | 5.1M | 100.0 | 3.4M | 86.8 | 27.1M | 100.0 | 23 |
| sc25 | 18.8M | 32.7 | 23.1M | 44.8 | 407.8M | 20.1 | 277 |
| sk48 | 145.2M | 87.2 | 144.1M | 7.3 | 3,001.1M | 30.2 | 1927 |
| sp80 | 206.6M | 82.1 | 23.5M | 3.7 | 221.3M | 5.5 | 158 |
| su15 | 48.5M | 100.0 | 49.2M | 37.7 | 1,222.4M | 88.7 | 844 |
| tn36 | 102.8M | 69.7 | 29.6M | 26.0 | 417.2M | 26.2 | 293 |
| tr87 | 61.2M | 100.0 | 18.9M | 88.1 | 125.9M | 86.3 | 88 |
| tu93 | 61.4M | 100.0 | 10.3M | 98.4 | 276.3M | 100.0 | 209 |
| vc33 | 11.3M | 100.0 | 7.5M | 100.0 | 937.5M | 19.4 | 654 |
| wa30 | 24.4M | 100.0 | 161.3M | 77.2 | 2,210.3M | 100.0 | 1416 |

**Limitations.** (1) EWM numbers are the published run's own accounting;
token-counting methodology may differ from the codex session rollouts used
for TWIN and the ablation, so cross-system token ratios are indicative, not
audited. (2) The ablation's sp80 run lacks a wall-clock entry (timing
covers 24 of 25 games). (3) TWIN token counts include cached-context reads
(98.16% of the total); the non-cached spend is 47.8M tokens, and which
accounting EWM's 20.0B uses is not stated in our source. (4) OPINE-World is
absent from all token comparisons (no published counts).

---

## Discrepancies

Recomputed values that do not match the frozen paper text. Following the
house rule, neither side is silently chosen; the paper numbers are listed
next to what the banked artifacts yield today. The likely cause for most is
that the paper froze an earlier bank state (ft09 and ls20 were rebaselined
after the freeze; `paper/figures/_review_stats.txt` already ends with a
failing self-check against the same printed values).

| # | Claim | Paper (frozen) | Recomputed from golden/ |
|---|---|---|---|
| 1 | TWIN total tokens | 2.58B | 2,600,484,036 (2.60B) |
| 2 | TWIN wall clock | 89.4 h | 91.44 h |
| 3 | Online prediction totals | 8,812 of 11,027 | 8,528 of 10,739 (by submission; 8,532 of 10,744 by receipt events, matching `_review_stats.txt`) |
| 4 | First-seen exact | 79.0% (8,210 of 10,392) | 79.7% (7,944 of 9,962) |
| 5 | Recurring-pair exact | 94.8% (602 of 635) | 75.2% (584 of 777). Direction flips; beyond bank drift, the paper's recurrence definition may differ. Needs an authorial call before either number is printed again. |
| 6 | Probe actions | 994 | 817 |
| 7 | Ablation mean score / levels | 61.1 / 148 levels | 61.2 / 147 levels (rescored via `opine_ref.score` from `website/data.json` per-level rows) |
| 8 | `website/showcase.json` sk48 replay row | 728/744 | 744/744 (the banked sk48 model replays its log exactly; the website bake looks stale) |

Verified as matching: TWIN mean score 93.3 (re-derived per level), 23/25
games and 179/183 levels, tokens per scored action "roughly 225,000"
(223,909), per-game token range 5.1M to 625M, ka59 at 24% of campaign
tokens, EWM 63.8 with 20.0B tokens and $13,300 published cost, ablation
1.06B tokens, TWIN cheaper than EWM on 24 of 25 games.

---

## Inventory

```
experiment/
  common.py                     shared: run loading, staged model execution,
                                verified engine replay, branching, au.plan mirror
  world_model_accuracy/
    run_world_model_accuracy.py -> results.json
    make_wm_figures.py          -> fig_wm_accuracy.{pdf,png}
  plan_choice/
    run_plan_recovery.py        -> results_recovery.json
    run_plan_choice.py          -> results_choice.json
    make_plan_figures.py        -> results.json (merged),
                                   fig_plan_recovery.{pdf,png},
                                   fig_plan_choice.{pdf,png}
  compute/
    run_compute.py              -> results.json
    make_compute_figures.py     -> fig_compute_pareto.{pdf,png},
                                   fig_tokens_pergame.{pdf,png},
                                   fig_intensity.{pdf,png}
```

Figure palette (`#2077B4` TWIN, `#e2a029` EWM, `#7f5ab6` ablation) passes
the color-vision-deficiency checks of the repo's figure conventions; the
amber's low surface contrast is relieved by direct labels and the tables
above.
