<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/figures/banner-dark.png">
  <img src=".github/figures/banner.png" width="44%" alt="TWIN: writes the game it plays">
</picture>

# TWIN: Playing an Unknown Game with a Test-Time Digital Twin

**AAAI 2027 · Main Track**<br>
Alexy Skoutnev<sup>4</sup> · Kirill Acharya<sup>1</sup> · Gaston Longhitano<sup>3</sup> · Madeleine Udell<sup>1</sup> · Kevin Ellis<sup>2</sup> · Iddo Drori<sup>4</sup><br>
<sub><sup>1</sup>Stanford University · <sup>2</sup>Cornell University · <sup>3</sup>University of Southern California · <sup>4</sup>Yeshiva University</sub>

[![AAAI 2027](https://img.shields.io/badge/AAAI%202027-Main%20Track-D4500F.svg)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2608.14490-b31b1b.svg)](https://arxiv.org/abs/2608.14490)
[![Site](https://img.shields.io/badge/site-arc--agi--3--twin-3E7DE8.svg)](https://arc-agi-3-twin.vercel.app)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A coding agent writes a world model of an unknown [ARC-AGI-3](https://arcprize.org/arc-agi/3) game as Python code,<br>
checks it against every move it has logged, rehearses its plan there for free,<br>
and only then plays for real, where every move is scored.<br>
<b>93.3 of 100 on the 25 public ARC-AGI-3 games.</b>

<img src=".github/figures/demo/twin-two-games-rehearse-play.gif" width="100%" alt="Two levels, each shown twice: first rehearsed in the twin, then played in the real game with the same moves">

<sub><b>Rehearse, then play.</b> Blue: the agent tries its route in the twin, where moves are free. Orange: it plays the same moves in the real game.</sub>

**[Watch all 25 runs, move by move](https://arc-agi-3-twin.vercel.app/#replay)** · [Paper](https://arxiv.org/abs/2608.14490) · [Run it](#quick-start) · [Cite](#citation)
</div>

## The idea

### The agent writes its world as a program

<p align="center">
  <img src=".github/figures/talk/idea.png" width="100%" alt="The real game on the left, the agent’s model.py in the middle with its two functions, and the twin on the right: a simulator the agent can plan in">
</p>

The agent watches an unknown game and writes it down as `model.py`: a simulator it can test and plan in.

### Each level is an unknown MDP: TWIN writes T and R as code

<p align="center">
  <img src=".github/figures/talk/rules-and-goal.png" width="100%" alt="Two rows. Transition, the world dynamics, is written as step(grid, action) -> grid and gets a label on every move. Reward, the sparse goal, is written as goal_reached(grid) -> bool and gets a label only on a win">
</p>

The agent is given neither function. It writes both, starting from an empty stub. No weights change.

## How it plays

### Check, plan, act

<p align="center">
  <img src=".github/figures/demo/twin-loop-check-plan-act.gif" width="100%" alt="Three panels on level 1 of ft09: check replays the past, plan rehearses three clicks in the twin, act plays them in the game">
</p>

1. **Check.** The twin must replay every logged move exactly before any real move is sent.
2. **Plan.** A search inside the twin finds a route to the goal, at no cost in real moves.
3. **Act.** The route is played one move at a time. The first mismatch stops it and repairs the code.

### It guesses the goal before the reward, then tests it

<p align="center">
  <img src=".github/figures/demo/twin-goal-guess.gif" width="100%" alt="The agent enlarges the clue over the board, writes its guess at the goal as code, and the level is won. Then a grid of 179 squares fills in, one per cleared level: 156 filled green and 23 outlined">
</p>

The game gives no reward until a level is won. The agent writes its guess as `goal_reached`, plays to that state, and the level ends. Its first guess was right on 156 of the 179 levels it cleared.

<details>
<summary><b>The full loop, as drawn in the paper (Figure 1)</b></summary>

<br>

<img src=".github/figures/fig_loop_v4.png" width="100%" alt="The TWIN loop: observe, write the twin, validate, explore, plan, execute checked">

<sub><b>The loop, drawn with real states from the game ft09.</b> Everything left of the scored boundary is free: writing the twin, replaying it over the whole log, diagnosing what blocks progress, and searching for a route. Only <code>ExecuteChecked</code> submits real actions, one at a time, halting the moment reality disagrees with the prediction.</sub>

</details>

### One run, start to finish

<p align="center">
  <img src=".github/figures/demo/twin-at-work-ft09.gif" width="100%" alt="One run of ft09: the scored game, the twin's frame for the same move, a tape with one mark per move, and TWIN's move count beside the human count">
</p>

`ft09`: the real game beside its twin. Blue marks a move the twin predicted exactly, orange one it got wrong and then repaired. All 6 levels in 80 moves; first-time human players took 208.

### TWIN explores only when it has no tested plan

<p align="center">
  <img src=".github/figures/demo/twin-all-25-runs.gif" width="88%" alt="Every scored move of all 25 runs, one row per game, blue for plan steps and dark for exploring moves">
</p>

Every move of all 25 runs, one row per game. Blue: a step of a plan tested in the twin. Dark: an exploring move. By the agent's own tag, 93% of its moves follow a tested plan.

## Results

### 93.3 of 100 on the 25 public ARC-AGI-3 games

<p align="center">
  <img src=".github/figures/demo/twin-results-wall.gif" width="58%" alt="The 25 games side by side, each ending with a check mark or a count of levels cleared">
</p>

23 of 25 games fully cleared, 179 of 183 levels. `sc25` stops at 3 of 6 levels and `sp80` at 5 of 6.

### One base model scores 8 to 93, depending on the harness

<p align="center">
  <img src=".github/figures/talk/same-model.png" width="100%" alt="Four bars on one base model: direct play 8, off-the-shelf Codex 61, Prime Agent 78, TWIN 93">
</p>

Only the harness changes.

### Without the twin, the same agent clears 10 fewer games

<p align="center">
  <img src=".github/figures/talk/ablation.png" width="100%" alt="Codex against TWIN in three charts: score 61 and 93, games cleared 13 and 23, moves played 22.2k and 11.6k">
</p>

Switching the TWIN harness on adds 32 points and nearly halves the moves.

### TWIN searches in the twin, so it plays fewer real moves

<p align="center">
  <img src=".github/figures/talk/fewer-moves.png" width="100%" alt="A person needs 100 scored moves where TWIN needs 61, because its search happens in the twin. On 158 of the 179 levels it clears, TWIN uses fewer moves than people">
</p>

Like model-based RL, TWIN spends compute in a model to save real moves.

<details>
<summary><b>The exact numbers</b></summary>

<br>

All 25 public games, 183 levels, one scored run per game, no parameter search. The score is the benchmark's action-efficiency metric: `min(1.15, (human/agent)^2)` per cleared level, weighted by level index, capped by completion. Clearing every level at a first-time human player's pace or better gives 100, and a faster level can make up for a slower one.

| System | Base model | Score (/100) | Games won | Levels cleared |
|---|---|:---:|:---:|:---:|
| **TWIN** | GPT-5.6 Sol | **93.3** | **23 / 25** | **179 / 183** |
| Prime Agent | GPT-5.6 Sol | 78.3 | not reported | 164 / 183 |
| EWM | GPT-5.5 | 63.8 | 14 / 25 | 146 / 183 |
| Codex, TWIN harness off | GPT-5.6 Sol | 61.1 | 13 / 25 | 148 / 183 |
| Base model, played directly | GPT-5.6 Sol | 7.8 | 1 / 25 | not reported |

- **The ablation.** The Codex row keeps the identical agent, base model, file bridge and sandbox, with the whole TWIN harness disabled. The difference is 32.2 points. TWIN matches or beats it on 24 of 25 games.
- **Direct play.** 7.8 is the leaderboard's published score for the base model, not rerun here. OpenAI's own published runs of the same model report 13.3, and 38.3 with retained reasoning and history compaction (Table 6 of the paper).
- **Not in this table.** Table 1 of the [paper](https://arxiv.org/abs/2608.14490) has the full comparison, including systems built on other base models. The paper also notes two higher results on these games: Prime Agent with Claude Opus 5 scores 95.5, and Schema self-reports 98.98 with a best-of-two-models fallback per game.

<p align="center">
  <img src=".github/figures/fig_parity.png" width="88%" alt="TWIN's action count divided by the human action count, one bar per cleared game">
</p>

On the 23 games it wins, TWIN uses 0.61x as many actions as the human reference, and only tn36 (1.5x) and ka59 (1.6x) sit above parity. On the thirteen games of the paper's action comparison, which every system in that comparison fully clears, TWIN spends 3,357 scored actions against 5,381 for EWM and 7,485 for humans.

</details>

<details>
<summary><b>Full per-game results (all 25 games)</b></summary>

<br>

act = scored actions, lvl = levels cleared. Every system is scored against the same published human baselines. Codex is the harness-off ablation. Of the systems with per-game results, only TWIN clears bp35, lf52, and sk48. Source: Table 7 of the paper.

| Game | Human act | TWIN act | TWIN lvl | TWIN | EWM | Codex |
|---|---:|---:|:---:|---:|---:|---:|
| `ar25` | 748 | 254 | 8/8 | 100.0 | 100.0 | 100.0 |
| `bp35` | 651 | 529 | 9/9 | 100.0 | 17.3 | 2.5 |
| `cd82` | 171 | 93 | 6/6 | 100.0 | 100.0 | 98.3 |
| `cn04` | 789 | 261 | 6/6 | 100.0 | 100.0 | 100.0 |
| `dc22` | 1,228 | 1,219 | 6/6 | 97.1 | 36.4 | 55.5 |
| `ft09` | 208 | 80 | 6/6 | 100.0 | 95.1 | 54.8 |
| `g50t` | 879 | 577 | 7/7 | 90.2 | 100.0 | 33.7 |
| `ka59` | 730 | 1,138 | 7/7 | 73.3 | 63.0 | 52.9 |
| `lf52` | 1,339 | 829 | 10/10 | 100.0 | 34.9 | 12.4 |
| `lp85` | 388 | 104 | 8/8 | 100.0 | 100.0 | 82.0 |
| `ls20` | 776 | 515 | 7/7 | 100.0 | 98.3 | 9.9 |
| `m0r0` | 1,107 | 236 | 6/6 | 100.0 | 71.6 | 100.0 |
| `r11l` | 233 | 85 | 6/6 | 100.0 | 74.3 | 58.4 |
| `re86` | 1,255 | 750 | 8/8 | 100.0 | 26.4 | 99.9 |
| `s5i5` | 638 | 348 | 8/8 | 100.0 | 0.7 | 100.0 |
| `sb26` | 213 | 137 | 8/8 | 100.0 | 100.0 | 86.8 |
| `sc25` | 350 | 701 | 3/6 | 32.7 | 20.1 | 44.8 |
| `sk48` | 1,070 | 752 | 8/8 | 87.2 | 30.2 | 7.3 |
| `sp80` | 518 | 1,037 | 5/6 | 82.1 | 5.5 | 1.5 |
| `su15` | 361 | 129 | 9/9 | 100.0 | 88.7 | 37.7 |
| `tn36` | 317 | 475 | 7/7 | 69.7 | 26.2 | 26.0 |
| `tr87` | 414 | 162 | 6/6 | 100.0 | 86.3 | 88.1 |
| `tu93` | 462 | 236 | 9/9 | 100.0 | 100.0 | 98.4 |
| `vc33` | 447 | 243 | 7/7 | 100.0 | 19.4 | 100.0 |
| `wa30` | 1,843 | 724 | 9/9 | 100.0 | 100.0 | 77.2 |
| **mean / total** | | | **179/183** | **93.3** | **63.8** | **61.1** |

</details>

## Evaluation integrity

<p align="center">
  <img src=".github/figures/demo/twin-starts-empty.gif" width="100%" alt="One game, cn04, beside its twin. The twin starts with no rules and is written as the game is played. Beside it, three lines: not memorized, no web access, no game-specific rules">
</p>

The twin starts empty and is written as the game is played.

- **Not memorized.** Played directly, the same base model scores 7.8.
- **No web access.** Web search is disabled.
- **No game-specific rules.** One harness plays all 25 games through the game's own interface: five buttons and a click.
- **Audited.** `twin/integrity.py` scans every transcript and agent log. A read of the game source invalidates the run.

## What we found

### The goal is harder to learn than the rules

<p align="center">
  <img src=".github/figures/talk/goal-labels.png" width="100%" alt="In bp35 the rules get 529 labels, one per move, and the goal gets 9, one per win. Over all 25 games it is 11.6k labels for the rules and 179 for the goal, 65 to 1">
</p>

Every move tests the rules. Only a win tests the goal.

### Both unfinished games stall on a single level

<p align="center">
  <img src=".github/figures/talk/unfinished.png" width="100%" alt="sc25 clears 3 of 6 levels and spends 647 moves on level 4. sp80 clears 5 of 6 and spends 928 moves on level 6">
</p>

Next steps: better goal guesses, and tracking state that changes over time.

### TWIN learns during play by editing its code

<p align="center">
  <img src=".github/figures/talk/learns-by-editing.png" width="100%" alt="In ft09 the share of exact predictions drops when a new level brings new rules, then recovers. Over all 25 games 1 move in 5 is mispredicted then repaired, 31 of 31 mistakes that came back were predicted right, and there are 0 weight updates">
</p>

An edit must replay the whole log before the twin is used, which guards against forgetting.

<details>
<summary><b>More results: generalization and cost</b></summary>

<br>

<p align="center">
  <img src=".github/figures/talk/other-results.png" width="100%" alt="Three cards: 79% of moves new to that position are predicted exactly, 71% of the moves beyond people’s came from 5 of 179 levels, and 224k tokens are processed per real move">
</p>

**Does the twin really learn the game?**

Replay validation cannot tell a general model from a memorized one. The test runs after the fact: at states the agent visited, apply actions it never took there, and compare the final twin with the real engine cell by cell. No agent saw ground truth during play.

<p align="center">
  <img src=".github/figures/fig_wm_accuracy.png" width="88%" alt="World-model accuracy per game and pooled over all 25 games">
</p>

<p align="center"><sub>Left, one row per game. Open circle: how often the twin's prediction was exact during the run, one prediction before every action. Filled circle: how often the final twin is exact on state-action pairs it never saw.<br>
Right: the same measurements pooled over all 25 games. Figure 4 of the paper.</sub></p>

- **The final twins predict 70.1% of never-taken actions exactly.** The spread matters more than the mean. tu93's twin generalizes at 98.8%. wa30's twin replays its own log and knows almost nothing off it (9.9%). Both score 100.0, which is why the off-log number is worth measuring.
- **The goal is the weaker half.** The agent-written `goal_reached` accepts 646 states, and 138 of them are real level wins. The first goal guess for a level is right on 87.2% of cleared levels, and a wrong one costs real moves.
- **What this test does not show.** Every test starts from a state the agent visited and uses an action type or click position seen in that run. It measures generalization near the agent's experience, not on arbitrary states.

<details>
<summary><b>The measurements</b></summary>

<br>

| Measurement | Tests | Exact frames | Cell match |
|---|---:|---:|---:|
| Final twin replays its recorded transitions | 11,314 | 99.4% | 0.9996 |
| Final twin vs engine, pairs the agent saw | 2,354 | 98.9% | 0.9985 |
| Final twin vs engine, **pairs it never saw** | 20,790 | **70.1%** | 0.9956 |
| Tests that cross a level or game boundary | 98 | 16.3% | 0.9014 |

A frame counts as exact only when all 4,096 cells match. Cell match is inflated by unchanged background, so read the exact-frame column.

During play, the twin's prediction, committed before each action, is exact 79.4% of the time (8,532 of 10,744). On pairs it sees for the first time it is exact on 79.0%.

</details>

**Cost**

| System | Score | Levels | Tokens | Scored actions | Tokens/action |
|---|---:|---:|---:|---:|---:|
| TWIN | 93.3 | 179/183 | 2.60B | 11,614 | 224k |
| Codex, TWIN harness off | 61.1 | 148/183 | 1.06B | 22,224 | 48k |
| EWM (published run) | 63.8 | 146/183 | 20.0B | 28,035 | 715k |

- 2.60B processed tokens over 91.4 hours for the 25 runs. Cached reads are over 98% of the tokens.
- Against EWM: 7.7x fewer tokens for 29.5 more points. Against its own ablation: 2.4x the tokens, half the scored actions, 32 more points.
- The paper reports tokens and hours, not dollars.

</details>

## Lessons for building agents

<p align="center">
  <img src=".github/figures/talk/lessons.png" width="100%" alt="Three cards: couple the agent to a mutable world model, enforce hard constraints on the dynamics, a world model is an extra sense">
</p>

## Quick start

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). No GPU: the model runs remotely through the Codex CLI.

First, an install check with no API key and no model. A random agent plays one game and saves a GIF:

```bash
git clone https://github.com/Alexyskoutnev/TWIN-ARC-AGI-3.git
cd TWIN-ARC-AGI-3
uv sync
uv run twin fetch-games
uv run twin play -p randomwalk -g ft09 --render ft09.gif
```

`fetch-games` downloads a community-hosted game set (MIT, [theredbluepill/arc-interactive](https://github.com/theredbluepill/arc-interactive)). The games are Python programs, so playing one runs that code on your machine. The set has three of the paper's 25 games (`ft09`, `ls20`, `vc33`), possibly in older versions.

Then run TWIN on one game, with the [Codex CLI](https://github.com/openai/codex) installed and logged in:

```bash
uv run twin play -p codex -g ft09
```

- **Model.** The one pinned in your Codex config. The paper used GPT-5.6 Sol.
- **Time.** A run is long: the paper's ft09 run took 1.3 hours and 16.8M processed tokens.
- **All 25 games.** Set `ARC_API_KEY` ([get a key](https://docs.arcprize.org/api-keys)).
- **Other agents.** `-p claude-code` runs the same harness with Claude Code. The paper's numbers are Codex only.

<details>
<summary><b>What a run writes</b></summary>

<br>

Each run gets its own folder, `runs/<game>/<timestamp>_<policy>_<model>/`:

| File | What it is |
|---|---|
| `replay.html` | The run, move by move: frames, the agent's notes, and every change to the twin. Rebuilt after every move while the run is live. |
| `model.py` | The twin the agent wrote |
| `result.json` | Score, actions per level, tokens, and the integrity verdict |
| `trajectory.gif` | The game frames as a GIF |
| `transitions.jsonl` | Every frame, action and next frame the agent saw |
| `transcript.jsonl`, `agent.log` | The agent's full trace, which the integrity audit scans |

To rebuild `replay.html` for a finished run: `uv run twin replay-detail runs/<game>/<run folder>`.

</details>

<details>
<summary><b>More commands and settings</b></summary>

<br>

```bash
uv run twin list                 # the agents ("policies") you can run
uv run twin games                # the games you can play
uv run pytest                    # offline unit tests for the agent bridge
```

Registered policies are `codex`, `claude-code`, `explore`, and `randomwalk`. `explore` and `randomwalk` need no model access. `--max-steps N` overrides the default budget of twice the game's published human baseline, and `--memory-from <run-dir>` seeds from a previous run's twin.

| Variable | Default | Purpose |
|---|---|---|
| `TELL_RUNS_DIR` | `runs` | where run directories are written |
| `ARC_CODEX_BIN` / `ARC_CLAUDE_BIN` | `codex` / `claude` | agent binaries |
| `ARC_CODEX_MODEL` / `ARC_CLAUDE_MODEL` | `''` / `fable` | model slug |
| `ARC_CLI_EFFORT` | `xhigh` | reasoning effort |
| `ARC_CLI_TURN_TIMEOUT` | `900` | seconds to wait for the agent's next action |
| `ARC_CLI_MAX_RESPAWNS` | `50` | CLI relaunches with a RESUME prompt |
| `ARC_CLI_MINIMAL` | unset | ablation: bare `play.py`, no world-model gate |
| `ARC_CLI_BRIEF_FILE` | unset | override the agent brief |

The Codex path needs `codex` on PATH and logged in. The model comes from your `~/.codex/config.toml` pin. The spawn runs under a workspace-only, network-off sandbox profile that is preflighted before play.

</details>

## Reproduce the paper

The [project site](https://arc-agi-3-twin.vercel.app/#replay) replays all 25 scored runs action by action. This repository holds the harness. The run folders themselves (transcripts, agent logs, learned twins) are not included.

<details>
<summary><b>Rerun a game, the ablation, or many games</b></summary>

<br>

**Rerun a game.** Use the quick-start command with Codex pinned to GPT-5.6 Sol. The paper ran Codex CLI 0.144.6. The code's defaults are the paper's settings (Table 10): planning to depth 8 and 20,000 nodes, goal search to depth 14 and 30,000 nodes, a budget of twice the game's human action count, a 900 s turn timeout, and at most 50 relaunches.

**Rerun the ablation.** The 61.1 row is the same agent and sandbox with the harness disabled:

```bash
ARC_CLI_MINIMAL=1 ARC_CLI_BRIEF_FILE=twin/cliagent/plain_brief.md \
  TELL_RUNS_DIR=runs/plain uv run twin play -p codex -g ft09
```

**Run many games.** The helpers used for the 25-game run:

```bash
scripts/run/twin_guarded.sh <games...>             # one run per game under a stall guard
uv run python scripts/run/fleet_status.py <roots>  # writes STATUS.md into each run root
```

The guard kills a run that goes 40 minutes without a game step and starts it fresh. It also relaunches a game whose run ends without a full clear, up to three attempts, and it raises the turn timeout to 2,400 s. See [`scripts/README.md`](scripts/README.md).

**What to expect.**

- **Not the same run.** The hosted model exposes no seed, so a rerun will not repeat the paper's actions or token counts. The paper's evidence is each run's audit trail: every scored action carries a prediction recorded before it was sent.
- **A lower printed score.** `result.json` reports `rhae_total` on a 0 to 1 scale and caps each level at 1.0. The benchmark caps a level at 1.15, so its score for the same run can be higher. The paper reports the benchmark's score.
- **The audit.** Every run ends with the check described under [Evaluation integrity](#evaluation-integrity).

</details>

<details>
<summary><b>Repository layout</b></summary>

<br>

```
twin/
  cli.py             the `twin` command
  arc.py             game wrapper and scoring
  cliagent/          the harness: agent brief, submit gate, Codex and Claude Code drivers
  twin/prompts.py    arc_utils, the tools the agent calls: validate, plan, explore
  agent/             the per-run workspace and sandbox
  integrity.py       post-run audit of what the agent read
  replay_detail.py   builds replay.html
scripts/run/         helpers for multi-game runs
tests/               offline unit tests
```

</details>

## Limitations

- **Deterministic grid worlds.** Replay validation assumes deterministic dynamics and certifies only the logged transitions.
- **One frame of context.** `step` reads a single grid, so mechanics driven by history the grid does not show are out of scope.
- **Fixed search budgets.** A goal beyond the search horizon goes unfound.
- **One run per game.** Every number here comes from a single scored run of each of the 25 games, so per-game variance is not measured. The hosted model exposes no seed.
- **Compute.** The action efficiency is paid for in tokens: 2.4x the ablation's total.

## Citation

```bibtex
@inproceedings{skoutnev2027twin,
  title         = {{TWIN}: Playing an Unknown Game with a Test-Time Digital Twin},
  author        = {Skoutnev, Alexy and Acharya, Kirill and Longhitano, Gaston and Udell, Madeleine and Ellis, Kevin and Drori, Iddo},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year          = {2027},
  eprint        = {2608.14490},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```

Accepted at AAAI 2027 (main track). The preprint is [arXiv:2608.14490](https://arxiv.org/abs/2608.14490). GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).
