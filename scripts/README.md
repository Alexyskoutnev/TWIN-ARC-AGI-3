# scripts/

Helpers for multi-game runs. Run them from the repository root.

| File | What it does |
|---|---|
| `run/twin_guarded.sh` | Launches one Codex run per named game, in parallel, each under a stall guard: `scripts/run/twin_guarded.sh vc33 ft09`. A run that goes 40 minutes without a game step is killed and started fresh. A game is also relaunched when its run ends without a full clear, or when the agent used web search, up to three attempts in all. Runs are written to `runs/twin-finish/`. With no arguments it runs `sc25 sp80 tn36`. |
| `run/fleet_status.py` | Scans one or more run roots, writes a status table to `STATUS.md` in each, and prints any alerts: `uv run python scripts/run/fleet_status.py runs/twin-finish`. `--watch SECONDS` repeats it. |
| `run/render_twin.py` | Renders a run's twin next to the logged game frames. `diff` shows one step, `dream` lets the twin step forward on its own, `ablate` removes a learned rule. Pass `--run <run folder>`. |

Settings the guard reads from the environment: `STALL_S` (seconds without a game step before a run is killed, default 2400) and `ARC_CLI_TURN_TIMEOUT` (the guard raises it to 2400 unless you set it; the harness default is 900).
