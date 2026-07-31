# scripts/

One file, one job, grouped by purpose. Everything runs from the repo root and
is CWD-independent (each script cd's to the root itself).

## `run/` — launching and watching runs
| file | job |
|---|---|
| `twin_guarded.sh` | THE launcher: one stall-guarded run per named env, in parallel (`scripts/run/twin_guarded.sh vc33 ft09`); 40-min watchdogs by default |
| `fleet_status.py` | one-shot (or `--watch`) fleet status table over runs/ roots |
| `render_twin.py` | render a run's twin: dream / diff / ablate frames |

## `golden/` — banking runs + the dashboard
| file | job | who calls it |
|---|---|---|
| `update_golden.py` | manual golden banking: sync complete, web-clean, audited runs into golden/, then regen | manual |
| `overnight_banker.sh` | the same loop as a daemon: every 3 min bank + regen reports/site + commit/push | daemon (campaign) |
| `recover_codex_tokens.py` | backfill token counts into result.json | update_golden, banker |
| `golden_report.py` | golden/runs/index.html dashboard + aggregate report | update_golden, banker |

## `site/` — baking the public website
| file | job | who calls it |
|---|---|---|
| `gen_site_data.py` | bake website/data.json (all systems, 25 games) | banker, site_sync, manual |
| `gen_site_showcase.py` | bake website/showcase.json + per-game replay JSONs | banker, site_sync |
| `gen_site_frames.py` | bake frame PNGs for the site | manual |
| `site_sync.sh` | watch the banker log; on new bank rebake site data + push | daemon (campaign) |

## `ground_truth/`
Verbatim game-source copies used by the integrity audit. Referenced by the
agent workspace deny-list (twin/agent/workspace.py) — leave in place, do not
move or rename.

Coupling note: `site/gen_site_data.py` scrapes the EWM tables out of
`golden/golden_report.py`'s *source text* — if you rename that file or its
table variables, update the scrape path too.
