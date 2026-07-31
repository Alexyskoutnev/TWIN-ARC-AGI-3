#!/bin/bash
# Guarded TWIN launcher — the cheapest OPINE-World-inspired fix: a STALL GUARD.
#
# OPINE-World (App A.4) never lets synthesis thrash or hang: a stall guard stops a
# run that stops making progress. TWIN had none — sk48 froze at step 1294 for ~2h
# with the process alive and no recovery, blocking the whole set. This wraps each
# run in a watchdog: if state/turn.json goes STALL_S seconds without a new tick, the
# hung process is killed and the env is retried FRESH (up to MAXATT). No change to
# core twin. Completed web-clean runs are auto-banked to golden by the running
# overnight banker.
#
# Default targets = the envs where OPINE-World beat TWIN outright (they cleared, we
# didn't): sc25, sp80, tn36.
#
#   scripts/run/twin_guarded.sh             # sc25 sp80 tn36
#   scripts/run/twin_guarded.sh sk48 ka59   # any envs
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
export TELL_RUNS_DIR=runs/twin-finish
GAMES="${*:-sc25 sp80 tn36}"
STALL_S="${STALL_S:-2400}"  # 40 min with no game step = truly hung -> kill + retry.
                            # (The submit bridge returns control to the agent at 150s,
                            # so long silences are deep thinking, not a stuck process;
                            # a 900s window killed healthy runs mid-deliberation.)
export ARC_CLI_TURN_TIMEOUT="${ARC_CLI_TURN_TIMEOUT:-2400}"   # harness turn timeout, aligned
MAXATT=3             # fresh retries per env
POLL=30              # watchdog poll interval (s)
LOG="$TELL_RUNS_DIR/guarded.log"
mkdir -p "$TELL_RUNS_DIR"
say(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

# Some games land in runs/twin-finish/<g>/ (no version-hash suffix, e.g. ls20),
# so match both <g>-<hash>/ and <g>/ — a bare-dir game otherwise looks
# permanently stalled and gets its healthy run killed.
newest_turn(){ local f; f=$(ls -t runs/twin-finish/$1*/*/state/turn.json 2>/dev/null | head -1)
  [ -n "$f" ] && stat -f %m "$f" 2>/dev/null || echo 0; }
latest_run(){ dirname "$(ls -t runs/twin-finish/$1*/*/result.json 2>/dev/null | head -1)" 2>/dev/null; }
# Match real web_search tool-use EVENTS only ("type":"web_search…), not the
# codex >=0.144 deprecation notice whose message text contains `web_search`.
web_used(){ local n; n=$(grep -ac '"type":"web_search' "$1/agent.log" 2>/dev/null || echo 0); [ "${n:-0}" -gt 0 ] 2>/dev/null; }
run_won(){ local d; d=$(latest_run "$1"); [ -z "$d" ] && return 1
  python3 -c "import json,sys;d=json.load(open('$d/result.json'));sys.exit(0 if (d.get('levels_completed') or 0)==(d.get('win_levels') or -9) else 1)" 2>/dev/null; }


run_guarded(){ local g="$1" att=0
  while [ "$att" -lt "$MAXATT" ]; do
    att=$((att+1)); local t0; t0=$(date +%s)
    say "$g attempt $att/$MAXATT: launching fresh (first-contact; seeding disabled)"
    uv run twin play -p codex -g "$g" >> "$TELL_RUNS_DIR/${g}.log" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      sleep "$POLL"
      local nt now age; nt=$(newest_turn "$g"); now=$(date +%s)
      [ "$nt" -eq 0 ] && nt=$t0            # no turn.json yet: count from launch
      age=$(( now - nt ))
      if [ "$age" -gt "$STALL_S" ]; then
        say "$g STALL: ${age}s with no turn.json tick -> kill + retry"
        kill "$pid" 2>/dev/null; pkill -f "play -p codex -g $g" 2>/dev/null
        pkill -f "twin-finish/${g}[-/]" 2>/dev/null   # reap leaked codex children (cmdline holds the workspace path; [-/] avoids matching ${g}.log tails)
        sleep 3; break
      fi
    done
    wait "$pid" 2>/dev/null
    local d; d=$(latest_run "$g")
    if [ -n "$d" ] && web_used "$d"; then say "$g WEB-contaminated -> discard + retry"; continue; fi
    if run_won "$g"; then say "$g WON — banker will move it to golden. done."; return 0; fi
    say "$g attempt $att ended without a full clear (banker keeps best); retrying"
  done
  say "$g gave up after $MAXATT attempts"
}

say "=== twin_guarded start (pid $$): [$GAMES]  STALL_S=$STALL_S  MAXATT=$MAXATT ==="
for g in $GAMES; do run_guarded "$g" & sleep 5; done
wait
say "=== twin_guarded done ==="
