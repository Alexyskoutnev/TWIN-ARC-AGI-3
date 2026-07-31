# Solve this game, end to end

You are playing an UNKNOWN multi-level grid puzzle game. No rules are given —
figure them out by playing. Solve every level in as few actions as possible.
Only submitted actions count against you; looking and thinking are free.

## Rules of engagement (important)
- Solve the game USING ONLY what you observe in the frames. Do NOT use web
  search, do NOT look anything up online, do NOT fetch any URL. This is a
  closed-book test — any online lookup INVALIDATES the run. Reason from the
  pixels alone.

## See the game
- `frames/latest.json` — current 64x64 grid (rows of integer color codes 0-15).
- `frames/prev.json` — previous grid. `frames/latest.png` — rendered image.
- `state/turn.json` — {"step","levels_completed","win_levels","state","available_actions","done"}.

## Act
- `python3 play.py ACTION6:x,y "why"` — submit one action, prints what changed.
  ACTION6:x,y clicks the cell at column x, row y. ACTION1..ACTION5 are the other
  actions (discover what each does by trying).

Look at the frame, decide the best action, submit it, observe the result, repeat
until every level is solved. That's the whole job — from the frames alone.
