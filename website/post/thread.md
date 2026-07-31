# TWIN launch thread

**1/**
Today, we are introducing TWIN: a coding agent that plays a game it has never seen by writing an executable copy of the game at test time. On the ARC-AGI-3 public set, TWIN lifts the same base model from 7 to 93.3 of 100. Self-reported. Thread.

**2/**
ARC-AGI-3 hides both the controls and the goal behind a 64 by 64 grid. Frontier models playing directly reach only 7 of 100, because every move goes into probing an environment they never model. The gap between reading a grid and modeling a grid is the whole opening.

**3/**
TWIN closes it with one loop. Observe a transition, write the game as model.py, validate it for free against every move seen, plan inside the copy with search, then execute under a halt-on-mismatch gate. Only verified plans and probes cost score. Everything else is free.

**4/**
The result: 23 of 25 games cleared, 179 of 183 levels, at 0.61x the human action budget across the 23 wins. Strip the harness off the same agent and it scores 61.1. The 32-point gap is the method, not the model. An unchecked good guess is still a guess.

**5/**
Why so sample-efficient? The coding agent is a prior over programs. It predicts 79.0 percent of first-seen state-action pairs exactly, and it infers the win condition zero-shot on 87 percent of levels, 156 of 179. The rest fall to goal search, which treats the objective as a revisable hypothesis.

**6/**
The two misses are honest and localized: sc25 and sp80 model the physics well and stall on an unfound goal. Every run is integrity-audited with web search disabled. Results are self-reported, not ARC Prize verified.

Read the post: https://twin-arc.vercel.app

Alexy Skoutnev
