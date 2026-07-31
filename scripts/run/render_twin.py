#!/usr/bin/env python3
"""Render an inferred twin (a run's model.py) in its own pixel space.

The twin's step()/goal_reached() emit color grids (0-15) just like the real
game, so we render them with the same twin.render.to_image and compare
against the logged reality in transitions.jsonl.

Three views:
  diff     one step: real prev | real next | TWIN predicted | per-cell diff
  dream    chain step() forward from ONE real frame (self-fed) vs reality
  ablate   handicap the twin (drop a learned rule) to visualize divergence

Ablations (honest "incomplete twin" — a rule removed from the FINAL model):
  none        the full learned twin
  noop        step() returns the grid unchanged (the Day-0 empty twin)
  nosucc      disable the observed next-level lookup (_observed_terminal_successor)
  reflection  disable the reflection orbit (if the model exposes _reflection_orbit)

Usage:
  python3 scripts/run/render_twin.py dream  --run "<run dir>" --start 0 --steps 12
  python3 scripts/run/render_twin.py diff   --run "<run dir>" --step 0
  python3 scripts/run/render_twin.py ablate --run "<run dir>" --step 0 \
          --ablations noop reflection none
  # --env ar25 auto-resolves the golden codex run if --run is omitted.
"""
from __future__ import annotations

import argparse
import base64
import glob
import html as _html
import importlib.util
import io
import json
import os
import sys

from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from twin.render import to_image  # noqa: E402


def resolve_run(env: str | None, run: str | None) -> str:
    if run:
        return run
    hits = glob.glob(os.path.join(REPO, "golden/runs/codex", env, "*", "replay.html"))
    if not hits:
        raise SystemExit(f"no golden codex run found for env {env!r}; pass --run")
    return os.path.dirname(hits[0])


def load_twin(run: str):
    """Import the run's model.py as an isolated module (run dir on sys.path)."""
    sys.path.insert(0, run)  # so `import arc_utils` inside model.py resolves
    spec = importlib.util.spec_from_file_location("twin_model", os.path.join(run, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_ablation(mod, kind: str):
    """Return a step(grid, action) callable with one rule removed."""
    if kind == "none":
        return mod.step
    if kind == "noop":
        return lambda grid, action: [row[:] for row in grid]
    if kind == "nosucc" and hasattr(mod, "_observed_terminal_successor"):
        mod._observed_terminal_successor = lambda grid, action, predicted: predicted
        return mod.step
    if kind == "reflection" and hasattr(mod, "_reflection_orbit"):
        mod._reflection_orbit = lambda points, mirrors: [set(points)]
        return mod.step
    return mod.step  # unknown/unsupported ablation -> full model


def load_transitions(run: str) -> list[dict]:
    p = os.path.join(run, "transitions.jsonl")
    return [json.loads(ln) for ln in open(p) if ln.strip()]


def gimg(grid, scale):
    return to_image(grid, scale=scale).convert("RGB")


def delta(a, b, scale):
    """green/dark = match, magenta = twin wrong."""
    h, w = len(a), len(a[0])
    im = Image.new("RGB", (w * scale, h * scale))
    px = im.load()
    for y in range(h):
        for x in range(w):
            col = (28, 28, 32) if a[y][x] == b[y][x] else (255, 0, 200)
            for dy in range(scale):
                for dx in range(scale):
                    px[x * scale + dx, y * scale + dy] = col
    return im


def match_pct(a, b):
    tot = len(a) * len(a[0])
    wrong = sum(a[y][x] != b[y][x] for y in range(len(a)) for x in range(len(a[0])))
    return 100 * (tot - wrong) / tot, wrong, tot


def strip(imgs, labels, title, scale):
    gap, top = 14, 30
    W = sum(i.width for i in imgs) + gap * (len(imgs) + 1)
    H = max(i.height for i in imgs) + top + 20
    c = Image.new("RGB", (W, H), (12, 12, 14))
    d = ImageDraw.Draw(c)
    d.text((gap, 9), title, fill=(235, 235, 235))
    x = gap
    for im, lab in zip(imgs, labels):
        c.paste(im, (x, top))
        d.text((x, top + im.height + 4), lab, fill=(185, 185, 195))
        x += im.width + gap
    return c


def cmd_diff(mod, trans, args, out):
    t = trans[args.step]
    prev, action, nxt = t["prev"], t["action"], t["next"]
    pred = mod.step([r[:] for r in prev], action)
    pct, wrong, tot = match_pct(pred, nxt)
    imgs = [gimg(prev, args.scale), gimg(nxt, args.scale), gimg(pred, args.scale),
            delta(pred, nxt, args.scale)]
    labs = ["real prev (input)", "real next (truth)", "TWIN predicted",
            "diff (magenta = wrong)"]
    title = f"{args.env or 'twin'}  step {args.step}  {action}   match {pct:.1f}%  ({wrong}/{tot})"
    path = os.path.join(out, f"diff_{args.step:03d}.png")
    strip(imgs, labs, title, args.scale).save(path)
    print(f"{path}  match={pct:.1f}%")


def cmd_dream(mod, trans, args, out):
    n = args.steps
    start = trans[args.start]["prev"]
    real = [start] + [trans[args.start + i]["next"] for i in range(n)]
    dream, g = [start], [r[:] for r in start]
    for i in range(n):
        g = mod.step([r[:] for r in g], trans[args.start + i]["action"])
        dream.append([r[:] for r in g])
    s = args.scale
    fr, fd = [gimg(x, s) for x in real], [gimg(x, s) for x in dream]
    fw, fh = fr[0].size
    gap, top, mid = 6, 34, 20
    W = len(fr) * (fw + gap) + gap
    H = top + fh + mid + fh + 10
    c = Image.new("RGB", (W, H), (12, 12, 14))
    d = ImageDraw.Draw(c)
    d.text((gap, 6), f"{args.env or 'twin'} dream rollout — {n} steps self-fed from ONE real frame "
           f"(never touches the game)", fill=(235, 235, 235))
    d.text((gap, top - 13), "REALITY (logged frames)", fill=(120, 200, 255))
    for i, im in enumerate(fr):
        c.paste(im, (gap + i * (fw + gap), top))
    d.text((gap, top + fh + 3), "TWIN DREAM (chained step)", fill=(255, 140, 220))
    for i, im in enumerate(fd):
        c.paste(im, (gap + i * (fw + gap), top + fh + mid))
    path = os.path.join(out, f"dream_{args.start:03d}_{n}.png")
    c.save(path)
    tot = sum(match_pct(a, b)[2] for a, b in zip(real, dream))
    wrong = sum(match_pct(a, b)[1] for a, b in zip(real, dream))
    print(f"{path}  cumulative match={100*(tot-wrong)/tot:.2f}%  ({wrong}/{tot})")
    gif = [gimg(x, s).resize((fw * 2, fh * 2)) for x in dream]
    gpath = os.path.join(out, f"dream_{args.start:03d}_{n}.gif")
    gif[0].save(gpath, save_all=True, append_images=gif[1:], duration=450, loop=0)
    print(gpath)


def cmd_ablate(mod, trans, args, out):
    t = trans[args.step]
    prev, action, nxt = t["prev"], t["action"], t["next"]
    imgs = [gimg(nxt, args.scale)]
    labs = ["real next (truth)"]
    for kind in args.ablations:
        fresh = load_twin(args.run)  # reimport so ablations don't stack
        step = apply_ablation(fresh, kind)
        pred = step([r[:] for r in prev], action)
        pct, _, _ = match_pct(pred, nxt)
        imgs.append(delta(pred, nxt, args.scale))
        labs.append(f"{kind}  ({pct:.0f}%)")
    title = f"{args.env or 'twin'}  step {args.step}  {action}   divergence by ablation (magenta = twin wrong)"
    path = os.path.join(out, f"ablate_{args.step:03d}.png")
    strip(imgs, labs, title, args.scale).save(path)
    print(f"{path}")


def _b64png(img):
    bio = io.BytesIO()
    img.save(bio, format="PNG", optimize=True)
    return base64.b64encode(bio.getvalue()).decode()


def _cells_changed(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        return 10 ** 9  # dimension change -> definitely a new level
    return sum(a[y][x] != b[y][x] for y in range(len(a)) for x in range(len(a[0])))


def level_segments(trans, boundary_cells=150):
    """[(start_idx, end_idx, level_id), ...] over self-fed chaining segments.

    A segment breaks at ANY log discontinuity (transitions[i]['next'] !=
    transitions[i+1]['prev']) so the best-ability dream re-syncs and stays
    exact. But the *level* id only advances at a LARGE discontinuity: the
    harness drops the true cross-level transition (a full new layout, hundreds
    of cells), whereas respawns / non-advancing probes leave tiny gaps. This
    keeps the "Level N" labels honest without hurting accuracy."""
    segs, level, start = [], 0, 0
    for i in range(len(trans) - 1):
        if trans[i]["next"] != trans[i + 1]["prev"]:
            big = _cells_changed(trans[i]["next"], trans[i + 1]["prev"]) > boundary_cells
            segs.append((start, i, level))
            if big:
                level += 1
            start = i + 1
    segs.append((start, len(trans) - 1, level))
    return segs


PLAYER_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__ENV__ — twin dream player</title>
<style>
:root{--bg:#0b0b0d;--fg:#ececf2;--mut:#9a9aa6;--card:#151519;--line:#26262e;--cyan:#78c8ff;--mag:#ff2fce;--ok:#57d98a;--warn:#ffb454}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:860px;margin:0 auto;padding:26px 18px 70px}h1{font-size:22px;margin:0 0 2px}
.sub{color:var(--mut);margin:0 0 18px;font-size:13px}
.stage{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;text-align:center}
.frame{image-rendering:pixelated;width:min(420px,90vw);height:auto;border-radius:8px;background:#000}
.read{display:flex;justify-content:space-between;gap:10px;margin:12px 2px 0;font-variant-numeric:tabular-nums}
.lvl{color:var(--cyan);font-weight:700}.act{font-family:ui-monospace,Menlo,monospace}
.mt{font-weight:700}.mt.good{color:var(--ok)}.mt.mid{color:var(--warn)}.mt.bad{color:var(--mag)}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:14px}
.lab{color:var(--mut);font-size:12px}
button{background:#1d1d24;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:7px 12px;font-size:13px;cursor:pointer}
button.on{background:#243244;border-color:#3f5c7d;color:#cfe6ff}input[type=range]{flex:1;min-width:160px;accent-color:var(--cyan)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}
.chip{background:#16161b;border:1px solid var(--line);border-radius:999px;padding:3px 11px;font-size:12px;cursor:pointer;color:var(--mut)}
.chip.on{background:#132033;border-color:#2c445f;color:var(--cyan)}
.legend{color:var(--mut);font-size:12px;margin-top:10px}.legend b{color:var(--mag)}
.note{background:#1a1408;border:1px solid #3a2e12;color:#e9c893;border-radius:8px;padding:8px 11px;font-size:12px;margin-top:12px;display:none}
details{margin-top:22px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
summary{cursor:pointer;font-weight:600}pre{overflow:auto;max-height:460px;background:#0e0e12;border-radius:8px;padding:12px;font:12px/1.5 ui-monospace,Menlo,monospace;color:#d6d6de}
</style></head><body><div class="wrap">
<h1>__ENV__ — the twin's dream</h1>
<p class="sub">The agent's inferred <code>model.py</code> playing the whole game in its own imagination, rendered in inferred pixel space. <b>Best-ability</b>: each level it is handed only the opening frame, then dreams every step self-fed. <b>Autonomous</b>: never re-synced — one continuous dream from the first frame, so errors compound and it cannot invent the next level's layout.</p>
<div class="stage"><img id="frame" class="frame" alt="dream frame">
<div class="read"><span class="lvl" id="lvl"></span><span class="act" id="act"></span><span class="mt" id="mt"></span></div>
<div class="controls"><button id="play">&#9654; play</button><button id="prev">&#9664;</button><button id="next">&#9654;</button>
<input type="range" id="seek" min="0" value="0"><span id="idx" style="color:var(--mut);font-size:12px;min-width:66px;text-align:right"></span></div>
<div class="controls"><span class="lab">twin</span>
<button class="track on" data-t="best">best-ability</button><button class="track" data-t="auto">autonomous</button>
<span class="lab" style="margin-left:8px">view</span>
<button class="mode on" data-m="dream">dream</button><button class="mode" data-m="real">reality</button><button class="mode" data-m="diff">diff</button></div>
<div class="controls"><span class="lab">speed</span>
<button class="spd" data-s="500">1x</button><button class="spd on" data-s="250">2x</button><button class="spd" data-s="110">4x</button></div>
<div class="chips" id="chips"></div>
<div class="note" id="autonote">Autonomous mode: the twin is never re-synced to reality. It stays pixel-perfect inside a level, but at each level boundary it cannot generate the new exogenous layout, so it diverges — that drift is the point.</div>
<div class="legend">Diff view: <b>magenta</b> = a cell where the dream disagrees with reality.</div></div>
<details><summary>The twin — <code>model.py</code></summary><pre>__MODEL__</pre></details>
</div><script>
const D=__DATA__;let i=0,track="best",view="dream",playing=false,timer=null,speed=250;
const img=document.getElementById("frame"),seek=document.getElementById("seek");seek.max=D.frames-1;
function cur(){if(view==="real")return D.real[i];
 if(view==="diff")return (track==="best"?D.diffBest:D.diffAuto)[i];
 return (track==="best"?D.dreamBest:D.dreamAuto)[i];}
function firstOf(l){return D.meta.findIndex(m=>m.lvl===l);}
function chips(){const c=document.getElementById("chips");for(let l=0;l<D.levels;l++){const b=document.createElement("span");b.className="chip"+(l===0?" on":"");b.textContent="L"+l;b.onclick=()=>{i=firstOf(l);render();};c.appendChild(b);}}
function render(){img.src="data:image/png;base64,"+cur();const m=D.meta[i];
 document.getElementById("lvl").textContent="Level "+m.lvl;document.getElementById("act").textContent=m.action;
 const pct=track==="best"?m.matchBest:m.matchAuto;const mt=document.getElementById("mt");
 mt.textContent="match "+pct.toFixed(1)+"%";mt.className="mt "+(pct>=99.9?"good":pct>=90?"mid":"bad");
 document.getElementById("idx").textContent=(i+1)+" / "+D.frames;seek.value=i;
 document.getElementById("autonote").style.display=track==="auto"?"block":"none";
 document.querySelectorAll(".chip").forEach((c,l)=>c.classList.toggle("on",l===m.lvl));}
function step(){i=(i+1)%D.frames;render();}
function play(){playing=!playing;const b=document.getElementById("play");b.textContent=playing?"\\u23f8 pause":"\\u25b6 play";b.classList.toggle("on",playing);if(playing)timer=setInterval(step,speed);else clearInterval(timer);}
document.getElementById("play").onclick=play;
document.getElementById("next").onclick=()=>{i=Math.min(D.frames-1,i+1);render();};
document.getElementById("prev").onclick=()=>{i=Math.max(0,i-1);render();};
seek.oninput=e=>{i=+e.target.value;render();};
document.querySelectorAll(".track").forEach(b=>b.onclick=()=>{track=b.dataset.t;document.querySelectorAll(".track").forEach(x=>x.classList.toggle("on",x===b));render();});
document.querySelectorAll(".mode").forEach(b=>b.onclick=()=>{view=b.dataset.m;document.querySelectorAll(".mode").forEach(x=>x.classList.toggle("on",x===b));render();});
document.querySelectorAll(".spd").forEach(b=>b.onclick=()=>{speed=+b.dataset.s;document.querySelectorAll(".spd").forEach(x=>x.classList.toggle("on",x===b));if(playing){clearInterval(timer);timer=setInterval(step,speed);}});
document.onkeydown=e=>{if(e.key===" "){e.preventDefault();play();}if(e.key==="ArrowRight"){i=Math.min(D.frames-1,i+1);render();}if(e.key==="ArrowLeft"){i=Math.max(0,i-1);render();}};
chips();render();</script></body></html>"""


def cmd_player(mod, trans, args, out):
    """Self-contained HTML player with two dream tracks:
      best  — reset to the real frame at each level start, self-feed within level
      auto  — one continuous self-fed dream, never re-synced (shows drift)
    Both are compared to the same logged reality, frame-aligned."""
    s = args.scale
    segs = level_segments(trans)
    dreamBest, dreamAuto, real, diffBest, diffAuto, meta = [], [], [], [], [], []
    gb = None                                   # best-ability chain (resynced per level)
    ga = [r[:] for r in trans[0]["prev"]]        # autonomous chain (never resynced)
    for a, b, lvl in segs:
        gb = [r[:] for r in trans[a]["prev"]]    # receive real opening frame
        opening = trans[a]["prev"]
        dreamBest.append(_b64png(gimg(gb, s)))
        dreamAuto.append(_b64png(gimg(ga, s)))
        real.append(_b64png(gimg(opening, s)))
        diffBest.append(_b64png(delta(gb, opening, s)))
        diffAuto.append(_b64png(delta(ga, opening, s)))
        pa, _, _ = match_pct(ga, opening)
        meta.append({"lvl": lvl, "action": "- level start -",
                     "matchBest": 100.0, "matchAuto": round(pa, 2)})
        for k in range(a, b + 1):
            action, nxt = trans[k]["action"], trans[k]["next"]
            gb = mod.step([r[:] for r in gb], action)
            ga = mod.step([r[:] for r in ga], action)
            pb, _, _ = match_pct(gb, nxt)
            pa, _, _ = match_pct(ga, nxt)
            dreamBest.append(_b64png(gimg(gb, s)))
            dreamAuto.append(_b64png(gimg(ga, s)))
            real.append(_b64png(gimg(nxt, s)))
            diffBest.append(_b64png(delta(gb, nxt, s)))
            diffAuto.append(_b64png(delta(ga, nxt, s)))
            meta.append({"lvl": lvl, "action": action,
                         "matchBest": round(pb, 2), "matchAuto": round(pa, 2)})
    n_levels = max(s[2] for s in segs) + 1
    data = json.dumps({"dreamBest": dreamBest, "dreamAuto": dreamAuto, "real": real,
                       "diffBest": diffBest, "diffAuto": diffAuto, "meta": meta,
                       "levels": n_levels, "frames": len(meta)})
    model_src = _html.escape(open(os.path.join(args.run, "model.py")).read())
    doc = (PLAYER_HTML.replace("__ENV__", args.env or "twin")
           .replace("__MODEL__", model_src).replace("__DATA__", data))
    path = args.player_out or os.path.join(args.run, "replay_dream.html")
    open(path, "w").write(doc)
    ab = meta[-1]["matchAuto"]
    print(f"{path}  ({os.path.getsize(path)/1e6:.2f} MB, {len(meta)} frames, {n_levels} levels, "
          f"final autonomous match {ab:.1f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("view", choices=["diff", "dream", "ablate", "player"])
    ap.add_argument("--env")
    ap.add_argument("--run")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--ablations", nargs="+", default=["noop", "reflection", "none"])
    ap.add_argument("--out", default=os.path.join(REPO, "docs/twin-dream/assets"))
    ap.add_argument("--player-out", dest="player_out",
                    help="output path for the player view (default <run>/replay_dream.html)")
    args = ap.parse_args()

    args.run = resolve_run(args.env, args.run)
    os.makedirs(args.out, exist_ok=True)
    mod = load_twin(args.run)
    trans = load_transitions(args.run)
    print(f"run: {args.run}\ntransitions: {len(trans)}")
    {"diff": cmd_diff, "dream": cmd_dream, "ablate": cmd_ablate,
     "player": cmd_player}[args.view](mod, trans, args, args.out)


if __name__ == "__main__":
    main()
