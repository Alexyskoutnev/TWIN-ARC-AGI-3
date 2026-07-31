#!/usr/bin/env python3
"""Where the learned twin disagrees with the real engine, cell by cell.

Reruns the off-log sweep of run_world_model_accuracy.py (identical sampling:
same seed, same 100 evenly spaced verified states per game, same click
vocabulary) but accumulates a per-game 64x64 disagreement map instead of a
scalar: every off-log, same-level branch adds 1 to each cell where the twin's
predicted next frame differs from the engine's.  Dividing by the number of
branches gives a per-cell disagreement rate.

Outputs
  heatmap_maps.npz     cache: per-game counts, branch totals, context frame
  heatmap_stats.json   per-game hot-cell rate, spread, spatial concentration
  fig_wm_heatmap.{pdf,png}   5x5 montage, real frame in grey + map in red

Ground truth (environment_files/) is used post hoc only; golden/ and
environment_files/ are read-only here (twins run from staged copies).

Run:  uv run python experiment/world_model_accuracy/make_wm_heatmap.py
      uv run python experiment/world_model_accuracy/make_wm_heatmap.py --recompute
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import (GroundTruth, TwinModel, distinct_actions_used, even_sample,
                    golden_runs, grid_compare, load_actions, load_transitions,
                    write_json, SIMPLE_ACTIONS)
from run_world_model_accuracy import replay_fidelity

# --- sweep configuration: identical to run_world_model_accuracy.py ---------
MAX_STATES = 100
MAX_CLICKS = 8
TIME_BOX_S = 150          # never reached in practice (slowest game: 66 s)
SEED = 7

H = W = 64                # ARC-AGI-3 frame
TOP_FRAC = 0.05           # "hottest cells" share used for concentration
HOT_THRESH = 0.10         # a cell counts as hot above this disagreement rate

CACHE = HERE / "heatmap_maps.npz"
STATS = HERE / "heatmap_stats.json"


# ==========================================================================
# measurement
# ==========================================================================
def _canvas(grid) -> np.ndarray:
    """Grid -> 64x64 int16, -1 outside the grid (so shape mismatch counts as
    disagreement wherever the engine has a cell and the twin does not)."""
    c = np.full((H, W), -1, dtype=np.int16)
    if grid is None:
        return c
    for y, row in enumerate(grid[:H]):
        r = list(row)[:W]
        if r:
            c[y, :len(r)] = r
    return c


def sweep_game(game: str, run: Path) -> dict | None:
    """Off-log branch sweep for one game, accumulating the disagreement map."""
    model = TwinModel(game, run)
    # The scalar sweep replays the run's own log through the twin first, and
    # one model keeps module-level call counters, so the same warm-up runs
    # here; without it that model's off-log rate would not reproduce.
    replay_fidelity(model, load_transitions(run))
    probe = GroundTruth(game, run)              # pass 1: verify replay prefix
    n_rec = probe.verified_records
    if n_rec == 0:
        return None
    idx = even_sample(n_rec, MAX_STATES)
    steps = [probe.records[i].step for i in idx]
    gt = GroundTruth(game, run, snapshot_steps=set(steps))   # pass 2: snapshots
    rec_by_step = {r.step: r for r in gt.records}
    clicks = [s for s in distinct_actions_used(load_actions(run))
              if s.startswith("ACTION6:")]
    rng = random.Random(f"{SEED}:{game}")

    counts = np.zeros((H, W), dtype=np.int64)
    n_off = n_exact = n_err = n_pred = 0
    used_steps: list[int] = []
    frames: list[np.ndarray] = []
    t0 = time.monotonic()

    for step in steps:
        if time.monotonic() - t0 > TIME_BOX_S:
            break
        rec = rec_by_step[step]
        snap = gt.snapshot(step)
        if snap is None:
            continue
        taken = rec.action
        probe_actions = [a for a in rec.available if a in SIMPLE_ACTIONS]
        if "ACTION6" in rec.available and clicks:
            pool = [c for c in clicks if c != taken]
            probe_actions += rng.sample(pool, min(MAX_CLICKS, len(pool)))
        if taken not in probe_actions:
            probe_actions.append(taken)

        before = _canvas(rec.grid_before)
        contributed = False
        # The model.step call sequence is kept identical to the scalar sweep:
        # one model has module-level call counters (sp80), so skipping a call
        # would change its predictions.  Only off-log, same-level branches
        # enter the map.
        for act in probe_actions:
            on_log = act == taken
            if on_log:
                true_grid, true_level, true_state = (
                    rec.grid_after, rec.level_after, rec.state_after)
            else:
                br = gt.branch(snap, act)
                if br is None:
                    continue
                true_grid, true_level, true_state = (
                    br.grid, br.levels_completed, br.state)
            pred = model.step(rec.grid_before, act)
            exact, _ = grid_compare(pred, true_grid)
            crossed = (true_level != rec.level_before
                       or true_state != "NOT_FINISHED")
            if on_log or crossed:
                continue
            n_off += 1
            n_exact += exact
            if pred is None:
                # the twin raised: no predicted frame to localize, so the
                # branch is counted (n_err) but kept out of the map, where a
                # full-frame pedestal would drown the real error structure
                n_err += 1
                continue
            counts += (_canvas(pred) != _canvas(true_grid))
            n_pred += 1
            contributed = True
        if contributed:
            used_steps.append(step)
            frames.append(before)

    if n_off == 0 or n_pred == 0:
        return None
    mid = len(frames) // 2                      # mid-run context frame
    return {"counts": counts, "n_off": n_off, "n_exact": n_exact,
            "n_err": n_err, "n_pred": n_pred, "frame": frames[mid],
            "frame_step": used_steps[mid], "states": len(used_steps),
            "seconds": round(time.monotonic() - t0, 1)}


def compute() -> dict:
    out: dict[str, dict] = {}
    for game, run in golden_runs().items():
        t0 = time.time()
        res = sweep_game(game, run)
        if res is None:
            print(f"{game}: no usable off-log branches, skipped")
            continue
        out[game] = res
        rate = res["n_exact"] / res["n_off"]
        m = res["counts"] / res["n_pred"]
        print(f"{game}: n={res['n_off']:5d} exact={rate:6.3f} "
              f"hottest cell={m.max():.3f} @ {np.unravel_index(m.argmax(), m.shape)}"
              f" | {time.time()-t0:.0f}s")
    np.savez_compressed(
        CACHE, games=np.array(sorted(out)),
        **{f"counts_{g}": out[g]["counts"] for g in out},
        **{f"frame_{g}": out[g]["frame"] for g in out},
        meta=np.array(json.dumps(
            {g: {k: v for k, v in out[g].items()
                 if k not in ("counts", "frame")} for g in out})))
    print("wrote", CACHE)
    return out


def load_cache() -> dict:
    z = np.load(CACHE, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return {g: {**meta[g], "counts": z[f"counts_{g}"], "frame": z[f"frame_{g}"]}
            for g in z["games"].tolist()}


# ==========================================================================
# statistics
# ==========================================================================
def make_stats(data: dict, order_sensitive: set[str]) -> dict:
    per_game = {}
    for g, d in sorted(data.items()):
        m = d["counts"] / d["n_pred"]
        flat = np.sort(m.ravel())[::-1]
        k = int(np.ceil(TOP_FRAC * flat.size))
        total = float(flat.sum())
        csum = np.cumsum(flat)
        ry, rx = np.unravel_index(m.argmax(), m.shape)
        rows = m.sum(1)
        mass = float(m.sum())
        hot_row = int(np.argmax(rows))
        per_game[g] = {
            "n_off_log_branches": int(d["n_off"]),
            "off_log_exact_rate": d["n_exact"] / d["n_off"],
            "n_mapped_branches": int(d["n_pred"]),
            "model_error_branches": int(d["n_err"]),
            "states_branched": int(d["states"]),
            "context_frame_step": int(d["frame_step"]),
            "top_cell_rate": float(m.max()),
            "top_cell_yx": [int(ry), int(rx)],
            "frac_cells_above_10pct": float((m > HOT_THRESH).mean()),
            "frac_cells_above_2pct": float((m > 0.02).mean()),
            "top5pct_mass_share": float(flat[:k].sum() / total) if total else None,
            "cells_holding_90pct_mass":
                int(np.searchsorted(csum, 0.90 * total) + 1) if total else None,
            "hottest_row": hot_row,
            "hottest_row_mass_share": float(rows[hot_row] / mass) if mass else None,
            "edge_row_mass_share": float((rows[0] + rows[-1]) / mass) if mass else None,
            "mean_cell_disagreement": float(m.mean()),
            "order_sensitive": g in order_sensitive,
        }
    ok = {g: v for g, v in per_game.items() if not v["order_sensitive"]}
    agg = {
        "games": len(per_game),
        "top_frac_cells": TOP_FRAC,
        "hot_cell_threshold": HOT_THRESH,
        "cells_per_frame": H * W,
        "median_top5pct_mass_share_excl_order_sensitive":
            float(np.median([v["top5pct_mass_share"] for v in ok.values()])),
        "median_cells_holding_90pct_mass_excl_order_sensitive":
            float(np.median([v["cells_holding_90pct_mass"] for v in ok.values()])),
        "median_frac_cells_above_10pct_excl_order_sensitive":
            float(np.median([v["frac_cells_above_10pct"] for v in ok.values()])),
        "games_with_90pct_mass_under_100_cells":
            sorted(g for g, v in ok.items() if v["cells_holding_90pct_mass"] < 100),
        "games_with_all_mass_on_one_edge_row":
            sorted(g for g, v in ok.items() if v["edge_row_mass_share"] > 0.999),
        "note": ("Maps accumulate off-log, same-level branches only, and are "
                 "normalized by the branches on which the twin returned a "
                 "frame (n_mapped_branches). Branches where the twin raised "
                 "have no predicted frame to localize; they stay in the "
                 "off-log exact rate and are reported as "
                 "model_error_branches."),
    }
    return {"config": {"max_states": MAX_STATES, "max_clicks": MAX_CLICKS,
                       "time_box_s": TIME_BOX_S, "seed": SEED},
            "per_game": per_game, "aggregate": agg}


# ==========================================================================
# figure
# ==========================================================================
import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize    # noqa: E402

INK = "#111111"
INK2 = "#4a4a4a"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "TeX Gyre Heros", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": INK2, "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# transparent -> amber -> red -> dark red, luminance monotone so the ramp
# survives greyscale printing and the common CVD types.  Alpha climbs with
# the rate, so a cold cell shows the frame underneath and a hot one hides it.
HEAT = LinearSegmentedColormap.from_list("twin_heat", [
    (0.00, (1.00, 0.93, 0.80, 0.00)),
    (0.08, (0.99, 0.80, 0.55, 0.10)),
    (0.22, (0.98, 0.65, 0.35, 0.35)),
    (0.45, (0.96, 0.45, 0.20, 0.68)),
    (0.70, (0.87, 0.22, 0.13, 0.88)),
    (1.00, (0.55, 0.02, 0.09, 1.00)),
])

# Shared across panels so the montage is comparable.  Per-cell rates top out
# near 0.09 on every measurable game, and rates above the ceiling clip, which
# the colorbar's arrow marks (tn36 0.085, cd82 0.068, sp80's artifact 0.79).
VMAX = 0.06

# official ARC-AGI-3 16-colour palette, luminance only
_PAL_LUM = None


def palette_luminance() -> np.ndarray:
    global _PAL_LUM
    if _PAL_LUM is None:
        from arc_agi.rendering import frame_to_rgb_array
        probe = np.array([[i for i in range(16)]], dtype=int)
        rgb = np.asarray(frame_to_rgb_array(0, probe, scale=1), dtype=float)[0] / 255.0
        _PAL_LUM = rgb @ np.array([0.2126, 0.7152, 0.0722])
    return _PAL_LUM


def grey_frame(frame: np.ndarray) -> np.ndarray:
    """Frame indices -> desaturated, lightened luminance in [0.48, 0.95],
    faint enough that the overlay wins wherever the twin is wrong."""
    lum = palette_luminance()
    f = np.clip(frame, 0, 15)
    return 0.60 + 0.37 * lum[f]


def make_figure(data: dict, stats: dict) -> None:
    per = stats["per_game"]
    order = sorted(data, key=lambda g: -per[g]["off_log_exact_rate"])
    ncol, nrow = 5, 5

    # sized so five square panels fill \textwidth of a two-column page and
    # the whole float still clears \textheight with its caption
    fig = plt.figure(figsize=(7.0, 7.62))
    gs = fig.add_gridspec(nrow, ncol, left=0.012, right=0.988,
                          top=0.990, bottom=0.062, wspace=0.09, hspace=0.155)
    norm = Normalize(vmin=0.0, vmax=VMAX)

    im = None
    for i, g in enumerate(order):
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        ax.imshow(grey_frame(data[g]["frame"]), cmap="gray", vmin=0.0, vmax=1.0,
                  interpolation="nearest")
        m = data[g]["counts"] / data[g]["n_pred"]
        im = ax.imshow(m, cmap=HEAT, norm=norm, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#b9b9b9")
            s.set_linewidth(0.5)
        star = "*" if per[g]["order_sensitive"] else ""
        ax.set_title(f"{g}{star}   {per[g]['off_log_exact_rate']*100:.1f}%",
                     fontsize=7.6, pad=2.5, color=INK)

    cax = fig.add_axes([0.265, 0.030, 0.47, 0.014])
    ticks = [0.0, 0.02, 0.04, 0.06]
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks,
                      extend="max")
    cb.set_label("cell disagreement rate (off-log branches)", fontsize=7.8,
                 labelpad=2.5, color=INK)
    cb.ax.set_xticklabels(["0", "0.02", "0.04", "0.06"])
    cb.ax.tick_params(labelsize=6.8, length=2.2, width=0.6)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#b9b9b9")
    cb.solids.set_alpha(1.0)

    for ext in ("pdf", "png"):
        p = HERE / f"fig_wm_heatmap.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        print("wrote", p)
    plt.close(fig)


# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true",
                    help="rerun the sweep even when the cache exists")
    args = ap.parse_args()

    data = compute() if (args.recompute or not CACHE.exists()) else load_cache()

    res = json.loads((HERE / "results.json").read_text())
    order_sensitive = set(res["aggregate"].get("order_sensitive_games", []))
    stats = make_stats(data, order_sensitive)
    write_json(STATS, stats)
    make_figure(data, stats)


if __name__ == "__main__":
    main()
