"""Pixel error versus counterfactual credit in a toy catch task.

Toy illustration on synthetic data only. Inspired by Li et al.,
Counterfactual Debugging the World Model Transfer Gap (arXiv:2611.35226).
This is not the paper's algorithm and does not reproduce any of its results.

For each episode the toy switches every subset of corrupted frames on or off,
replays the fixed policy with the same ball paths and noise, and gives each
corrupted step its exact Shapley credit for the return gap (the toy's own
credit rule). It then asks how sparse that credit is and how well per-step
pixel error tracks it, as the number of corrupted steps grows.

All computation uses the Python standard library. The figure is drawn with
matplotlib if it is installed, otherwise with a small built-in PNG writer.

Run from the repo root:  python3 src/run_demo.py
"""
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy_env import (T, N_BALLS, BLACKOUT, STATIC, make_ball_path,  # noqa: E402
                     make_corruption, all_coalition_returns)
from shapley import exact_shapley, rank_corr  # noqa: E402

N_VALUES = [2, 4, 6, 8, 10, 12]  # corrupted steps per episode
SEEDS = 8                        # episodes per setting
TOL = 1e-9                       # credit above this counts as nonzero
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
NAN = float("nan")


def mean(xs):
    xs = list(xs)
    return math.fsum(float(x) for x in xs) / len(xs) if xs else NAN


def run_episode(n, seed):
    """One synthetic episode with n corrupted steps and its exact credits."""
    bx, land = make_ball_path(random.Random(seed))
    rng_c = random.Random(10_000 + 100 * n + seed)
    times, kinds, vis, fool = make_corruption(rng_c, n)
    rets = all_coalition_returns(bx, land, times, kinds, fool)
    v = [rets[0] - r for r in rets]  # return lost relative to the clean game
    phi = exact_shapley(v)
    return dict(bx=bx, land=land, times=times, kinds=kinds, vis=vis,
                phi=phi, gap=float(v[-1]), clean=float(rets[0]))


def rnd(x):
    """Round for JSON, map NaN to a short string."""
    return "n/a" if x != x else round(float(x), 4)


def plot_matplotlib(ex, per_n, path):
    """Left: one example episode. Right: sweep over corruption count."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(7.5, 5.0), dpi=120)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[:, 1])
    solid = dict(color="black")
    hatched = dict(facecolor="white", edgecolor="black", hatch="///")
    for t, k, vv, ph in zip(ex["times"], ex["kinds"], ex["vis"], ex["phi"]):
        style = solid if k == BLACKOUT else hatched
        ax1.bar(t, vv, width=1.4, **style)
        ax2.bar(t, ph, width=1.4, **style)
    for ax in (ax1, ax2):
        for t in range(T):
            if ex["land"][t]:
                ax.axvline(t, color="0.6", ls=":", lw=0.8)
    ax2.axhline(0.0, color="black", lw=0.6)
    ax1.set_xlim(-1, T)
    ax1.set_ylabel("pixel error (L1)")
    ax2.set_ylabel("credit (catches)")
    ax2.set_xlabel("time step")
    ax1.set_title(f"example episode, gap = {ex['gap']:.0f} catches", fontsize=9)
    handles = [Patch(**solid, label="blackout"),
               Patch(**hatched, label="static"),
               Line2D([], [], color="0.6", ls=":", label="landing step")]
    ax1.legend(handles=handles, fontsize=7, loc="upper right")

    ns = list(per_n)
    ax3.plot(ns, [per_n[n]["frac"] for n in ns], "k-o",
             label="corrupted steps with credit")
    ax3.plot(ns, [per_n[n]["top2"] for n in ns], "k--s", mfc="white",
             label="credit held by top 2 steps")
    ax3.set_ylim(0, 1.05)
    ax3.set_xlabel("corrupted steps per episode")
    ax3.set_ylabel("fraction")
    ax3.set_title(f"sweep, {SEEDS} episodes per point", fontsize=9)
    ax3.legend(fontsize=7, loc="lower left")
    fig.suptitle("Toy catch task (synthetic data): pixel error vs "
                 "counterfactual credit", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fallback(ex, per_n, path):
    """Same layout as plot_matplotlib, drawn with the standard library only.

    Top left: pixel error per corrupted step. Bottom left: credit per step.
    Solid bars are blackouts, hatched bars are static, dotted grey lines mark
    landing steps. Right: solid line with filled circles is the fraction of
    corrupted steps with credit, dashed line with open squares is the share
    of credit held by the top 2 steps (y axis 0 to 1.05). No text labels.
    """
    from simple_png import Canvas, Panel, BLACK, WHITE, GREY

    c = Canvas(900, 600)
    vmax = max(ex["vis"]) * 1.1 if ex["vis"] else 1.0
    pmin = min([0.0] + list(ex["phi"])) * 1.1
    pmax = max([0.0] + list(ex["phi"])) * 1.1
    p1 = Panel(c, (60, 40, 520, 280), (-1, T), (0.0, vmax))
    p2 = Panel(c, (60, 330, 520, 570), (-1, T), (pmin, pmax))
    for p in (p1, p2):
        for t in range(T):
            if ex["land"][t]:
                x, _ = p.px(t, 0)
                c.line(x, p.box[1], x, p.box[3], GREY, dash=3)
    for t, k, vv, ph in zip(ex["times"], ex["kinds"], ex["vis"], ex["phi"]):
        for p, val in ((p1, vv), (p2, ph)):
            xa, ya = p.px(t - 0.7, 0.0)
            xb, yb = p.px(t + 0.7, val)
            if k == BLACKOUT:
                c.rect(xa, ya, xb, yb, BLACK)
            else:
                c.rect(xa, ya, xb, yb, WHITE)
                c.hatch_rect(xa, ya, xb, yb, BLACK)
    x0, y0 = p2.px(-1, 0.0)
    x1, _ = p2.px(T, 0.0)
    c.line(x0, y0, x1, y0, BLACK)

    ns = list(per_n)
    p3 = Panel(c, (590, 40, 870, 570), (ns[0] - 1, ns[-1] + 1), (0.0, 1.05))
    for key, dash, filled in (("frac", 0, True), ("top2", 6, False)):
        pts = [p3.px(n, per_n[n][key]) for n in ns
               if per_n[n][key] == per_n[n][key]]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            c.line(xa, ya, xb, yb, BLACK, dash=dash)
        for x, y in pts:
            c.rect(x - 4, y - 4, x + 4, y + 4, BLACK)
            if not filled:
                c.rect(x - 2, y - 2, x + 2, y + 2, WHITE)
    for p in (p1, p2, p3):
        p.frame()
    c.save(path)


def plot(ex, per_n, path):
    """Use matplotlib when available, else the standard library fallback."""
    try:
        plot_matplotlib(ex, per_n, path)
        return "matplotlib"
    except ImportError:
        plot_fallback(ex, per_n, path)
        return "built-in PNG writer (matplotlib not installed, no text labels)"


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    per_n, example = {}, None
    all_vis, all_abs, all_kind, clean = [], [], [], []
    eff_err = 0.0
    for n in N_VALUES:
        gaps, causal, top2 = [], [], []
        for s in range(SEEDS):
            ep = run_episode(n, s)
            a = [abs(p) for p in ep["phi"]]
            # Efficiency check: credits must sum to the full return gap.
            eff_err = max(eff_err, abs(math.fsum(ep["phi"]) - ep["gap"]))
            gaps.append(ep["gap"])
            clean.append(ep["clean"])
            causal.extend(x > TOL for x in a)
            tot = math.fsum(a)
            if tot > TOL:
                top2.append(math.fsum(sorted(a, reverse=True)[:2]) / tot)
            all_vis.extend(ep["vis"])
            all_abs.extend(a)
            all_kind.extend(ep["kinds"])
            if n == N_VALUES[-1] and (example is None
                                      or ep["gap"] > example["gap"]):
                example = ep
        per_n[n] = dict(gap=mean(gaps), frac=mean(causal), top2=mean(top2))

    has = [x > TOL for x in all_abs]
    blk_has = [h for h, k in zip(has, all_kind) if k == BLACKOUT]
    sta_has = [h for h, k in zip(has, all_kind) if k == STATIC]
    blk_vis = [v for v, k in zip(all_vis, all_kind) if k == BLACKOUT]
    sta_vis = [v for v, k in zip(all_vis, all_kind) if k == STATIC]
    rho = rank_corr(all_vis, all_abs)
    lo, hi = N_VALUES[1], N_VALUES[-1]

    results = {
        "seeds_per_n": SEEDS,
        f"gap_n{lo}": rnd(per_n[lo]["gap"]),
        f"gap_n{hi}": rnd(per_n[hi]["gap"]),
        f"frac_causal_n{lo}": rnd(per_n[lo]["frac"]),
        f"frac_causal_n{hi}": rnd(per_n[hi]["frac"]),
        f"top2_share_n{hi}": rnd(per_n[hi]["top2"]),
        "blackout_frac_causal": rnd(mean(blk_has)),
        "static_frac_causal": rnd(mean(sta_has)),
        "vis_mean_blackout": rnd(mean(blk_vis)),
        "vis_mean_static": rnd(mean(sta_vis)),
        "spearman_vis_credit": rnd(rho),
        "efficiency_max_err": rnd(eff_err),
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    renderer = plot(example, per_n, os.path.join(OUT, "figure.png"))

    print("Toy catch task on synthetic data (toy illustration only)")
    print(f"clean game mean return: {mean(clean):.2f} of {N_BALLS} catches")
    print("n  mean_gap  frac_steps_with_credit  top2_share")
    for n in N_VALUES:
        d = per_n[n]
        print(f"{n:<2} {d['gap']:8.3f}  {d['frac']:22.3f}  {d['top2']:10.3f}")
    print(f"blackout steps with credit: {results['blackout_frac_causal']}"
          f" (mean pixel error {results['vis_mean_blackout']})")
    print(f"static steps with credit:   {results['static_frac_causal']}"
          f" (mean pixel error {results['vis_mean_static']})")
    print(f"Spearman(pixel error, |credit|) over all corrupted steps: {rho:.3f}")
    print(f"max |sum of credits - gap|: {eff_err:.2e}")
    print(f"figure drawn with: {renderer}")
    print(f"wrote results/results.json and results/figure.png "
          f"in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
