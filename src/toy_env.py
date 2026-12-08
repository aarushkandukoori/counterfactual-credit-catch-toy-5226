"""Toy catch task with corrupted observation frames.

Toy illustration on synthetic data only. Inspired by Li et al.,
Counterfactual Debugging the World Model Transfer Gap (arXiv:2611.35226).
Every design choice here (grid size, number of balls, policy, corruption
types and their rates) is the toy's own and is not taken from the paper.

Setup
  * A ball falls for H steps in a W column grid and bounces off the side walls.
    Ball paths are exogenous: they do not depend on the agent, so they can be
    held fixed across counterfactual rollouts.
  * A paddle at the bottom moves at most 2 columns per step. The fixed policy
    moves toward the column of the brightest pixel it sees.
  * The clean game stands in for the "world model". The "real" game corrupts a
    few frames:
      BLACKOUT  the frame is blank, the policy sees nothing and stays put.
                Pixel error is small (ball and paddle pixels lost, L1 = 2).
      STATIC    random distractor pixels are added. Pixel error is their summed
                intensity (often larger). The policy is fooled only if some
                distractor is brighter than the ball.
  * A catch scores 1. Return is the number of catches out of N_BALLS.

Standard library only. Random numbers come from random.Random with fixed
integer seeds, so every run is deterministic.
"""
import math

W = 9            # grid columns
H = 10           # steps per ball drop
N_BALLS = 8      # balls per episode
T = N_BALLS * H  # steps per episode
MAX_MOVE = 2     # paddle speed in columns per step

NONE, BLACKOUT, STATIC = 0, 1, 2


def make_ball_path(rng):
    """Sample exogenous ball columns for every step and mark landing steps."""
    bx, land = [], []
    for _ in range(N_BALLS):
        x = rng.randrange(W)
        vx = rng.choice((-1, 1))
        for j in range(H):
            bx.append(x)
            land.append(j == H - 1)
            nx = x + vx
            if nx < 0 or nx > W - 1:  # bounce off a wall
                vx = -vx
                nx = x + vx
            x = nx
    return bx, land


def make_corruption(rng, n):
    """Pick n distinct corrupted steps and pre-sample each corruption.

    Returns sorted times, kinds, pixel errors (L1 between the corrupted and
    the clean frame) and the column a static frame lures the policy to
    (-1 if the ball stays the brightest pixel). Distractor overlap with the
    ball cell is ignored, a simplification of the toy.
    """
    times = sorted(rng.sample(range(T), n))
    kinds, vis, fool = [], [], []
    for _ in times:
        if rng.random() < 0.5:
            kinds.append(BLACKOUT)
            vis.append(2.0)
            fool.append(-1)
        else:
            k = rng.randrange(3, 16)
            u = [rng.uniform(0.2, 1.05) for _ in range(k)]
            cols = [rng.randrange(W) for _ in range(k)]
            j = max(range(k), key=u.__getitem__)
            kinds.append(STATIC)
            vis.append(math.fsum(u))
            fool.append(cols[j] if u[j] > 1.0 else -1)
    return times, kinds, vis, fool


def rollout(bx, land, active):
    """Run the fixed policy once.

    active maps a time step to (kind, lure column) for the corrupted frames
    that are switched on in this counterfactual rollout. All other steps use
    the clean frame.
    """
    paddle = W // 2
    ret = 0
    for t in range(T):
        c = active.get(t)
        if c is not None and c[0] == BLACKOUT:
            a = 0
        else:
            target = bx[t]
            if c is not None and c[1] >= 0:
                target = c[1]
            a = max(-MAX_MOVE, min(MAX_MOVE, target - paddle))
        paddle = max(0, min(W - 1, paddle + a))
        if land[t] and paddle == bx[t]:
            ret += 1
    return ret


def all_coalition_returns(bx, land, times, kinds, fool):
    """Return for every subset (bitmask) of corrupted steps switched on.

    Index 0 is the clean game, the last index is the fully corrupted game.
    """
    n = len(times)
    out = [0.0] * (1 << n)
    for mask in range(1 << n):
        active = {times[i]: (kinds[i], fool[i])
                  for i in range(n) if (mask >> i) & 1}
        out[mask] = float(rollout(bx, land, active))
    return out
