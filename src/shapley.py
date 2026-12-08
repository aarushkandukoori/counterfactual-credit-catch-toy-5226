"""Exact Shapley credit and a rank correlation helper.

Toy illustration on synthetic data. Exact enumeration is only feasible
because the toy keeps at most 12 corrupted steps per episode.
Standard library only.
"""
import math
from math import factorial


def exact_shapley(v):
    """Exact Shapley values from a table of coalition values.

    v[mask] is the value when the players whose bits are set in mask are
    switched on. The weight of a coalition of size s (not containing player i)
    is factorial(s) * factorial(n - s - 1) / factorial(n).
    """
    v = [float(x) for x in v]
    n = len(v).bit_length() - 1
    if len(v) != (1 << n):
        raise ValueError("coalition table length must be a power of two")
    pop = [bin(m).count("1") for m in range(1 << n)]
    w = [factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)]
    phi = []
    for i in range(n):
        bit = 1 << i
        terms = []
        for m in range(1 << n):
            if m & bit:
                continue
            d = v[m | bit] - v[m]
            if d != 0.0:
                terms.append(w[pop[m]] * d)
        phi.append(math.fsum(terms))
    return phi


def rankdata(a):
    """Ranks starting at 1, ties get the average rank."""
    a = [float(x) for x in a]
    order = sorted(range(len(a)), key=lambda i: a[i])
    ranks = [0.0] * len(a)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def rank_corr(x, y):
    """Spearman rank correlation (0.0 if either input is constant)."""
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    rx, ry = rankdata(x), rankdata(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = math.fsum((a - mx) ** 2 for a in rx)
    syy = math.fsum((b - my) ** 2 for b in ry)
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry))
    if sxx < 1e-12 or syy < 1e-12:
        return 0.0
    return float(sxy / math.sqrt(sxx * syy))
