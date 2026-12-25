"""Radius and nearest-distance queries on point clouds, numpy only.

The real runs use /usr/bin/python3 (ROS 2 Lyrical), which has no scipy; the Studio dry runs
use a venv that has it. A scipy import inside the planner therefore passed every dry run and
stopped the first real approach (2026-12-25). Same answers as scipy's cKDTree
(tests/test_near_points.py), one code path for both interpreters.
"""

from __future__ import annotations

from itertools import product

import numpy as np

_PAIRS = 4_000_000   # distance pairs evaluated at once


def within(ref: np.ndarray, pts: np.ndarray, radius: float) -> np.ndarray:
    """Boolean mask over ``pts``: is any ``ref`` point closer than ``radius``?"""
    ref = np.asarray(ref, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    out = np.zeros(len(pts), dtype=bool)
    if not len(ref) or not len(pts):
        return out
    r = float(radius)
    lo, hi = ref.min(0), ref.max(0)
    todo = np.flatnonzero(np.all((pts > lo - r) & (pts < hi + r), axis=1))
    if not len(todo):
        return out
    # cells one radius wide: a neighbour within the radius is in the same or an adjacent cell
    dims = (np.floor((hi - lo) / r).astype(np.int64) + 5)
    mult = np.concatenate([np.cumprod(dims[::-1])[::-1][1:], [1]])
    ref_key = (np.floor((ref - lo) / r).astype(np.int64) + 2) @ mult
    order = np.argsort(ref_key)
    ref, ref_key = ref[order], ref_key[order]
    offsets = sorted(product((-1, 0, 1), repeat=ref.shape[1]), key=lambda o: sum(map(abs, o)))
    for off in offsets:          # own cell first: it settles most points
        key = (np.floor((pts[todo] - lo) / r).astype(np.int64) + 2 + np.asarray(off)) @ mult
        first = np.searchsorted(ref_key, key, "left")
        count = np.searchsorted(ref_key, key, "right") - first
        has = np.flatnonzero(count)
        start = 0
        ends = np.cumsum(count[has])
        while start < len(has):
            base = ends[start - 1] if start else 0
            stop = max(start + 1, int(np.searchsorted(ends, base + _PAIRS, "right")))
            sel = has[start:stop]
            n = count[sel]
            who = np.repeat(np.arange(len(sel)), n)
            idx = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n) + np.repeat(first[sel], n)
            d2 = ((pts[todo[sel]][who] - ref[idx]) ** 2).sum(1)
            out[todo[sel[who[d2 < r * r]]]] = True
            start = stop
        todo = todo[~out[todo]]
        if not len(todo):
            break
    return out


def min_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Smallest distance between any point of ``a`` and any point of ``b``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not len(a) or not len(b):
        return float("inf")
    step = max(1, _PAIRS // len(b))
    best = min(float(((a[i:i + step, None] - b[None]) ** 2).sum(2).min()) for i in range(0, len(a), step))
    return float(np.sqrt(best))
