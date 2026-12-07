"""Exact statistical tests for paired multi-condition VLM evaluations."""
from __future__ import annotations

import math
import random
from typing import Any


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** (n - 1))
    return round(min(1.0, p), 6)


def paired_bootstrap_ci(
    va: list[float],
    vb: list[float],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI and exact McNemar p-value for binary outcomes."""
    n = len(va)
    if n == 0:
        return {"mean_diff": 0.0, "ci95": [0.0, 0.0], "gained": 0, "lost": 0, "mcnemar_p": 1.0}
    diffs = [a - b for a, b in zip(va, vb)]
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    n10 = sum(1 for a, b in zip(va, vb) if a == 1.0 and b == 0.0)
    n01 = sum(1 for a, b in zip(va, vb) if a == 0.0 and b == 1.0)
    return {
        "mean_diff": round(mean_d, 4),
        "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)],
        "gained": n10,
        "lost": n01,
        "mcnemar_p": exact_mcnemar_p(n10, n01),
    }


def did_bootstrap_ci(
    va1: list[float],
    va2: list[float],
    vb1: list[float],
    vb2: list[float],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap 95% CI for Difference-in-Differences (va1 - va2) - (vb1 - vb2)."""
    n = len(va1)
    if n == 0:
        return {"did": 0.0, "ci95": [0.0, 0.0]}
    diffs = [(a1 - a2) - (b1 - b2) for a1, a2, b1, b2 in zip(va1, va2, vb1, vb2)]
    est = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "did": round(est, 4),
        "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)],
    }
