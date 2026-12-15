"""pass@k, the standard metric for code generation (Chen et al., 2021)."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of pass@k for one problem.

    n: samples generated, c: samples that passed, k: budget.
    Equals 1 - C(n - c, k) / C(n, k), computed as a stable product.
    """
    if n < k:
        raise ValueError(f"Need at least k={k} samples, got n={n}.")
    if c < 0 or c > n:
        raise ValueError(f"c must be between 0 and n={n}, got {c}.")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def mean_pass_at_k(results: Iterable[tuple[int, int]], k: int) -> float:
    """Average pass@k over problems, given (n, c) per problem."""
    scores = [pass_at_k(n, c, k) for n, c in results]
    if not scores:
        raise ValueError("No results to average.")
    return float(np.mean(scores))
