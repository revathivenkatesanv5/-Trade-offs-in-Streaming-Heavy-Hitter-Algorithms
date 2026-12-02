"""Synthetic Zipf streams with exactly known frequencies."""
from __future__ import annotations

import numpy as np


def zipf_stream(n: int, alpha: float, universe: int, seed: int) -> np.ndarray:
    """Stream of `n` i.i.d. items from a bounded Zipf law over `universe` items.

    P[item of rank r] is proportional to r**(-alpha), r = 1..universe. numpy's built-in
    `zipf` needs alpha > 1, so we sample from the finite law directly (alpha in 0.5..2.0).
    Item ids are randomly permuted so that the id carries no information about frequency.
    """
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, universe + 1, dtype=np.float64)
    p = ranks ** (-alpha)
    p /= p.sum()
    ids = rng.permutation(universe)
    return ids[rng.choice(universe, size=n, p=p)].astype(np.int64)
