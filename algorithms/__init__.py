"""Algorithm factory and the equal-memory rule."""
from __future__ import annotations

import math

from config import COUNT_BYTES, DELTA, ENTRY_BYTES, PHI

from .base import HeavyHitterAlgorithm
from .count_min import CountMin
from .exact import ExactCounter
from .misra_gries import MisraGries
from .space_saving import SpaceSaving

ALGORITHMS = ["MG", "SS", "CM", "CM-CU", "CM-RAW", "EXACT"]


def cm_dims(eps: float, delta: float = DELTA) -> tuple[int, int]:
    """(w, d) of a Count-Min sketch with error eps and failure probability delta."""
    return math.ceil(math.e / eps), math.ceil(math.log(1.0 / delta))


def budget_from_eps(eps: float, delta: float = DELTA, phi: float = PHI) -> int:
    """Bytes used by a Count-Min sketch (table + candidate slots) built for (eps, delta)."""
    w, d = cm_dims(eps, delta)
    return w * d * COUNT_BYTES + math.ceil(1.0 / phi) * ENTRY_BYTES


def make_algorithm(name: str, *, budget: int | None = None, k: int | None = None,
                   eps: float | None = None, delta: float = DELTA, phi: float = PHI,
                   seed: int = 0) -> HeavyHitterAlgorithm:
    """Build an algorithm either from a byte `budget`, an explicit `k`, or (CM) from `eps`."""
    if name == "EXACT":
        return ExactCounter()
    if name in ("MG", "SS"):
        if k is None:
            if budget is None:
                raise ValueError("give k or budget")
            k = budget // ENTRY_BYTES + (1 if name == "MG" else 0)   # MG stores k-1 counters
        return MisraGries(k) if name == "MG" else SpaceSaving(k)
    if name in ("CM", "CM-CU", "CM-RAW"):
        conservative = name == "CM-CU"
        track = name != "CM-RAW"
        if eps is not None:
            return CountMin.from_eps_delta(eps, delta, seed, conservative=conservative,
                                           phi=phi, track=track)
        if budget is None:
            raise ValueError("give eps or budget")
        d = math.ceil(math.log(1.0 / delta))
        cand_bytes = math.ceil(1.0 / phi) * ENTRY_BYTES
        w = max(1, (budget - cand_bytes) // (d * COUNT_BYTES))
        return CountMin(w, d, seed, conservative=conservative, phi=phi, track=track)
    raise ValueError(f"unknown algorithm {name}")


__all__ = ["ALGORITHMS", "make_algorithm", "budget_from_eps", "cm_dims", "CountMin",
           "MisraGries", "SpaceSaving", "ExactCounter", "HeavyHitterAlgorithm"]
