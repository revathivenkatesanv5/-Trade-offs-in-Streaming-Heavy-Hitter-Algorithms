"""Exact counting with a dictionary (the baseline)."""
from __future__ import annotations

from config import ENTRY_BYTES

from .base import HeavyHitterAlgorithm


class ExactCounter(HeavyHitterAlgorithm):
    name = "EXACT"

    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[int, int] = {}

    def update(self, item: int) -> None:
        self.n += 1
        c = self.counts
        c[item] = c.get(item, 0) + 1

    def estimate(self, item: int) -> int:
        return self.counts.get(item, 0)

    def heavy_hitters(self, phi: float) -> dict[int, int]:
        thr = phi * self.n
        return {x: v for x, v in self.counts.items() if v >= thr}

    def memory_bytes(self) -> int:
        return len(self.counts) * ENTRY_BYTES
