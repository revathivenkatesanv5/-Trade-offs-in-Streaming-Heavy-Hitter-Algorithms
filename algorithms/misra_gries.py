"""Misra-Gries frequent-items summary (Misra & Gries, 1982).

Keeps at most k-1 counters. When a new item arrives and the table is full, ALL counters
are decremented by one (counters that reach zero are removed) and the new item is dropped.

Guarantee:  0 <= f(x) - estimate(x) <= N / k   for every item x (it never overestimates).
Cost:       O(k) space, amortised O(1) time per update (every O(k) "decrement all" step
            removes at least k units of count, so it is paid for by earlier increments).
"""
from __future__ import annotations

from config import ENTRY_BYTES

from .base import HeavyHitterAlgorithm


class MisraGries(HeavyHitterAlgorithm):
    name = "MG"

    def __init__(self, k: int) -> None:
        super().__init__()
        if k < 2:
            raise ValueError("k must be at least 2")
        self.k = k
        self.counts: dict[int, int] = {}

    def update(self, item: int) -> None:
        self.n += 1
        c = self.counts
        if item in c:
            c[item] += 1
        elif len(c) < self.k - 1:
            c[item] = 1
        else:  # table full: decrement every counter, drop those that hit zero
            self.counts = {x: v - 1 for x, v in c.items() if v > 1}

    def estimate(self, item: int) -> int:
        return self.counts.get(item, 0)

    def heavy_hitters(self, phi: float) -> dict[int, int]:
        thr = phi * self.n
        return {x: v for x, v in self.counts.items() if v >= thr}

    def memory_bytes(self) -> int:
        return (self.k - 1) * ENTRY_BYTES

    def describe(self) -> dict:
        return {"k": self.k}
