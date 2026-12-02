"""Space-Saving (Metwally, Agrawal & El Abbadi, 2005), heap-based implementation.

Keeps exactly k counters. A new item replaces the item with the SMALLEST counter and
inherits that counter's value plus one.

Guarantee:  estimate(x) - N/k <= f(x) <= estimate(x)   for every monitored item x, and
            every item with f(x) > N/k is monitored.
Cost:       O(k) space. Time O(log k) per replacement with the lazy heap below
            (the original paper reaches O(1) with the "stream-summary" structure).

Lazy heap: the heap holds exactly one entry (stored_count, item) per monitored item and
stored_count <= true counter. Counter increments do not touch the heap; the stale entry is
repaired only when it reaches the top while we look for the minimum.
"""
from __future__ import annotations

import heapq

from config import ENTRY_BYTES

from .base import HeavyHitterAlgorithm


class SpaceSaving(HeavyHitterAlgorithm):
    name = "SS"

    def __init__(self, k: int) -> None:
        super().__init__()
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.counts: dict[int, int] = {}
        self.heap: list[tuple[int, int]] = []

    def update(self, item: int) -> None:
        self.n += 1
        c = self.counts
        if item in c:
            c[item] += 1
            return
        heap = self.heap
        if len(c) < self.k:
            c[item] = 1
            heapq.heappush(heap, (1, item))
            return
        # table full: find the true minimum counter (repair stale heap entries on the way)
        while True:
            stored, victim = heap[0]
            actual = c[victim]
            if stored == actual:
                break
            heapq.heapreplace(heap, (actual, victim))
        del c[victim]
        c[item] = stored + 1
        heapq.heapreplace(heap, (stored + 1, item))

    def estimate(self, item: int) -> int:
        return self.counts.get(item, 0)

    def heavy_hitters(self, phi: float) -> dict[int, int]:
        thr = phi * self.n
        return {x: v for x, v in self.counts.items() if v >= thr}

    def memory_bytes(self) -> int:
        return self.k * ENTRY_BYTES

    def describe(self) -> dict:
        return {"k": self.k}
