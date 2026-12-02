"""Count-Min Sketch (Cormode & Muthukrishnan, 2005) with an optional conservative update.

A d x w table of counters. Row r uses its own 2-universal hash function

    h_r(x) = ((a_r * x + b_r) mod p) mod w ,   p = 2**61 - 1 (prime), a_r in [1, p-1], b_r in [0, p-1].

Standard update : add 1 to the d cells of the item.
Conservative    : only raise the cells whose value is below (current minimum + 1).
Query           : minimum of the d cells  -> never underestimates.

With w = ceil(e / eps) and d = ceil(ln(1 / delta)):
    P[ estimate(x) - f(x) > eps * N ] <= delta        (standard update).
Conservative update keeps the same guarantee and is never worse than the standard update
for the same hash functions, but it is no longer a linear sketch (cannot be merged / deleted).

A Count-Min table cannot list items, so to REPORT heavy hitters we also keep a small
candidate dictionary (capacity ceil(1/phi)) of items whose estimate passed phi * (items so
far). Its memory is charged to the sketch (ENTRY_BYTES per slot). `track=False` gives the
bare sketch (used only to time the raw update cost).
"""
from __future__ import annotations

import math
import random

from config import COUNT_BYTES, ENTRY_BYTES

from .base import HeavyHitterAlgorithm

PRIME = (1 << 61) - 1


class CountMin(HeavyHitterAlgorithm):
    deterministic = False

    def __init__(self, w: int, d: int, seed: int, conservative: bool = False,
                 phi: float = 0.001, track: bool = True) -> None:
        super().__init__()
        if w < 1 or d < 1:
            raise ValueError("w and d must be positive")
        self.w, self.d = w, d
        self.conservative = conservative
        self.track = track
        self.phi = phi
        self.cap = math.ceil(1.0 / phi)
        rng = random.Random(seed)
        self.ab = [(rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(d)]
        self.rows = [[0] * w for _ in range(d)]
        self.cand: dict[int, int] = {}
        self.name = ("CM-CU" if conservative else "CM") if track else "CM-RAW"

    @classmethod
    def from_eps_delta(cls, eps: float, delta: float, seed: int, **kw) -> "CountMin":
        return cls(w=math.ceil(math.e / eps), d=math.ceil(math.log(1.0 / delta)),
                   seed=seed, **kw)

    # ------------------------------------------------------------------ core operations
    def update(self, item: int) -> None:
        self.n += 1
        w = self.w
        cells = [(row, ((a * item + b) % PRIME) % w) for row, (a, b) in zip(self.rows, self.ab)]
        if self.conservative:
            new = min(row[i] for row, i in cells) + 1
            for row, i in cells:
                if row[i] < new:
                    row[i] = new
            est = new
        else:
            for row, i in cells:
                row[i] += 1
            est = min(row[i] for row, i in cells) if self.track else 0
        if self.track:
            self._track(item, est)

    def estimate(self, item: int) -> int:
        w = self.w
        return min(row[((a * item + b) % PRIME) % w] for row, (a, b) in zip(self.rows, self.ab))

    def _track(self, item: int, est: int) -> None:
        cand = self.cand
        thr = self.phi * self.n
        if item in cand:
            cand[item] = est
        elif est >= thr:
            if len(cand) >= self.cap:
                for key in [x for x, v in cand.items() if v < thr]:   # drop stale entries
                    del cand[key]
                if len(cand) >= self.cap:
                    victim = min(cand, key=cand.get)
                    if cand[victim] >= est:
                        return
                    del cand[victim]
            cand[item] = est

    def heavy_hitters(self, phi: float) -> dict[int, int] | None:
        if not self.track:      # bare sketch: it cannot list items (returns None)
            return None
        thr = phi * self.n
        out = {}
        for x in self.cand:
            e = self.estimate(x)
            if e >= thr:
                out[x] = e
        return out

    def memory_bytes(self) -> int:
        table = self.w * self.d * COUNT_BYTES
        return table + (self.cap * ENTRY_BYTES if self.track else 0)

    def describe(self) -> dict:
        return {"w": self.w, "d": self.d}
