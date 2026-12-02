"""Common interface implemented by every heavy-hitter algorithm in this project."""
from __future__ import annotations

from abc import ABC, abstractmethod


class HeavyHitterAlgorithm(ABC):
    """Streaming frequency summary.

    Items are non-negative Python ints. `n` is the number of items processed so far.
    """

    name: str = "base"
    deterministic: bool = True   # True if the output depends only on the stream

    def __init__(self) -> None:
        self.n = 0

    @abstractmethod
    def update(self, item: int) -> None:
        """Process one stream item."""

    @abstractmethod
    def estimate(self, item: int) -> int:
        """Estimated frequency of `item` (0 if the algorithm does not store it)."""

    @abstractmethod
    def heavy_hitters(self, phi: float) -> dict[int, int] | None:
        """Items reported as heavy (estimate >= phi * n) mapped to their estimates.

        Returns None only for the bare Count-Min table (CM-RAW), which cannot list items.
        """

    @abstractmethod
    def memory_bytes(self) -> int:
        """Memory in bytes under the accounting rule in config.py."""

    def describe(self) -> dict:
        """Size parameters (k, w, d) recorded in the result files."""
        return {}
