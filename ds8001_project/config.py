"""Central configuration for the DS8001 heavy-hitters project.

Everything that defines an experiment (grids, seeds, memory rule) lives here so the
report, the README and the code never disagree.

Memory rule (used for ALL algorithms, see report Section 4):
    every stored key costs KEY_BYTES and every stored counter costs COUNT_BYTES.
    Python object overhead, hash-table slack and heap pointers are NOT counted; this is
    a deliberate "accounting" rule so that the comparison is fair and reproducible.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "results" / "raw"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

# ----------------------------------------------------------------------------- basics
BASE_SEED = 42            # every random seed is derived from this number
UNIVERSE = 100_000        # number of distinct possible items in synthetic streams
PHI = 0.001               # heavy-hitter threshold: item is heavy if frequency >= PHI * N
DELTA = 0.01              # Count-Min failure probability (sets the number of rows d)

KEY_BYTES = 8             # memory rule: one stored key
COUNT_BYTES = 8           # memory rule: one stored counter
ENTRY_BYTES = KEY_BYTES + COUNT_BYTES

# ----------------------------------------------------------------------------- grids
EPS_GRID = [0.004, 0.002, 0.001, 0.0005, 0.00025]   # E1 / E6: defines the memory budget
EPS_DEFAULT = 0.001                                  # E2 / E4
ALPHAS_E1 = [1.0, 1.5]                               # Zipf skew values for E1
ALPHAS_E2 = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]          # skew sweep for E2 / E5
K_GRID_E3A = [100, 200, 500, 1000, 2000]            # counters for MG / SS (E3a)
E3B_EPS = [0.02, 0.01, 0.005, 0.002]                # Count-Min epsilon values (E3b)
E3B_DELTA = [0.3, 0.1, 0.01]                         # Count-Min delta values (E3b)
E3B_ALPHAS = [0.5, 1.0]
E4_EPS = 0.001
E4_ALPHA = 1.0
E4_MEM_MAX_N = 1_000_000   # tracemalloc (real Python memory) is only measured up to this N

# ----------------------------------------------------------------------------- presets
# "quick"  : smoke test, finishes in a few minutes, numbers are NOT for the report.
# "full"   : the settings reported in the final report.
PRESETS = {
    "quick": dict(n=100_000, seeds=3, n_e3b=50_000,
                  n_grid_e4=[20_000, 50_000, 100_000], e4_repeats=2),
    "full": dict(n=1_000_000, seeds=30, n_e3b=200_000,
                 n_grid_e4=[100_000, 300_000, 1_000_000, 3_000_000, 10_000_000],
                 e4_repeats=5),
}


def stream_seed(seed_index: int, alpha: float) -> int:
    """Seed of the synthetic stream for repetition `seed_index` and skew `alpha`."""
    return BASE_SEED * 1_000_003 + 1_009 * seed_index + int(round(alpha * 100))


def hash_seed(seed_index: int) -> int:
    """Seed for the random hash functions of Count-Min for repetition `seed_index`."""
    return BASE_SEED * 7_919 + seed_index
