"""Command-line entry point: run one experiment (or all synthetic ones).

Examples
    python run_experiments.py E1 --preset quick
    python run_experiments.py all --preset full --workers 2
    python run_experiments.py E4 --preset full                 # always runs on 1 process
    python run_experiments.py E6 --dataset 20ng --dataset csv:logs.csv:ip --preset full
"""
from __future__ import annotations

import argparse
import multiprocessing as mp

from evaluation.experiments import run_experiment

SYNTHETIC = ["E3a", "E3b", "E1", "E2", "E4"]   # E4 last: it needs an otherwise idle machine


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("experiment", choices=["E1", "E2", "E3a", "E3b", "E4", "E6", "all"])
    p.add_argument("--preset", choices=["quick", "full"], default="quick")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1),
                   help="parallel processes (E4 always uses 1)")
    p.add_argument("--n", type=int, help="override the stream length of the preset")
    p.add_argument("--seeds", type=int, help="override the number of repetitions of the preset")
    p.add_argument("--dataset", action="append", default=[],
                   help="E6 only; 20ng | text:PATH | csv:PATH:COLUMN | log:PATH:FIELD (repeatable)")
    p.add_argument("--max-items", type=int, default=2_000_000,
                   help="E6 only; use at most this many items of each real dataset")
    a = p.parse_args()

    todo = SYNTHETIC if a.experiment == "all" else [a.experiment]
    for exp in todo:
        run_experiment(exp, a.preset, a.workers, a.n, a.seeds, a.dataset, a.max_items)


if __name__ == "__main__":
    main()
