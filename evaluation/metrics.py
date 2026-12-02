"""Accuracy, error and timing metrics for one finished algorithm run."""
from __future__ import annotations

import time

import numpy as np

from algorithms.base import HeavyHitterAlgorithm


def precision_recall_f1(reported: set, true: set) -> tuple[float, float, float]:
    """Precision/recall/F1 of the reported heavy hitters against the true set.

    Conventions: empty report -> precision 1; no true heavy hitters -> recall 1.
    """
    tp = len(reported & true)
    precision = tp / len(reported) if reported else 1.0
    recall = tp / len(true) if true else 1.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def evaluate(alg: HeavyHitterAlgorithm, counts: np.ndarray, phi: float,
             rng: np.random.Generator, n_query: int = 20_000) -> tuple[dict, np.ndarray]:
    """Evaluate `alg` (after the whole stream was processed) against exact `counts`.

    `counts[i]` is the true frequency of item id i (np.bincount of the stream).
    Returns (metrics dict, signed error array estimate - truth over all distinct items).
    """
    n = int(counts.sum())
    assert alg.n == n, "algorithm did not see the whole stream"
    thr = phi * n
    hh_ids = np.flatnonzero(counts >= thr)
    reported = alg.heavy_hitters(phi)
    if reported is None:        # bare Count-Min table (CM-RAW) cannot report items
        p = r = f1 = float("nan")
        n_reported = float("nan")
    else:
        p, r, f1 = precision_recall_f1(set(reported), set(hh_ids.tolist()))
        n_reported = len(reported)

    ids = np.flatnonzero(counts)
    est = alg.estimate
    # query time: average over a random sample of distinct items
    sample = ids if len(ids) <= n_query else rng.choice(ids, size=n_query, replace=False)
    sample_list = sample.tolist()
    t0 = time.perf_counter()
    for i in sample_list:
        est(i)
    query_us = (time.perf_counter() - t0) / max(1, len(sample_list)) * 1e6

    # accuracy over all distinct items
    estimates = np.fromiter((est(i) for i in ids.tolist()), dtype=np.int64, count=len(ids))
    diff = estimates - counts[ids]
    if len(hh_ids):
        hh_est = np.fromiter((est(i) for i in hh_ids.tolist()), dtype=np.float64, count=len(hh_ids))
        rel_err = float(np.mean(np.abs(hh_est - counts[hh_ids]) / counts[hh_ids]))
    else:
        rel_err = float("nan")
    metrics = {
        "n_distinct": len(ids), "n_true_hh": len(hh_ids), "n_reported": n_reported,
        "precision": p, "recall": r, "f1": f1,
        "avg_rel_err_hh": rel_err,
        "max_over": int(max(0, diff.max())), "max_under": int(max(0, (-diff).max())),
        "mean_abs_err_over_n": float(np.abs(diff).mean() / n),
        "mean_over_n": float(np.maximum(diff, 0).mean() / n),
        "query_us": query_us,
    }
    return metrics, diff
