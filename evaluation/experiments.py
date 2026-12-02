"""Experiment definitions (E1-E4, E6) and the worker that runs them.

One *task* = one stream (a synthetic stream with a given seed, or a real dataset) plus a list
of algorithm configurations that are all run on that SAME stream. Tasks are independent, so
they can be spread over several processes. Every task returns plain dict rows that are written
to results/raw/<experiment>.csv.

E1  accuracy vs memory (equal-memory comparison), two skew values
E2  effect of skew at a fixed memory budget
E3a deterministic error bounds of Misra-Gries and Space-Saving (observed error vs N/k)
E3b Count-Min failure rate vs delta (observed fraction of items with error > eps*N)
E4  time and memory scaling with the stream length N
E5  conservative update vs standard update (analysis of E1 + E2, no extra runs)
E6  real data
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import platform
import sys
import time
import tracemalloc

import numpy as np

import config as cfg
from algorithms import budget_from_eps, make_algorithm
from data_utils import load_dataset, zipf_stream
from evaluation.metrics import evaluate

FIELDS = [
    "exp", "dataset", "alpha", "n", "seed", "algorithm", "eps_tag", "delta", "phi",
    "budget_bytes", "memory_bytes", "py_mem_bytes", "k", "w", "d",
    "n_distinct", "n_true_hh", "n_reported", "precision", "recall", "f1",
    "avg_rel_err_hh", "max_over", "max_under", "bound", "viol_rate",
    "mean_abs_err_over_n", "mean_over_n", "update_s", "updates_per_s", "query_us",
]


# ----------------------------------------------------------------------------- worker
def _measure_python_memory(c: dict, stream_list: list, phi: float, delta: float, seed: int) -> int:
    """Peak Python memory (bytes) used by the summary itself, via tracemalloc."""
    tracemalloc.start()
    alg = make_algorithm(c["alg"], phi=phi, seed=seed, delta=delta, **c["params"])
    upd = alg.update
    for x in stream_list:
        upd(x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def run_task(task: dict) -> list[dict]:
    """Run all configurations of one task on one stream; return result rows."""
    stream = task.get("stream")
    if stream is None:
        stream = zipf_stream(task["n"], task["alpha"], cfg.UNIVERSE, task["stream_seed"])
    counts = np.bincount(stream)
    stream_list = stream.tolist()
    rng = np.random.default_rng(task["stream_seed"])
    n = len(stream_list)
    rows = []
    for c in task["configs"]:
        delta = c.get("delta", task["delta"])
        alg = make_algorithm(c["alg"], phi=task["phi"], seed=task["hash_seed"],
                             delta=delta, **c["params"])
        upd = alg.update
        t0 = time.perf_counter()
        for x in stream_list:
            upd(x)
        elapsed = time.perf_counter() - t0
        metrics, diff = evaluate(alg, counts, task["phi"], rng)
        desc = alg.describe()
        row = {
            "exp": task["exp"], "dataset": task["dataset"], "alpha": task.get("alpha", ""),
            "n": n, "seed": task["seed"], "algorithm": c["alg"], "eps_tag": c.get("eps_tag", ""),
            "delta": delta, "phi": task["phi"], "budget_bytes": c.get("budget", ""),
            "memory_bytes": alg.memory_bytes(), "k": desc.get("k", ""),
            "w": desc.get("w", ""), "d": desc.get("d", ""),
            "update_s": elapsed, "updates_per_s": n / elapsed,
        }
        row.update(metrics)
        if c["alg"] in ("MG", "SS"):
            row["bound"] = n / desc["k"]
        if c.get("eps_exact"):
            row["bound"] = c["eps_tag"] * n
            row["viol_rate"] = float(np.mean(diff > c["eps_tag"] * n))
        if c.get("measure_mem"):
            row["py_mem_bytes"] = _measure_python_memory(c, stream_list, task["phi"], delta,
                                                         task["hash_seed"])
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- builders
def _budget_cfgs(eps_list, algs=("MG", "SS", "CM", "CM-CU"), exact=True, measure_mem=False):
    out = [dict(alg="EXACT", params={}, eps_tag="", measure_mem=measure_mem)] if exact else []
    for eps in eps_list:
        b = budget_from_eps(eps)
        for a in algs:
            out.append(dict(alg=a, params={"budget": b}, eps_tag=eps, budget=b,
                            measure_mem=measure_mem))
    return out


def _synthetic_task(exp, alpha, n, s, configs):
    return dict(exp=exp, dataset="zipf", alpha=alpha, n=n, seed=s,
                stream_seed=cfg.stream_seed(s, alpha), hash_seed=cfg.hash_seed(s),
                phi=cfg.PHI, delta=cfg.DELTA, configs=configs)


def build_tasks(exp: str, preset: dict, datasets=None, max_items=None) -> list[dict]:
    n, seeds = preset["n"], preset["seeds"]
    if exp == "E1":
        c = _budget_cfgs(cfg.EPS_GRID)
        return [_synthetic_task("E1", a, n, s, c) for a in cfg.ALPHAS_E1 for s in range(seeds)]
    if exp == "E2":
        c = _budget_cfgs([cfg.EPS_DEFAULT])
        return [_synthetic_task("E2", a, n, s, c) for a in cfg.ALPHAS_E2 for s in range(seeds)]
    if exp == "E3a":
        c = [dict(alg=a, params={"k": k}, eps_tag="") for k in cfg.K_GRID_E3A for a in ("MG", "SS")]
        return [_synthetic_task("E3a", 1.0, n, s, c) for s in range(min(seeds, 10))]
    if exp == "E3b":
        c = [dict(alg="CM-RAW", params={"eps": e}, eps_tag=e, delta=d, eps_exact=True)
             for e in cfg.E3B_EPS for d in cfg.E3B_DELTA]
        return [_synthetic_task("E3b", a, preset["n_e3b"], s, c)
                for a in cfg.E3B_ALPHAS for s in range(seeds)]
    if exp == "E4":
        tasks = []
        for big_n in preset["n_grid_e4"]:
            c = _budget_cfgs([cfg.E4_EPS], algs=("MG", "SS", "CM", "CM-CU", "CM-RAW"),
                             measure_mem=big_n <= cfg.E4_MEM_MAX_N)
            for rep in range(preset["e4_repeats"]):
                tasks.append(_synthetic_task("E4", cfg.E4_ALPHA, big_n, rep, c))
        return tasks
    if exp == "E6":
        tasks = []
        for spec in datasets or []:
            stream, label = load_dataset(spec, max_items)
            n_hh = int((np.bincount(stream) >= cfg.PHI * len(stream)).sum())
            print(f"  loaded {label}: {len(stream):,} items, {len(np.unique(stream)):,} distinct, "
                  f"{n_hh} true heavy hitters at phi={cfg.PHI}")
            if n_hh < 10:
                print("  WARNING: fewer than 10 heavy hitters - precision/recall will be "
                      "degenerate. Pick a more skewed column/dataset or a smaller PHI in config.py.")
            full = _budget_cfgs(cfg.EPS_GRID)
            cm_only = _budget_cfgs(cfg.EPS_GRID, algs=("CM", "CM-CU"), exact=False)
            for s in range(preset["seeds"]):
                tasks.append(dict(exp="E6", dataset=label, alpha="", n=len(stream), seed=s,
                                  stream_seed=cfg.stream_seed(s, 0), hash_seed=cfg.hash_seed(s),
                                  phi=cfg.PHI, delta=cfg.DELTA, stream=stream,
                                  configs=full if s == 0 else cm_only))
        return tasks
    raise ValueError(f"unknown experiment {exp}")


# ----------------------------------------------------------------------------- driver
def _write_environment() -> None:
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    info = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": mp.cpu_count(),
            "numpy": np.__version__}
    try:
        import pandas, scipy, matplotlib
        info.update(pandas=pandas.__version__, scipy=scipy.__version__,
                    matplotlib=matplotlib.__version__)
    except ImportError:
        pass
    (cfg.RAW_DIR / "environment.json").write_text(json.dumps(info, indent=2))


def run_experiment(exp: str, preset_name: str, workers: int, n: int | None = None,
                   seeds: int | None = None, datasets=None, max_items=None) -> None:
    preset = dict(cfg.PRESETS[preset_name])
    if n:
        preset["n"] = n
    if seeds:
        preset["seeds"] = seeds
    if exp == "E4":
        workers = 1   # timing must not compete with other processes for the CPU
    _write_environment()
    tasks = build_tasks(exp, preset, datasets, max_items)
    if not tasks:
        print(f"{exp}: nothing to run")
        return
    out_path = cfg.RAW_DIR / f"{exp}.csv"
    print(f"{exp}: {len(tasks)} tasks, preset={preset_name}, workers={workers} -> {out_path}")
    t_start = time.time()
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, restval="", extrasaction="ignore")
        writer.writeheader()

        def handle(i, rows):
            writer.writerows(rows)
            fh.flush()
            el = time.time() - t_start
            eta = el / i * (len(tasks) - i)
            print(f"  task {i}/{len(tasks)} done  elapsed {el/60:.1f} min  eta {eta/60:.1f} min",
                  flush=True)

        if workers <= 1:
            for i, t in enumerate(tasks, 1):
                handle(i, run_task(t))
        else:
            with mp.Pool(workers) as pool:
                for i, rows in enumerate(pool.imap_unordered(run_task, tasks), 1):
                    handle(i, rows)
    print(f"{exp}: finished in {(time.time() - t_start) / 60:.1f} min")
