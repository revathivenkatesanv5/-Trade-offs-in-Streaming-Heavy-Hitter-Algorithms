# DS8001 Project: Accuracy–Memory–Time Trade-offs in Streaming Heavy-Hitter Algorithms

**Authors:** Priyanka Pooladasalu and Revathi Venkatesan

Compares three streaming algorithms for finding frequent items — **Misra-Gries**, **Space-Saving** and
**Count-Min Sketch** (standard and conservative update) — against exact counting, on synthetic Zipf streams
and real data. All algorithms are implemented from scratch in pure Python (no sketching libraries).

## Requirements

* Python **3.11 or later** (developed and tested with Python 3.13)
* Libraries (see `requirements.txt`; tested versions in brackets): numpy (2.5), pandas (3.0), scipy (1.18),
  matplotlib (3.11), scikit-learn (1.9, only used to download the 20 Newsgroups corpus for E6)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Folder layout

```
config.py                  all grids, thresholds, seeds and the memory-accounting rule
algorithms/                misra_gries.py, space_saving.py, count_min.py, exact.py, base.py (interface)
data_utils/                synthetic.py (Zipf streams), real.py (real-data loaders)
evaluation/                metrics.py (precision/recall/error/timing), experiments.py (E1-E6 definitions)
run_experiments.py         command-line entry point that runs experiments -> results/raw/*.csv
analyze.py                 raw CSVs -> results/tables/*.csv and results/figures/*.png|pdf
tests/test_algorithms.py   unit tests (guarantees checked against exact counting)
results/                   created by the scripts (raw/, tables/, figures/)
```

## Reproducing the results

```bash
python -m unittest discover -s tests -v          # 1. unit tests (a few seconds)

python run_experiments.py all --preset quick     # 2. smoke test of E1-E4 (about 1 minute); not for the report

python run_experiments.py E3a --preset full      # 3. the experiments reported in the paper
python run_experiments.py E3b --preset full
python run_experiments.py E1  --preset full --workers 2
python run_experiments.py E2  --preset full --workers 2
python run_experiments.py E4  --preset full      # timing: run alone, nothing else running on the machine
python run_experiments.py E6  --preset full --dataset 20ng --max-items 2000000   # real data: 20 Newsgroups words

python analyze.py                                # 4. tables + figures (also produces E5 from E1 and E2)
```

`python run_experiments.py all --preset full` runs E3a, E3b, E1, E2 and E4 in this order.
Command-line options: `--workers N` (parallel processes), `--n` and `--seeds` (override the preset).

### Experiments

| ID  | Question | Output |
| --- | --- | --- |
| E1  | Accuracy vs memory at an equal byte budget (Zipf alpha 1.0 and 1.5) | `E1_accuracy_vs_memory` |
| E2  | Effect of skew (alpha 0.5–2.0) at a fixed budget | `E2_skew` |
| E3a | Observed error of Misra-Gries / Space-Saving vs the N/k bound | `E3a_deterministic_bounds` |
| E3b | Count-Min failure rate (error > eps·N) vs delta | `E3b_countmin_failure_rate` |
| E4  | Update throughput, query time and memory vs stream length N | `E4_scaling` |
| E5  | Conservative vs standard update (computed from E1 and E2) | `E5_conservative_update` |
| E6  | Accuracy and error on the real-world 20 Newsgroups corpus | `E6_real_data` |

### Real data (E6)

Dataset specifications for `--dataset` (repeatable):

* `20ng` — word stream of the 20 Newsgroups corpus (downloaded by scikit-learn on first use)
* `text:PATH` — any plain-text file, split into lower-case words
* `csv:PATH:COLUMN` — one column of a CSV file (for example a client IP or URL column of a web-server log)
* `log:PATH:FIELD` — whitespace-separated log lines, FIELD is the 0-based field index (host = 0 in Common Log Format)

The order of the data is kept as in the file. The sources and download dates of the datasets used
for the report are listed in the report (Section 3).

## Design decisions (details in the report)

* **Memory rule** (`config.py`): every stored key costs 8 bytes and every counter 8 bytes; Python overhead is not
  counted, so all algorithms are charged the same way. E4 additionally measures real Python memory with `tracemalloc`.
* **Equal memory**: Count-Min is built for each epsilon (w = ceil(e/eps), d = ceil(ln(1/delta)), delta = 0.01);
  Misra-Gries and Space-Saving receive the same number of bytes (k = bytes / 16).
* **Count-Min heavy hitters**: a Count-Min table cannot list items, so it also keeps a candidate dictionary of
  ceil(1/phi) slots whose bytes are charged to it. `CM-RAW` is the bare table (used only to time the raw update).
* **Reported set**: every algorithm reports the items whose estimate is at least phi·N (phi = 0.001).
* **Randomness**: every seed is derived from `BASE_SEED = 42` in `config.py` (`stream_seed`, `hash_seed`).
  Repetition s uses a different stream and different hash functions. The `full` preset uses 30 repetitions
  (E4: 5, E3a: 10). Misra-Gries and Space-Saving are deterministic for a given stream.
* **Statistics**: tables report means with 95% confidence intervals (Student t over repetitions).

## Own implementation vs external code

Everything in `algorithms/`, `data_utils/`, `evaluation/`, `run_experiments.py` and `analyze.py` was written for
this project. External libraries are used only for array handling (numpy), tables (pandas), the t-distribution
(scipy), plots (matplotlib) and downloading the 20 Newsgroups corpus (scikit-learn).
