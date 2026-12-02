"""Loaders that turn real data into integer streams (item ids by first appearance).

The ORDER of the data is kept exactly as in the source (streams must not be shuffled).
Supported sources (command-line spec, see run_experiments.py E6):
    20ng                      word stream of the 20 Newsgroups corpus (scikit-learn, downloads once)
    text:PATH                 any plain-text file, split into lower-case words
    csv:PATH:COLUMN           one column of a CSV file (e.g. the IP address or URL of a web log)
    log:PATH:FIELD            whitespace-separated log lines, FIELD = 0-based field index
                              (e.g. field 0 = client host in Common Log Format)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_WORD = re.compile(r"[a-z]+")


def _ids_from_tokens(tokens) -> np.ndarray:
    """Map tokens (any hashable) to ints in order of first appearance."""
    vocab: dict = {}
    out = np.fromiter((vocab.setdefault(t, len(vocab)) for t in tokens), dtype=np.int64)
    return out


def load_20newsgroups(max_items: int | None = None) -> tuple[np.ndarray, str]:
    from sklearn.datasets import fetch_20newsgroups   # downloads ~14 MB on first use

    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    tokens: list[str] = []
    for doc in data.data:
        tokens.extend(_WORD.findall(doc.lower()))
        if max_items and len(tokens) >= max_items:
            break
    if max_items:
        tokens = tokens[:max_items]
    return _ids_from_tokens(tokens), "20 Newsgroups words"


def load_text(path: str, max_items: int | None = None) -> tuple[np.ndarray, str]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore").lower()
    tokens = _WORD.findall(text)
    if max_items:
        tokens = tokens[:max_items]
    return _ids_from_tokens(tokens), f"text:{Path(path).name}"


def load_csv_column(path: str, column: str, max_items: int | None = None) -> tuple[np.ndarray, str]:
    import pandas as pd

    series = pd.read_csv(path, usecols=[column], nrows=max_items)[column].dropna()
    codes, _ = pd.factorize(series, sort=False)   # codes follow first appearance
    return codes.astype(np.int64), f"csv:{Path(path).name}:{column}"


def load_log_field(path: str, field: int, max_items: int | None = None) -> tuple[np.ndarray, str]:
    tokens = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) > field:
                tokens.append(parts[field])
            if max_items and len(tokens) >= max_items:
                break
    return _ids_from_tokens(tokens), f"log:{Path(path).name}:{field}"


def load_dataset(spec: str, max_items: int | None = None) -> tuple[np.ndarray, str]:
    """Parse a spec such as '20ng', 'text:book.txt', 'csv:logs.csv:ip', 'log:access.log:0'."""
    if spec == "20ng":
        return load_20newsgroups(max_items)
    kind, _, rest = spec.partition(":")
    if kind == "text":
        return load_text(rest, max_items)
    if kind == "csv":
        path, _, column = rest.rpartition(":")
        return load_csv_column(path, column, max_items)
    if kind == "log":
        path, _, field = rest.rpartition(":")
        return load_log_field(path, int(field), max_items)
    raise ValueError(f"unknown dataset spec: {spec!r}")
