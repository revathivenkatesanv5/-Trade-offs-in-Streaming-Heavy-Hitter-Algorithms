"""Turn results/raw/*.csv into summary tables (results/tables) and figures (results/figures).

    python analyze.py

Averages are reported with 95% confidence intervals (Student t over the repetitions).
Figures are produced for every experiment whose raw CSV exists; E5 is derived from E1 + E2.
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config as cfg

warnings.filterwarnings("ignore", category=RuntimeWarning)

COLORS = {"MG": "#1f77b4", "SS": "#2ca02c", "CM": "#d62728", "CM-CU": "#ff7f0e",
          "CM-RAW": "#9467bd", "EXACT": "#7f7f7f"}
MAIN = ["MG", "SS", "CM", "CM-CU"]
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


# ----------------------------------------------------------------------------- helpers
def load(exp: str) -> pd.DataFrame | None:
    path = cfg.RAW_DIR / f"{exp}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if len(df) else None


def summarize(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """Mean, 95% CI half-width and count of `cols` grouped by `by`."""
    out = df.groupby(by, dropna=False)[cols].agg(["mean", "std", "count"])
    res = pd.DataFrame(index=out.index)
    for c in cols:
        n = out[(c, "count")]
        sem = out[(c, "std")] / np.sqrt(n)
        tcrit = pd.Series([stats.t.ppf(0.975, m - 1) if m > 1 else np.nan for m in n], index=n.index)
        res[c] = out[(c, "mean")]
        res[c + "_ci95"] = (sem * tcrit).fillna(0.0)
    res["runs"] = out[(cols[0], "count")]
    return res.reset_index()


def save_table(df: pd.DataFrame, name: str) -> None:
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.TABLE_DIR / f"{name}.csv", index=False, float_format="%.6g")


def save_fig(fig, name: str) -> None:
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / f"{name}.png")
    fig.savefig(cfg.FIG_DIR / f"{name}.pdf")
    plt.close(fig)


def line(ax, x, y, ci, alg, label=None, **kw):
    ax.plot(x, y, marker="o", ms=3.5, color=COLORS[alg], label=label or alg, **kw)
    ax.fill_between(x, np.asarray(y) - np.asarray(ci), np.asarray(y) + np.asarray(ci),
                    color=COLORS[alg], alpha=0.15, lw=0)


def plain_log_x(ax):
    """Log x-axis with readable plain numbers instead of 4x10^1 style labels."""
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def kb(series):
    return series / 1024.0


# ----------------------------------------------------------------------------- E1
def accuracy_vs_memory(df: pd.DataFrame, group_cols: list[str], title_fmt, name: str) -> None:
    """Figure with F1 (top) and relative error of heavy hitters (bottom) vs memory."""
    keys = df[group_cols].drop_duplicates().sort_values(group_cols).values.tolist()
    fig, axes = plt.subplots(2, len(keys), figsize=(4.2 * len(keys), 6.2), squeeze=False)
    for j, key in enumerate(keys):
        sub = df.copy()
        for col, val in zip(group_cols, key):
            sub = sub[sub[col] == val]
        s = summarize(sub[sub.algorithm.isin(MAIN)], ["algorithm", "eps_tag"],
                      ["memory_bytes", "f1", "avg_rel_err_hh"])
        for alg in MAIN:
            a = s[s.algorithm == alg].sort_values("memory_bytes")
            if a.empty:
                continue
            line(axes[0][j], kb(a.memory_bytes), a.f1, a.f1_ci95, alg)
            line(axes[1][j], kb(a.memory_bytes), a.avg_rel_err_hh, a.avg_rel_err_hh_ci95, alg)
        ex = sub[sub.algorithm == "EXACT"].memory_bytes.mean()
        axes[0][j].set_ylim(top=1.02)
        for ax in axes[:, j]:
            plain_log_x(ax)
            if not np.isnan(ex):
                ax.axvline(ex / 1024, color=COLORS["EXACT"], ls="--", lw=1,
                           label="exact counter")
            ax.set_xlabel("memory (KB, accounting rule)")
        axes[0][j].set_title(title_fmt(key))
        axes[0][j].set_ylabel("F1 of reported heavy hitters")
        axes[1][j].set_ylabel("avg relative error on true heavy hitters")
        axes[1][j].set_yscale("symlog", linthresh=1e-4)   # symlog: errors can be exactly 0
    axes[0][0].legend(fontsize=7)
    save_fig(fig, name)
    save_table(summarize(df[df.algorithm.isin(MAIN + ["EXACT"])], group_cols + ["algorithm", "eps_tag"],
                         ["memory_bytes", "precision", "recall", "f1", "avg_rel_err_hh",
                          "mean_abs_err_over_n", "max_over", "max_under", "n_true_hh"]), name)


def e1(df):
    accuracy_vs_memory(df, ["alpha"], lambda k: f"Zipf skew alpha={k[0]:g}", "E1_accuracy_vs_memory")


# ----------------------------------------------------------------------------- E2
def e2(df):
    s = summarize(df[df.algorithm.isin(MAIN)], ["algorithm", "alpha"],
                  ["f1", "avg_rel_err_hh", "mean_abs_err_over_n", "n_true_hh", "precision", "recall"])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for alg in MAIN:
        a = s[s.algorithm == alg].sort_values("alpha")
        line(axes[0], a.alpha, a.f1, a.f1_ci95, alg)
        line(axes[1], a.alpha, a.avg_rel_err_hh, a.avg_rel_err_hh_ci95, alg)
        line(axes[2], a.alpha, a.mean_abs_err_over_n, a.mean_abs_err_over_n_ci95, alg)
    axes[0].set_ylabel("F1 of reported heavy hitters")
    axes[1].set_ylabel("avg relative error on true heavy hitters")
    axes[2].set_ylabel("mean |error| over all items / N")
    for ax in axes:
        ax.set_xlabel("Zipf skew alpha")
    axes[1].set_yscale("symlog", linthresh=1e-4)
    axes[2].set_yscale("symlog", linthresh=1e-6)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"E2: effect of skew at a fixed memory budget (eps={cfg.EPS_DEFAULT})", y=1.02)
    save_fig(fig, "E2_skew")
    save_table(s, "E2_skew")


# ----------------------------------------------------------------------------- E3a
def e3a(df):
    d = df.copy()
    d["over_ratio"] = d.max_over / d.bound
    d["under_ratio"] = d.max_under / d.bound
    s = summarize(d, ["algorithm", "k"], ["over_ratio", "under_ratio", "bound", "max_over", "max_under"])
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for alg, col, lab in (("MG", "under_ratio", "MG: max underestimate / (N/k)"),
                          ("SS", "over_ratio", "SS: max overestimate / (N/k)"),
                          ("SS", "under_ratio", "SS: max underestimate / (N/k)")):
        a = s[s.algorithm == alg].sort_values("k")
        ls = "--" if col == "under_ratio" and alg == "SS" else "-"
        ax.plot(a.k, a[col], marker="o", ms=3.5, color=COLORS[alg], ls=ls, label=lab)
    ax.axhline(1.0, color="black", lw=1, ls=":", label="theoretical bound (ratio = 1)")
    ax.set_xscale("log")
    ax.set_xlabel("number of counters k")
    ax.set_ylabel("observed error / (N/k)")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=7)
    ax.set_title("E3a: how tight are the deterministic bounds?")
    save_fig(fig, "E3a_deterministic_bounds")
    save_table(s, "E3a_deterministic_bounds")


# ----------------------------------------------------------------------------- E3b
def e3b(df):
    s = summarize(df, ["alpha", "eps_tag", "delta"], ["viol_rate", "max_over"])
    s["viol_rate_floor"] = s.viol_rate.clip(lower=1e-7)
    fig, axes = plt.subplots(1, len(cfg.E3B_ALPHAS), figsize=(4.8 * len(cfg.E3B_ALPHAS), 3.8),
                             squeeze=False, sharey=True)
    for ax, alpha in zip(axes[0], cfg.E3B_ALPHAS):
        for i, eps in enumerate(cfg.E3B_EPS):
            a = s[(s.alpha == alpha) & (s.eps_tag == eps)].sort_values("delta")
            ax.plot(a.delta, a.viol_rate_floor, marker="o", ms=4, label=f"eps={eps:g}",
                    color=plt.cm.viridis(i / max(1, len(cfg.E3B_EPS) - 1)))
        ax.plot(cfg.E3B_DELTA, cfg.E3B_DELTA, color="black", ls=":", label="y = delta (bound)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("delta (allowed failure probability)")
        ax.set_title(f"alpha={alpha:g}")
    axes[0][0].set_ylabel("observed fraction of items with error > eps*N")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("E3b: Count-Min failure rate vs delta (points at 1e-7 mean 'no violation seen')", y=1.02)
    save_fig(fig, "E3b_countmin_failure_rate")
    save_table(s.drop(columns="viol_rate_floor"), "E3b_countmin_failure_rate")


# ----------------------------------------------------------------------------- E4
def e4(df):
    s = summarize(df[df.algorithm != "EXACT"], ["algorithm", "n"],
                  ["updates_per_s", "query_us", "memory_bytes", "py_mem_bytes"])
    ex = summarize(df[df.algorithm == "EXACT"], ["algorithm", "n"],
                   ["updates_per_s", "query_us", "memory_bytes", "py_mem_bytes"])
    save_table(pd.concat([s, ex]), "E4_scaling")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for alg in ["MG", "SS", "CM", "CM-CU", "CM-RAW"]:
        a = s[s.algorithm == alg].sort_values("n")
        y, c = a.updates_per_s.values / 1e6, a.updates_per_s_ci95.values / 1e6
        axes[0].plot(a.n, y, marker="o", ms=3.5, color=COLORS[alg], label=alg)
        axes[0].fill_between(a.n, np.maximum(y - c, y * 0.5), y + c, color=COLORS[alg],
                             alpha=0.15, lw=0)
    axes[0].set_yscale("log")
    a = ex.sort_values("n")
    axes[0].plot(a.n, a.updates_per_s / 1e6, color=COLORS["EXACT"], ls="--", marker="o", ms=3,
                 label="EXACT")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("stream length N")
    axes[0].set_ylabel("update throughput (million items / s)")
    axes[0].legend(fontsize=7)
    qs = s[s.n == s.n.max()].set_index("algorithm")
    axes[1].bar(qs.index, qs.query_us, color=[COLORS[x] for x in qs.index])
    axes[1].set_ylabel(f"query time (microseconds), N={int(s.n.max()):,}")
    # memory: accounted vs real Python memory at the largest N with tracemalloc data
    m = pd.concat([s, ex])
    m = m[m.py_mem_bytes.notna()]
    if not m.empty:
        top = m[m.n == m.n.max()].set_index("algorithm").reindex(
            ["MG", "SS", "CM", "CM-CU", "CM-RAW", "EXACT"]).dropna(subset=["py_mem_bytes"])
        x = np.arange(len(top))
        axes[2].bar(x - 0.2, kb(top.memory_bytes), 0.4, label="accounting rule", color="#bbbbbb")
        axes[2].bar(x + 0.2, kb(top.py_mem_bytes), 0.4, label="real Python (tracemalloc)",
                    color="#555555")
        axes[2].set_xticks(x, top.index)
        axes[2].set_ylabel(f"memory (KB), N={int(top.n.iloc[0]):,}")
        axes[2].set_yscale("log")
        axes[2].legend(fontsize=7)
    fig.suptitle("E4: running time and memory", y=1.02)
    save_fig(fig, "E4_scaling")


# ----------------------------------------------------------------------------- E5
def e5(e1_df, e2_df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    if e1_df is not None:
        for ax, alpha in zip(axes[:2], cfg.ALPHAS_E1):
            sub = e1_df[(e1_df.alpha == alpha) & e1_df.algorithm.isin(["CM", "CM-CU"])]
            s = summarize(sub, ["algorithm", "eps_tag"], ["memory_bytes", "mean_over_n"])
            for alg in ("CM", "CM-CU"):
                a = s[s.algorithm == alg].sort_values("memory_bytes")
                line(ax, kb(a.memory_bytes), a.mean_over_n, a.mean_over_n_ci95, alg)
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=1e-7)
            ax.set_xlabel("memory (KB)")
            ax.set_ylabel("mean overestimate over all items / N")
            ax.set_title(f"alpha={alpha:g}")
            ax.legend(fontsize=7)
        save_table(summarize(e1_df[e1_df.algorithm.isin(["CM", "CM-CU"])],
                             ["alpha", "algorithm", "eps_tag"],
                             ["mean_over_n", "avg_rel_err_hh", "f1", "precision"]),
                   "E5_conservative_update_vs_eps")
    if e2_df is not None:
        sub = e2_df[e2_df.algorithm.isin(["CM", "CM-CU"])]
        s = summarize(sub, ["algorithm", "alpha"], ["mean_over_n"])
        for alg in ("CM", "CM-CU"):
            a = s[s.algorithm == alg].sort_values("alpha")
            line(axes[2], a.alpha, a.mean_over_n, a.mean_over_n_ci95, alg)
        axes[2].set_yscale("symlog", linthresh=1e-7)
        axes[2].set_xlabel("Zipf skew alpha")
        axes[2].set_ylabel("mean overestimate over all items / N")
        axes[2].set_title(f"fixed memory (eps={cfg.EPS_DEFAULT})")
        axes[2].legend(fontsize=7)
        save_table(summarize(sub, ["alpha", "algorithm"], ["mean_over_n", "avg_rel_err_hh", "f1"]),
                   "E5_conservative_update_vs_alpha")
    fig.suptitle("E5: does conservative update reduce Count-Min overestimation?", y=1.02)
    save_fig(fig, "E5_conservative_update")


# ----------------------------------------------------------------------------- E6
def e6(df):
    accuracy_vs_memory(df, ["dataset"], lambda k: k[0], "E6_real_data")


def main() -> None:
    e1_df, e2_df = load("E1"), load("E2")
    jobs = [("E1", e1_df, e1), ("E2", e2_df, e2), ("E3a", load("E3a"), e3a),
            ("E3b", load("E3b"), e3b), ("E4", load("E4"), e4), ("E6", load("E6"), e6)]
    for name, df, fn in jobs:
        if df is None:
            print(f"{name}: no data, skipped")
            continue
        fn(df)
        print(f"{name}: done")
    if e1_df is not None or e2_df is not None:
        e5(e1_df, e2_df)
        print("E5: done")
    print(f"tables -> {cfg.TABLE_DIR}\nfigures -> {cfg.FIG_DIR}")


if __name__ == "__main__":
    main()
