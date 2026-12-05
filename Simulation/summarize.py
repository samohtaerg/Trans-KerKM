"""Summary tables and Figure 8a-e from RESULTS_DIR/raw.

    python Simulation/summarize.py --out RESULTS_DIR

Writes RESULTS_DIR/summary/*.csv and RESULTS_DIR/figures/fig9{a..e}_<setting>.{pdf,png}.
Error bars are Monte Carlo standard errors, SD / sqrt(number of replicates).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from settings import SETTINGS

METHODS = ["Trans-KerKM", "Target-KerKM", "Pooled-Cox", "Target-Cox"]
STYLE = {"Target-Cox": ("C0", "o"), "Pooled-Cox": ("C1", "s"),      # colors/markers of the
         "Trans-KerKM": ("C2", "^"), "Target-KerKM": ("C3", "D")}   # original figures
XLABEL = {"n_target": "Target Sample Size", "ell": "Signal Level", "gamma": "Feature Separation Factor"}
TITLE = {"S1": "Model Performance Across Target Sample Sizes (balanced)",
         "S2a": "Model Performance Across Signal Levels (balanced)",
         "S2b": "Model Performance Across Signal Levels (imbalanced)",
         "S3a": "Model Performance Across Feature Group Separation (balanced)",
         "S3b": "Model Performance Across Feature Group Separation (imbalanced)"}


def load(out):
    rows = []
    for f in sorted(Path(out, "raw").glob("*/rep_*.json")):
        r = json.loads(f.read_text())
        for L in r["levels"]:
            base = {"setting": r["setting"], "rep": r["rep"], "level": L["level"], "theta": L["theta"]}
            for m in METHODS:
                rows.append({**base, "method": m, "c_index": L["c_index"][m],
                             "sigma": L["best"].get(m, [None, None])[0], "lambda": L["best"].get(m, [None, None])[1]})
            for role, c in L["censoring"].items():
                rows.append({**base, "method": "censoring_" + role, "c_index": c["overall"],
                             **{f"group_{g}": v for g, v in c["by_group"].items()}})
    return pd.DataFrame(rows)


def mc_summary(x):
    return pd.Series({"n": len(x), "mean": x.mean(), "sd": x.std(ddof=1), "mc_se": x.std(ddof=1) / np.sqrt(len(x))})


def tables(df, out):
    d = Path(out, "summary"); d.mkdir(parents=True, exist_ok=True)
    res = df[df.method.isin(METHODS)]
    summ = res.groupby(["setting", "level", "method"]).c_index.apply(mc_summary).unstack().reset_index()
    summ.to_csv(d / "cindex_summary.csv", index=False)

    wide = res.pivot_table(index=["setting", "level", "rep"], columns="method", values="c_index")
    diffs = pd.concat({f"Trans-KerKM - {m}": wide["Trans-KerKM"] - wide[m] for m in METHODS[1:]}, axis=1)
    paired = diffs.stack().rename("diff").reset_index().rename(columns={"level_3": "comparison"})
    paired = paired.groupby(["setting", "level", "comparison"])["diff"].apply(mc_summary).unstack().reset_index()
    paired.to_csv(d / "paired_differences.csv", index=False)

    cens = df[df.method.str.startswith("censoring_")].copy()
    cens["role"] = cens.method.str.replace("censoring_", "")
    cols = ["c_index"] + [c for c in cens.columns if c.startswith("group_")]
    cens = cens.groupby(["setting", "level", "role"])[["theta"] + cols].mean().reset_index()
    cens.rename(columns={"c_index": "overall"}).to_csv(d / "censoring.csv", index=False)

    params = res[res.method.isin(METHODS[:2])].groupby(["setting", "level", "method", "sigma", "lambda"]).size()
    params.rename("count").reset_index().to_csv(d / "selected_params.csv", index=False)
    return summ


def plot(summ, out):
    d = Path(out, "figures"); d.mkdir(parents=True, exist_ok=True)
    for setting, cfg in SETTINGS.items():
        s = summ[summ.setting == setting]
        if s.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
        ax.set_facecolor("#ededed")
        ax.grid(color="white", linestyle="-", linewidth=1.5)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for m, (color, marker) in STYLE.items():
            r = s[s.method == m].sort_values("level")
            ax.errorbar(r.level, r["mean"], yerr=r.mc_se, color=color, marker=marker,
                        markersize=5, linewidth=1.4, capsize=4, label=m)
        x = sorted(s.level.unique())
        if cfg["param"] == "n_target":
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_locator(FixedLocator(x)); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x])
        ax.set_xlabel(XLABEL[cfg["param"]], fontsize=12)
        ax.set_ylabel("C-index", fontsize=12)
        ax.set_title(TITLE[setting], fontsize=14)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4,
                   bbox_to_anchor=(0.5, 0.01), frameon=False)
        plt.tight_layout(rect=[0, 0.07, 1, 0.97])
        for ext in ("pdf", "png"):
            fig.savefig(d / f"fig{cfg['figure']}_{setting}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    plot(tables(load(out), out), out)
