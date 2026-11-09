"""Figure 9a-e from RUN_DIR/summary/summary.json (error bars = Monte Carlo SE).

    python -m simulation_revision.plot_figures --run-dir RUN_DIR [--no-title]

Style follows the original plotting code: grey panel, white grid, no spines,
error bars with caps, legend below the axes. Colors/markers per method are fixed
across all five figures and keep the order of the original figures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

# order, color and marker of the original figures:
# Cox (Target Only), Cox (Naive Transfer), Feature-based KM, Kernel-weighted KM (Target Only)
STYLE = {
    "Target-Cox":   {"color": "C0", "marker": "o"},
    "Pooled-Cox":   {"color": "C1", "marker": "s"},
    "Trans-KerKM":  {"color": "C2", "marker": "^"},
    "Target-KerKM": {"color": "C3", "marker": "D"},
}
XLABEL = {"n_target": "Target Sample Size", "ell": "Signal Level", "gamma": "Feature Separation Factor"}
TITLE = {
    "S1":  "Model Performance Across Target Sample Sizes (balanced)",
    "S2a": "Model Performance Across Signal Levels (balanced)",
    "S2b": "Model Performance Across Signal Levels (unbalanced)",
    "S3a": "Model Performance Across Feature Group Separation (balanced)",
    "S3b": "Model Performance Across Feature Group Separation (unbalanced)",
}


def plot_panel(panel, pj, out_dir, title=True):
    x = [float(v) for v in pj["levels"]]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.set_facecolor("#ededed")
    ax.grid(color="white", linestyle="-", linewidth=1.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors="black")
    for s in ax.spines.values():
        s.set_visible(False)
    handles = []
    for m, st in STYLE.items():
        d = pj["methods"][m]
        mean = [v if v is not None else float("nan") for v in d["mean"]]
        se = [v if v is not None else 0.0 for v in d["mc_se"]]
        h = ax.errorbar(x, mean, yerr=se, marker=st["marker"], color=st["color"], markersize=5,
                        linewidth=1.4, capsize=4, label=m)
        handles.append(h)
    if pj["param"] == "n_target":
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(x)); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(int(v)) for v in x])
    else:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlabel(XLABEL[pj["param"]], fontsize=12)
    ax.set_ylabel("C-index", fontsize=12)
    if title:
        ax.set_title(TITLE[panel], fontsize=14)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.legend(handles, list(STYLE), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), frameon=False)
    plt.tight_layout(rect=[0, 0.07, 1, 0.97])
    stem = out_dir / f"fig{pj['figure']}_{panel}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {stem}.pdf/.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--no-title", action="store_true")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    js = json.loads((run_dir / "summary" / "summary.json").read_text())
    out = run_dir / "figures"; out.mkdir(parents=True, exist_ok=True)
    for panel, pj in js["panels"].items():
        plot_panel(panel, pj, out, title=not a.no_title)


if __name__ == "__main__":
    main()
