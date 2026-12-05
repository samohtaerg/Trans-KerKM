"""Run one draw of the nine-cancer TCGA analysis."""

import argparse
import json
import os
import random
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from tcga_models import FEATURES, predict_scores


CANCERS = ("brca", "gbm", "ov", "ucec", "kirc", "hnsc", "lgg", "thca", "prad")


def load_cohort(path):
    data = pd.read_json(path)
    cohort = data.loc[data["cancer_type"].isin(CANCERS), [*FEATURES, "T", "E", "cancer_type"]]
    missing = set(CANCERS).difference(cohort["cancer_type"])
    if missing:
        raise ValueError(f"Input is missing TCGA projects: {', '.join(sorted(missing))}")
    if not np.isfinite(cohort[[*FEATURES, "T", "E"]].to_numpy(dtype=float)).all():
        raise ValueError("The analysis requires complete numeric covariates and outcomes.")
    if (cohort["T"] <= 0).any():
        raise ValueError("TCGA follow-up times must be positive.")
    if not cohort["E"].isin([0, 1]).all():
        raise ValueError("E must be 1 for an observed death and 0 for censoring.")
    return cohort


def split_cohort(cohort, j, seed):
    cancers = random.Random(100000 * j + seed).choice(list(combinations(CANCERS, j)))
    target_pool = cohort.loc[cohort["cancer_type"].isin(cancers)]
    target = target_pool.sample(n=50, random_state=seed)
    source_pool = cohort.drop(index=target.index)
    source = source_pool.sample(n=round(0.20 * len(source_pool)), random_state=seed)
    test = target_pool.drop(index=target.index.union(source.index), errors="ignore")
    return cancers, source, target, test


def comparable_pairs(times, events):
    """A death can be compared to later observations and same-day censorings."""
    _, day, counts = np.unique(times, return_inverse=True, return_counts=True)
    deaths = np.bincount(day[events == 1], minlength=len(counts))
    later = len(times) - np.cumsum(counts)
    return int(deaths @ (later + counts - deaths))


def score_draw(test, predictions):
    times = test["T"].to_numpy()
    events = test["E"].to_numpy()
    groups = test["cancer_type"].to_numpy()
    overall, within, by_cancer = {}, {}, {}
    pair_total = 0
    for cancer in np.unique(groups):
        mask = groups == cancer
        n_pairs = comparable_pairs(times[mask], events[mask])
        pair_total += n_pairs
        group_scores = {}
        for method, score in predictions.items():
            group_scores[method] = (
                float(concordance_index(times[mask], score[mask], events[mask]))
                if score is not None and n_pairs else None
            )
        by_cancer[cancer] = {
            "n": int(mask.sum()), "events": int(events[mask].sum()),
            "pairs": n_pairs, "c_index": group_scores,
        }

    all_pairs = comparable_pairs(times, events)
    for method, score in predictions.items():
        overall[method] = (
            float(concordance_index(times, score, events))
            if score is not None and all_pairs else None
        )
        within[method] = None
        if score is not None and pair_total:
            credit = sum(g["pairs"] * g["c_index"][method] for g in by_cancer.values() if g["pairs"])
            within[method] = credit / pair_total
    return overall, within, by_cancer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Processed TCGA clinical JSON")
    parser.add_argument("--j", type=int, choices=range(1, 10),
                        default=os.environ.get("KERKM_K", "9"), help="Number of target cancers")
    parser.add_argument("--seed", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID", "0"),
                        help="Draw index (defaults to the SLURM array index or 0)")
    parser.add_argument("--out", type=Path, default=Path("results/tcga"), help="Output directory")
    args = parser.parse_args()
    if not 1 <= args.j <= 9 or not 0 <= args.seed < 2**32:
        parser.error("Use J in 1..9 and a seed between 0 and 2**32 - 1.")

    cancers, source, target, test = split_cohort(load_cohort(args.data), args.j, args.seed)
    predictions, tuning = predict_scores(source, target, test, args.seed)
    overall, within, by_cancer = score_draw(test, predictions)
    if "Target-KerKM" in tuning:
        tuning["Target-KerKM"].pop("lambda")  # Only the bandwidth is tuned.
    transfer = tuning.get("Trans-KerKM")
    if transfer is not None and np.isinf(transfer["lambda"]):
        transfer["lambda"] = "infinity"

    result = {
        "J": args.j, "seed": args.seed, "target_cancers": cancers, "n_source": len(source),
        "n_target": len(target), "n_test": len(test), "test_events": int(test["E"].sum()),
        "eligible": bool(test["E"].sum() >= 20), "overall": overall, "within_cancer": within,
        "by_cancer": by_cancer, "tuning": tuning,
    }
    output = args.out / f"J{args.j}" / f"draw_{args.seed:04d}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as tmp:
        scratch = Path(tmp.name)
    try:
        scratch.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        scratch.replace(output)
    finally:
        scratch.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()
