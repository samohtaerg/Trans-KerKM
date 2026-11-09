"""One replicate of one setting, all levels and all four methods.

    python Simulation/run.py --setting S2b --rep 7 --out RESULTS_DIR

Writes RESULTS_DIR/raw/<setting>/rep_<rep>.json.
Setting 1 uses one source and one test sample for all target sizes, and nested target
samples (the first n_g patients of each group of one large target draw).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from dgp import censoring_rates, censoring_theta, first_rows_per_group, generate, group_counts
from estimators import LAMBDA_GRID, c_index, fit_cox, fit_kernel_km
from settings import MIX, N_SOURCE, N_TEST, SEED, SETTINGS, level_dgp


def run_level(setting, rep, i, cache):
    cfg = SETTINGS[setting]
    level = cfg["levels"][i]
    dgp, n_target = level_dgp(setting, level)
    mix = MIX[cfg["target_mix"]]

    key = (rep, cfg["code"], 0 if cfg["param"] == "n_target" else i)
    if key not in cache:
        n_max = max(cfg["levels"]) if cfg["param"] == "n_target" else n_target
        cache[key] = {"source": generate(dgp, "source", group_counts(N_SOURCE, MIX["balanced"]), SEED, key),
                      "target": generate(dgp, "target", group_counts(n_max, mix), SEED, key),
                      "test": generate(dgp, "test", group_counts(N_TEST, mix), SEED, key)}
    source, test = cache[key]["source"], cache[key]["test"]
    target = first_rows_per_group(cache[key]["target"], group_counts(n_target, mix))

    cv_seed = int(np.random.SeedSequence(SEED, spawn_key=(rep, cfg["code"], i, 3)).generate_state(1)[0])
    score, best = {}, {}
    score["Trans-KerKM"], best["Trans-KerKM"] = fit_kernel_km(target, source, test["X"], cv_seed, LAMBDA_GRID)
    score["Target-KerKM"], best["Target-KerKM"] = fit_kernel_km(target, None, test["X"], cv_seed, [np.inf])

    # Cox models use the same standardization as the kernel methods
    mean, sd = target["X"].mean(axis=0), target["X"].std(axis=0)
    z = lambda s: {**s, "X": (s["X"] - mean) / sd}
    pooled = {k: np.concatenate([z(target)[k], z(source)[k]]) for k in ("X", "Y", "delta")}
    score["Pooled-Cox"] = fit_cox(pooled, z(test)["X"])
    score["Target-Cox"] = fit_cox(z(target), z(test)["X"])

    return {"level": level, "n_target": n_target, "theta": censoring_theta(dgp),
            "c_index": {m: c_index(test["Y"], s, test["delta"]) for m, s in score.items()},
            "best": {m: [b[0], b[1]] for m, b in best.items()},
            "censoring": {r: censoring_rates(s) for r, s in (("source", source), ("target", target), ("test", test))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=list(SETTINGS))
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache = {}
    levels = [run_level(a.setting, a.rep, i, cache) for i in range(len(SETTINGS[a.setting]["levels"]))]
    path = Path(a.out) / "raw" / a.setting / f"rep_{a.rep}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"setting": a.setting, "rep": a.rep, "levels": levels}))


if __name__ == "__main__":
    main()
