"""One replicate x one level: generate data, fit the four methods, score on the test set.

Every panel calls `run_level`; panels differ only in their data-generating configuration.
"""
from __future__ import annotations

import time

import numpy as np

from .configs import BASE_SEED, PANELS, level_config
from .core.cox import fit_predict_cox
from .core.cv import LAMBDA_GRID, SIGMA_GRID, cross_validate, final_predict, make_folds
from .core.dgp import (ROLE_CODE, censoring_summary, generate_role, quotas,
                       subsample_nested, theta_report)
from .core.kernel_km import TargetScaler
from .core.scoring import c_index

METHODS = ["Trans-KerKM", "Target-KerKM", "Pooled-Cox", "Target-Cox"]


def cv_seed(rep, panel, level_idx):
    ss = np.random.SeedSequence(BASE_SEED, spawn_key=(rep, PANELS[panel]["code"], level_idx, ROLE_CODE["cv"]))
    return int(ss.generate_state(1)[0])


def make_data(panel, rep, level_idx, cache=None):
    """Data for one (panel, replicate, level). Setting 1 shares source/test across n_target
    and takes nested target subsamples from one maximal target draw."""
    p = PANELS[panel]
    cfg = level_config(panel, p["levels"][level_idx])
    dgp, code = cfg["dgp"], p["code"]
    data_key = 0 if p["param"] == "n_target" else level_idx
    key = (rep, code, data_key)
    cache = {} if cache is None else cache
    if key not in cache:
        n_t_max = max(p["levels"]) if p["param"] == "n_target" else cfg["n_target"]
        cache[key] = {
            "source": generate_role(dgp, "source", quotas(cfg["n_source"], cfg["mix_source"]), BASE_SEED, key),
            "target_full": generate_role(dgp, "target", quotas(n_t_max, cfg["mix_target"]), BASE_SEED, key),
            "test": generate_role(dgp, "test", quotas(cfg["n_test"], cfg["mix_test"]), BASE_SEED, key),
        }
    d = cache[key]
    target = subsample_nested(d["target_full"], quotas(cfg["n_target"], cfg["mix_target"]))
    return cfg, d["source"], target, d["test"]


def run_level(cfg, source, target, test, seed, sigma_grid=SIGMA_GRID, lambda_grid=LAMBDA_GRID):
    t0 = time.time()
    res = {"level": cfg["level"], "n_target": int(len(target["Y"])), "cv_seed": int(seed),
           "theta": theta_report(cfg["dgp"]),
           "censoring": {r: censoring_summary(s) for r, s in
                         (("source", source), ("target", target), ("test", test))},
           "methods": {}, "cv": {}}
    preds = {"Y": test["Y"], "delta": test["delta"]}

    folds = make_folds(len(target["Y"]), seed)
    res["folds"] = [va.tolist() for _, va in folds]
    for name, src, lams in (("Trans-KerKM", source, lambda_grid), ("Target-KerKM", None, [float("inf")])):
        cv = cross_validate(target, src, folds, sigma_grid, lams)
        res["cv"][name] = cv
        m = {"c_index": float("nan"), "failure": cv["failure"], "best": cv["best"]}
        if cv["failure"] is None:
            mu, sc, tau = final_predict(target, src, test["X"], *cv["best"])
            m["c_index"], m["failure"] = c_index(test["Y"], mu, test["delta"])
            m["tau"], m["scaler"] = tau, sc.as_dict()
            preds[name] = mu
        res["methods"][name] = m

    sc = TargetScaler(target["X"])                      # shared transform for Cox as well
    Xt, Xs, Xq = sc.transform(target["X"]), sc.transform(source["X"]), sc.transform(test["X"])
    for name, (X, Y, d) in (("Pooled-Cox", (np.vstack([Xt, Xs]), np.concatenate([target["Y"], source["Y"]]),
                                             np.concatenate([target["delta"], source["delta"]]))),
                            ("Target-Cox", (Xt, target["Y"], target["delta"]))):
        score, info = fit_predict_cox(X, Y, d, Xq)
        m = {"c_index": float("nan"), **info}
        if score is not None:
            m["c_index"], why = c_index(test["Y"], score, test["delta"])
            m["failure"] = why
            preds[name] = score
        res["methods"][name] = m
    res["runtime_sec"] = time.time() - t0
    return res, preds
