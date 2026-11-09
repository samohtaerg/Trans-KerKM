"""5-fold CV over a fixed (sigma, lambda) grid, and the final kernel fit.

- Folds are drawn once on the independent target patients and reused by every
  candidate and by both kernel methods.
- In each fold the scaler and tau come from that fold's target training part only.
- Selection maximizes the arithmetic mean of the 5 held-out C-indices; ties go to the
  first candidate in the fixed order (lambda = inf first, then decreasing lambda;
  sigma increasing within lambda).
- A fold without admissible pairs fails the CV for the replicate (no partial averages).
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from .kernel_km import KernelKMEvaluator, TargetScaler
from .scoring import c_index, has_admissible_pairs

SIGMA_GRID = np.logspace(-1, 1, 5).tolist()
LAMBDA_GRID = np.logspace(0, 2, 5).tolist() + [float("inf")]
N_FOLDS = 5


def candidate_order(sigma_grid, lambda_grid):
    lams = sorted(lambda_grid, reverse=True)       # inf, 100, 31.6, ..., 1
    return [(s, l) for l in lams for s in sorted(sigma_grid)]


def make_folds(n, seed, n_folds=N_FOLDS):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
    return [(tr, va) for tr, va in kf.split(np.arange(n))]


def _evaluator(target, idx_train, X_query, source):
    sc = TargetScaler(target["X"][idx_train])
    tau = float(np.max(target["Y"][idx_train]))
    src = () if source is None else (sc.transform(source["X"]), source["Y"], source["delta"])
    ev = KernelKMEvaluator(sc.transform(X_query), sc.transform(target["X"][idx_train]),
                           target["Y"][idx_train], target["delta"][idx_train], tau, *src)
    return ev, sc, tau


def cross_validate(target, source, folds, sigma_grid, lambda_grid):
    """Returns dict with candidate table, best (sigma, lambda), or failure reason."""
    cands = candidate_order(sigma_grid, lambda_grid)
    out = {"candidates": [[s, l] for s, l in cands], "fold_scores": None,
           "mean_scores": None, "best": None, "best_cv": None, "failure": None,
           "invalid_candidates": []}
    for f, (_, va) in enumerate(folds):
        if not has_admissible_pairs(target["Y"][va], target["delta"][va]):
            out["failure"] = f"fold {f}: no admissible pairs"
            return out
    scores = np.full((len(cands), len(folds)), np.nan)
    for f, (tr, va) in enumerate(folds):
        ev, _, _ = _evaluator(target, tr, target["X"][va], source)
        for c, (s, l) in enumerate(cands):
            mu = ev.rmst(s, l)
            scores[c, f], why = c_index(target["Y"][va], mu, target["delta"][va])
            if why is not None:
                out["invalid_candidates"].append([c, f, why])
    valid = ~np.any(np.isnan(scores), axis=1)
    means = np.where(valid, scores.mean(axis=1), np.nan)
    out["fold_scores"] = scores.tolist()
    out["mean_scores"] = means.tolist()
    if not valid.any():
        out["failure"] = "no valid candidate"
        return out
    best = int(np.flatnonzero(valid)[np.argmax(means[valid])])   # first max in fixed order
    out["best"] = list(cands[best])
    out["best_cv"] = float(means[best])
    return out


def final_predict(target, source, X_test, sigma, lam):
    idx = np.arange(len(target["Y"]))
    ev, sc, tau = _evaluator(target, idx, X_test, None if np.isinf(lam) else source)
    return ev.rmst(sigma, lam), sc, tau
