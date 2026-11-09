"""Kernel-weighted Kaplan-Meier with exact RMST (shared by Trans-KerKM and Target-KerKM).

For a query point z, target unit i gets weight K_sigma(z, x_i) and source unit j
gets weight K_sigma(z, x'_j) / lambda, with K_sigma(z, z') = exp(-||z - z'||^2 / (2 sigma^2)).
At each distinct training event time t <= tau:
    D(t|z) = sum of weights of events at t,   R(t|z) = sum of weights with Y >= t,
    S(t|z) = prod_{u <= t} [1 - D(u|z) / R(u|z)].
mu(z) = int_0^tau S(t|z) dt, integrated exactly over the step function.

Numerics: all sums are taken in log space (logaddexp), so far-away query points
never produce 0/0 through underflow; no smoothing constant is added.
lambda = inf drops the source from the pool entirely (same code path as Target-KerKM).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


class TargetScaler:
    """Standardization fitted on target training covariates only (ddof=0)."""

    def __init__(self, X_target_train):
        X = np.asarray(X_target_train, float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)                     # population sd, StandardScaler convention
        self.zero_var_ = sd == 0
        sd[self.zero_var_] = 1.0
        self.scale_ = sd

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_

    def as_dict(self):
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist(),
                "zero_var": self.zero_var_.tolist()}


def _km_rmst_sorted(L, Ys, ds, tau):
    """L: (q, n) log-weights with columns sorted by Ys ascending."""
    q = L.shape[0]
    ev = np.nonzero((ds == 1) & (Ys <= tau))[0]
    if ev.size == 0:
        return np.full(q, float(tau))
    t_ev = Ys[ev]
    uniq, start = np.unique(t_ev, return_index=True)
    # log R(t) = log sum_{Y >= t} w  (reverse cumulative logsumexp)
    logR = np.logaddexp.accumulate(L[:, ::-1], axis=1)[:, ::-1]
    k = np.searchsorted(Ys, uniq, side="left")
    logD = np.logaddexp.reduceat(L[:, ev], start, axis=1)
    with np.errstate(invalid="ignore"):
        h = np.exp(logD - logR[:, k])
    h = np.where(np.isneginf(logD), 0.0, h)   # zero-weight event node: no jump
    np.minimum(h, 1.0, out=h)                  # guard against 1 + eps rounding
    S = np.cumprod(1.0 - h, axis=1)
    widths = np.diff(np.append(uniq, tau))
    # row-wise reduction: each query's mu depends only on its own row (no BLAS blocking)
    return uniq[0] + np.sum(S * widths, axis=1)


class KernelKMEvaluator:
    """Precomputes distances and time orderings for one (training pool, query set) pair.

    All inputs must already be on the target-scaler scale. Reused across the sigma/lambda grid.
    """

    def __init__(self, Q, Xt, Yt, dt, tau, Xs=None, Ys=None, ds=None):
        self.tau = float(tau)
        self.q = Q.shape[0]
        D2t = cdist(Q, Xt, metric="sqeuclidean")
        o = np.argsort(Yt, kind="stable")
        self._t = (D2t[:, o], np.asarray(Yt, float)[o], np.asarray(dt, int)[o])
        self.has_source = Xs is not None and len(Xs) > 0
        if self.has_source:
            D2 = np.hstack([D2t, cdist(Q, Xs, metric="sqeuclidean")])
            Y = np.concatenate([Yt, Ys]).astype(float)
            d = np.concatenate([dt, ds]).astype(int)
            src = np.concatenate([np.zeros(len(Yt), bool), np.ones(len(Ys), bool)])
            o = np.argsort(Y, kind="stable")
            self._p = (D2[:, o], Y[o], d[o], src[o])

    def rmst(self, sigma, lam=np.inf):
        c = 1.0 / (2.0 * sigma ** 2)
        if np.isinf(lam) or not self.has_source:
            D2, Y, d = self._t
            return _km_rmst_sorted(-c * D2, Y, d, self.tau)
        if lam < 1:
            raise ValueError("lambda must be >= 1")
        D2, Y, d, src = self._p
        L = -c * D2
        L[:, src] -= np.log(lam)
        return _km_rmst_sorted(L, Y, d, self.tau)


def predict_rmst(X_query, target, source, sigma, lam):
    """Convenience: fit scaler + tau on the target training sample, predict mu(z).

    target/source: dicts with X, Y, delta (raw scale). Query outcomes are never passed.
    """
    sc = TargetScaler(target["X"])
    tau = float(np.max(target["Y"]))
    use_src = source is not None and not np.isinf(lam)
    ev = KernelKMEvaluator(sc.transform(X_query), sc.transform(target["X"]), target["Y"],
                           target["delta"], tau,
                           *( (sc.transform(source["X"]), source["Y"], source["delta"]) if use_src else ()))
    return ev.rmst(sigma, lam)
