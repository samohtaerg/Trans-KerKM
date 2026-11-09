"""Trans-KerKM, Target-KerKM, Cox baselines and the C-index.

Kernel-weighted Kaplan-Meier at a query point z:
    target unit i gets weight K(z, x_i), source unit j gets K(z, x'_j) / lambda,
    K(z, z') = exp(-||z - z'||^2 / (2 sigma^2)) on covariates standardized by the
    target training mean and SD. At each training event time t <= tau,
        D(t|z) = weight of events at t,   R(t|z) = weight of units with Y >= t,
        S(t|z) = prod_{u <= t} [1 - D(u|z) / R(u|z)],
    and the prediction is mu(z) = int_0^tau S(t|z) dt (exact for the step function),
    tau = largest target training Y. lambda = inf uses the target sample only, which
    is Target-KerKM. Weights are summed in log space so tiny weights do not underflow.

Tuning: 5-fold CV on the target sample, maximizing the mean held-out C-index.
Candidates are visited with lambda decreasing from inf and sigma increasing; ties go
to the first candidate visited.
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold

SIGMA_GRID = np.logspace(-1, 1, 5).tolist()
LAMBDA_GRID = np.logspace(0, 2, 5).tolist() + [np.inf]


def c_index(Y, score, delta):
    """score: larger = longer predicted survival."""
    return float(concordance_index(Y, score, delta))


def _km_rmst(L, Y, delta, tau):
    """Weighted KM and exact RMST; L holds log-weights (queries x units), units sorted by Y."""
    ev = np.flatnonzero((delta == 1) & (Y <= tau))
    if ev.size == 0:
        return np.full(L.shape[0], tau)
    times, start = np.unique(Y[ev], return_index=True)
    log_R = np.logaddexp.accumulate(L[:, ::-1], axis=1)[:, ::-1]
    log_D = np.logaddexp.reduceat(L[:, ev], start, axis=1)
    h = np.minimum(np.exp(log_D - log_R[:, np.searchsorted(Y, times)]), 1.0)
    S = np.cumprod(1.0 - h, axis=1)
    return times[0] + np.sum(S * np.diff(np.append(times, tau)), axis=1)


class KernelKM:
    """Distances and time order for one training sample and one set of query points."""

    def __init__(self, target, query_X, source=None):
        mean, sd = target["X"].mean(axis=0), target["X"].std(axis=0)
        z = lambda X: (X - mean) / sd
        Q = z(query_X)
        self.tau = float(np.max(target["Y"]))
        D2 = cdist(Q, z(target["X"]), metric="sqeuclidean")
        o = np.argsort(target["Y"], kind="stable")
        self.target = (D2[:, o], target["Y"][o], target["delta"][o])
        if source is not None:
            D2 = np.hstack([D2, cdist(Q, z(source["X"]), metric="sqeuclidean")])
            Y = np.concatenate([target["Y"], source["Y"]])
            delta = np.concatenate([target["delta"], source["delta"]])
            is_src = np.r_[np.zeros(len(target["Y"]), bool), np.ones(len(source["Y"]), bool)]
            o = np.argsort(Y, kind="stable")
            self.pooled = (D2[:, o], Y[o], delta[o], is_src[o])

    def predict(self, sigma, lam=np.inf):
        c = 1.0 / (2.0 * sigma ** 2)
        if np.isinf(lam):
            D2, Y, delta = self.target
            return _km_rmst(-c * D2, Y, delta, self.tau)
        D2, Y, delta, is_src = self.pooled
        L = -c * D2
        L[:, is_src] -= np.log(lam)
        return _km_rmst(L, Y, delta, self.tau)


def _subset(sample, idx):
    return {k: v[idx] for k, v in sample.items()}


def fit_kernel_km(target, source, test_X, cv_seed, lambdas):
    """5-fold CV over (sigma, lambda), then refit on all target data; returns (mu_test, best)."""
    candidates = [(s, l) for l in sorted(lambdas, reverse=True) for s in SIGMA_GRID]
    folds = KFold(n_splits=5, shuffle=True, random_state=cv_seed).split(target["Y"])
    scores = np.zeros((len(candidates), 5))
    for f, (tr, va) in enumerate(folds):
        val = _subset(target, va)
        km = KernelKM(_subset(target, tr), val["X"], source)
        for i, (s, l) in enumerate(candidates):
            scores[i, f] = c_index(val["Y"], km.predict(s, l), val["delta"])
    sigma, lam = candidates[int(np.argmax(scores.mean(axis=1)))]
    km = KernelKM(target, test_X, None if np.isinf(lam) else source)
    return km.predict(sigma, lam), (sigma, lam)


def fit_cox(train, test_X):
    """Unpenalized Cox model; returns minus the log partial hazard of the test points."""
    df = pd.DataFrame(train["X"], columns=["X1", "X2"]).assign(time=train["Y"], event=train["delta"])
    cph = CoxPHFitter(penalizer=0.0).fit(df, duration_col="time", event_col="event")
    return -np.asarray(cph.predict_log_partial_hazard(pd.DataFrame(test_X, columns=["X1", "X2"]))).ravel()
