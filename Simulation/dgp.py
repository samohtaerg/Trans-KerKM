"""Data-generating process shared by all simulation settings.

Latent group g = 1, ..., 5:
    X | G = g  ~  N(mu_g, diag(sd_g^2))
    T = -log(U) / (h0_g * exp(X' beta_g)),   U ~ Uniform(0, 1)
    C ~ Exponential(theta),   Y = min(T, C),   delta = 1{T <= C}

One theta for every group and sample, chosen so that the balanced population
(equal group shares) has expected censoring rate 10%.
"""
from collections import namedtuple
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

H0 = np.array([0.0005, 0.001, 0.002, 0.0035, 0.005])
ROLES = {"source": 0, "target": 1, "test": 2}

DGP = namedtuple("DGP", "means sds betas")      # each a 5 x 2 tuple of tuples


@lru_cache(maxsize=None)
def censoring_theta(dgp, rate=0.10):
    """Solve (1/5) sum_g E[theta / (theta + h0_g exp(X' beta_g))] = rate.

    X' beta_g ~ N(m_g, s_g^2) within group g; the expectation uses Gauss-Hermite quadrature.
    """
    means, sds, betas = (np.asarray(a, float) for a in dgp)
    m = np.sum(means * betas, axis=1)
    s = np.sqrt(np.sum(sds ** 2 * betas ** 2, axis=1))
    x, w = np.polynomial.hermite.hermgauss(100)
    eta = m[:, None] + np.sqrt(2.0) * s[:, None] * x[None, :]

    def gap(log_theta):
        p = expit(log_theta - np.log(H0)[:, None] - eta)
        return float(np.mean((p @ w) / np.sqrt(np.pi))) - rate

    return float(np.exp(brentq(gap, -40.0, 10.0, xtol=1e-14, rtol=1e-14, maxiter=500)))


def group_counts(n, mix):
    return [int(round(n * p)) for p in mix]


def _rng(seed, key):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def generate(dgp, role, counts, seed, key):
    """Sample with fixed group counts.

    Each group draws X, U and C from its own random stream, so the first k rows of a
    group are the same as a direct draw of size k (used for nested target samples).
    """
    means, sds, betas = (np.asarray(a, float) for a in dgp)
    theta = censoring_theta(dgp)
    X, Y, delta, G = [], [], [], []
    for g, n in enumerate(counts):
        if n == 0:
            continue
        k = tuple(key) + (ROLES[role], g)
        x = _rng(seed, k + (0,)).normal(means[g], sds[g], size=(n, 2))
        u = _rng(seed, k + (1,)).uniform(size=n)
        c = _rng(seed, k + (2,)).exponential(scale=1.0 / theta, size=n)
        t = -np.log(u) / (H0[g] * np.exp(x @ betas[g]))
        X.append(x); Y.append(np.minimum(t, c)); delta.append((t <= c).astype(int)); G.append(np.full(n, g))
    return {"X": np.vstack(X), "Y": np.concatenate(Y), "delta": np.concatenate(delta), "G": np.concatenate(G)}


def first_rows_per_group(sample, counts):
    keep = np.concatenate([np.flatnonzero(sample["G"] == g)[:n] for g, n in enumerate(counts) if n > 0])
    return {k: v[keep] for k, v in sample.items()}


def censoring_rates(sample):
    d, G = sample["delta"], sample["G"]
    return {"overall": float(np.mean(d == 0)),
            "by_group": {str(g + 1): float(np.mean(d[G == g] == 0)) for g in np.unique(G)}}
