"""Single data-generating process for all simulation settings.

Model (per latent group g = 1..5):
    X | G=g  ~ N(mu_g, diag(std_g^2))            (two independent coordinates)
    T | X, G=g = -log(U) / (h0_g * exp(X' beta_g)),  U ~ Uniform(0, 1)
    C ~ Exponential(rate = theta)                  (one theta for every group/role)
    Y = min(T, C),  delta = 1{T <= C}

theta is calibrated once per DGP configuration so that the balanced reference
population has expected censoring rate 10%:
    (1/5) sum_g E[ theta / (theta + h0_g exp(X' beta_g)) | G=g ] = 0.10,
with X' beta_g | G=g ~ N(m_g, s_g^2), m_g = mu_g' beta_g, s_g^2 = sum_k std_gk^2 beta_gk^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

N_GROUPS = 5
H0 = (0.0005, 0.001, 0.002, 0.0035, 0.005)
TARGET_CENSOR_RATE = 0.10
GH_NODES = 100            # Gauss-Hermite nodes used for theta calibration
GH_NODES_CHECK = 300      # higher-accuracy stability check
THETA_RESIDUAL_TOL = 1e-8

ROLE_CODE = {"source": 0, "target": 1, "test": 2, "cv": 3}
ID_OFFSET = {"source": 0, "target": 10_000_000, "test": 20_000_000}


@dataclass(frozen=True)
class DGP:
    """Fully explicit generating distribution (shared by source, target, test)."""
    means: tuple            # 5 x 2
    stds: tuple             # 5 x 2
    betas: tuple            # 5 x 2
    h0: tuple = H0

    def arrays(self):
        return (np.asarray(self.means, float), np.asarray(self.stds, float),
                np.asarray(self.betas, float), np.asarray(self.h0, float))

    def as_dict(self):
        return {"means": [list(m) for m in self.means], "stds": [list(s) for s in self.stds],
                "betas": [list(b) for b in self.betas], "h0": list(self.h0)}


def quotas(n: int, mix) -> list[int]:
    """Fixed group counts n * mix_g; every design in the paper divides exactly."""
    q = [n * p for p in mix]
    qi = [int(round(v)) for v in q]
    if any(abs(a - b) > 1e-9 for a, b in zip(q, qi)) or sum(qi) != n:
        raise ValueError(f"n={n} with mix={mix} does not give integer quotas")
    return qi


# ---------------------------------------------------------------- censoring
def _group_censor_prob(log_theta, m, s, h0, nodes, weights):
    # E[theta/(theta + h0 exp(eta))], eta ~ N(m, s^2), via Gauss-Hermite.
    eta = m[:, None] + np.sqrt(2.0) * s[:, None] * nodes[None, :]
    p = expit(log_theta - np.log(h0)[:, None] - eta)
    return (p @ weights) / np.sqrt(np.pi)


def balanced_censor_rate(theta: float, dgp: DGP, n_nodes: int = GH_NODES) -> float:
    means, stds, betas, h0 = dgp.arrays()
    m = np.sum(means * betas, axis=1)
    s = np.sqrt(np.sum(stds ** 2 * betas ** 2, axis=1))
    x, w = np.polynomial.hermite.hermgauss(n_nodes)
    return float(np.mean(_group_censor_prob(np.log(theta), m, s, h0, x, w)))


@lru_cache(maxsize=None)
def calibrate_theta(dgp: DGP, n_nodes: int = GH_NODES) -> float:
    def f(lt):
        return balanced_censor_rate(np.exp(lt), dgp, n_nodes) - TARGET_CENSOR_RATE
    lt = brentq(f, -40.0, 10.0, xtol=1e-14, rtol=1e-14, maxiter=500)
    theta = float(np.exp(lt))
    resid = abs(balanced_censor_rate(theta, dgp, n_nodes) - TARGET_CENSOR_RATE)
    if resid > THETA_RESIDUAL_TOL:
        raise RuntimeError(f"theta calibration residual {resid:.3e} > {THETA_RESIDUAL_TOL}")
    return theta


def theta_report(dgp: DGP) -> dict:
    theta = calibrate_theta(dgp)
    return {"theta": theta,
            "balanced_rate_theoretical": balanced_censor_rate(theta, dgp),
            "residual": balanced_censor_rate(theta, dgp) - TARGET_CENSOR_RATE,
            "rate_with_check_nodes": balanced_censor_rate(theta, dgp, GH_NODES_CHECK)}


# ---------------------------------------------------------------- sampling
def stream(base_seed: int, key: tuple) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(base_seed, spawn_key=tuple(int(k) for k in key)))


def generate_role(dgp: DGP, role: str, group_counts, base_seed: int, key: tuple) -> dict:
    """Generate one sample (source, target or test) with fixed group quotas.

    Each group uses three independent streams (X, U, C), so the first k rows of a
    group equal what a direct draw of size k would give: nested subsamples are exact.
    """
    means, stds, betas, h0 = dgp.arrays()
    theta = calibrate_theta(dgp)
    Xs, Ys, ds, Gs = [], [], [], []
    for g, n_g in enumerate(group_counts):
        if n_g == 0:
            continue
        k = tuple(key) + (ROLE_CODE[role], g)
        X = stream(base_seed, k + (0,)).normal(means[g], stds[g], size=(n_g, 2))
        U = stream(base_seed, k + (1,)).uniform(size=n_g)
        C = stream(base_seed, k + (2,)).exponential(scale=1.0 / theta, size=n_g)
        T = -np.log(U) / (h0[g] * np.exp(X @ betas[g]))
        Xs.append(X); Ys.append(np.minimum(T, C)); ds.append((T <= C).astype(int))
        Gs.append(np.full(n_g, g, dtype=int))
    X = np.vstack(Xs); Y = np.concatenate(Ys); d = np.concatenate(ds); G = np.concatenate(Gs)
    ids = ID_OFFSET[role] + np.arange(len(Y))
    return {"X": X, "Y": Y, "delta": d, "G": G, "id": ids}


def subsample_nested(sample: dict, group_counts) -> dict:
    """Take the first n_g rows of every group (pre-fixed rule, independent of outcomes)."""
    keep = np.concatenate([np.nonzero(sample["G"] == g)[0][:n_g]
                           for g, n_g in enumerate(group_counts) if n_g > 0])
    return {k: v[keep] for k, v in sample.items()}


def censoring_summary(sample: dict) -> dict:
    d, G = sample["delta"], sample["G"]
    out = {"n": int(len(d)), "n_censored": int(np.sum(d == 0)),
           "rate": float(np.mean(d == 0)) if len(d) else float("nan"), "by_group": {}}
    for g in range(N_GROUPS):
        m = G == g
        if m.any():
            out["by_group"][str(g + 1)] = {"n": int(m.sum()), "n_censored": int(np.sum(d[m] == 0)),
                                           "rate": float(np.mean(d[m] == 0))}
    return out
