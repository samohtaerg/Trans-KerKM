"""Explicit configurations of the five simulation panels (Figure 9a-e)."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .core.cv import LAMBDA_GRID, N_FOLDS, SIGMA_GRID
from .core.dgp import DGP

BASE_SEED = 20261108
N_REPS = 100
PILOT_REPS = list(range(10000, 10010))

N_SOURCE = 2000
N_TEST = 1000
N_TARGET_DEFAULT = 50

MIX_SOURCE = (0.2, 0.2, 0.2, 0.2, 0.2)
MIX = {"balanced": (0.2, 0.2, 0.2, 0.2, 0.2), "unbalanced": (0.5, 0.2, 0.3, 0.0, 0.0)}

BETA_WEAK = ((-0.05, 0.3), (-0.02, 0.4), (-0.07, 0.1), (-0.01, 0.5), (-0.09, 0.2))
MU0 = np.array([50.0, 2.0])
DELTA = np.array([[-15, -0.5], [0, 0], [15, 1.0], [-20, 3.0], [30, 3.5]])
STD_COMMON = ((3.0, 0.5),) * 5

SEP_MEANS = ((35, 1.5), (50, 2.0), (65, 3.0), (30, 5.0), (80, 5.5))
SEP_STDS = ((2, 0.4), (3, 0.5), (4, 0.5), (2, 0.5), (5, 0.5))
BETA1_SIGNAL = (-0.05, -0.02, -0.07, -0.01, -0.09)

N_TARGET_GRID = [50, 100, 200, 400, 800, 1600]
ELL_GRID = list(range(8))
GAMMA_GRID = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]
GAMMA_S1 = 0.25


def _tup(a):
    return tuple(tuple(float(v) for v in row) for row in np.asarray(a, float))


def dgp_gamma(gamma):
    return DGP(means=_tup(MU0 + gamma * DELTA), stds=_tup(STD_COMMON), betas=_tup(BETA_WEAK))


def dgp_signal(ell):
    b2 = (0.1 + 0.10 * ell, 0.1 + 0.15 * ell, 0.1, 0.1 + 0.20 * ell, 0.1 + 0.05 * ell)
    return DGP(means=_tup(SEP_MEANS), stds=_tup(SEP_STDS), betas=_tup(list(zip(BETA1_SIGNAL, b2))))


# panel -> (figure, code for seeds, data_type, varying parameter, levels, x-label)
PANELS = {
    "S1":  {"figure": "9a", "code": 1, "data_type": "balanced",   "param": "n_target", "levels": N_TARGET_GRID},
    "S2a": {"figure": "9b", "code": 2, "data_type": "balanced",   "param": "ell",      "levels": ELL_GRID},
    "S2b": {"figure": "9c", "code": 3, "data_type": "unbalanced", "param": "ell",      "levels": ELL_GRID},
    "S3a": {"figure": "9d", "code": 4, "data_type": "balanced",   "param": "gamma",    "levels": GAMMA_GRID},
    "S3b": {"figure": "9e", "code": 5, "data_type": "unbalanced", "param": "gamma",    "levels": GAMMA_GRID},
}


def level_config(panel, level):
    p = PANELS[panel]
    if p["param"] == "n_target":
        dgp, n_target = dgp_gamma(GAMMA_S1), int(level)
    elif p["param"] == "ell":
        dgp, n_target = dgp_signal(int(level)), N_TARGET_DEFAULT
    else:
        dgp, n_target = dgp_gamma(float(level)), N_TARGET_DEFAULT
    return {"panel": panel, "level": level, "dgp": dgp, "n_source": N_SOURCE,
            "n_target": n_target, "n_test": N_TEST, "mix_source": MIX_SOURCE,
            "mix_target": MIX[p["data_type"]], "mix_test": MIX[p["data_type"]]}


def protocol():
    return {"base_seed": BASE_SEED, "n_folds": N_FOLDS, "sigma_grid": SIGMA_GRID,
            "lambda_grid": [str(v) for v in LAMBDA_GRID], "cox_penalizer": 0.0,
            "censoring": "C ~ Exp(theta), theta calibrated to 10% balanced-reference rate",
            "scaler": "target-train only, ddof=0", "tau": "max target-train Y",
            "rmst": "exact step-function integral", "target_replication": None}


def panel_config_dict(panel):
    p = PANELS[panel]
    lv = []
    for level in p["levels"]:
        c = level_config(panel, level)
        lv.append({**{k: v for k, v in c.items() if k != "dgp"}, "dgp": c["dgp"].as_dict()})
    return {"panel": panel, **{k: v for k, v in p.items()}, "levels_detail": lv, "protocol": protocol()}


def config_hash(panel):
    s = json.dumps(panel_config_dict(panel), sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:16]
