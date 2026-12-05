"""The five simulation settings (Figure 8a-e)."""
import numpy as np

from dgp import DGP

SEED = 20261108
N_SOURCE, N_TARGET, N_TEST = 2000, 50, 1000
MIX = {"balanced": (0.2, 0.2, 0.2, 0.2, 0.2), "imbalanced": (0.5, 0.2, 0.3, 0.0, 0.0)}
MIX["unbalanced"] = MIX["imbalanced"]  # Input spelling used by earlier releases.

BETA_WEAK = [(-0.05, 0.3), (-0.02, 0.4), (-0.07, 0.1), (-0.01, 0.5), (-0.09, 0.2)]
MU0 = np.array([50.0, 2.0])
DELTA = np.array([[-15, -0.5], [0, 0], [15, 1.0], [-20, 3.0], [30, 3.5]])
SD_COMMON = [(3.0, 0.5)] * 5
SEP_MEANS = [(35, 1.5), (50, 2.0), (65, 3.0), (30, 5.0), (80, 5.5)]
SEP_SDS = [(2, 0.4), (3, 0.5), (4, 0.5), (2, 0.5), (5, 0.5)]

# The figure codes are used in the original plot filenames.
SETTINGS = {
    "S1":  {"figure": "9a", "code": 1, "target_mix": "balanced",   "param": "n_target", "levels": [50, 100, 200, 400, 800, 1600]},
    "S2a": {"figure": "9b", "code": 2, "target_mix": "balanced",   "param": "ell",      "levels": list(range(8))},
    "S2b": {"figure": "9c", "code": 3, "target_mix": "imbalanced", "param": "ell",      "levels": list(range(8))},
    "S3a": {"figure": "9d", "code": 4, "target_mix": "balanced",   "param": "gamma",    "levels": [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]},
    "S3b": {"figure": "9e", "code": 5, "target_mix": "imbalanced", "param": "gamma",    "levels": [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]},
}


def _tuples(a):
    return tuple(tuple(float(v) for v in row) for row in np.asarray(a, float))


def dgp_separation(gamma):
    """Group means mu0 + gamma * Delta_g, common SD, weak beta (Settings 1 and 3)."""
    return DGP(_tuples(MU0 + gamma * DELTA), _tuples(SD_COMMON), _tuples(BETA_WEAK))


def dgp_signal(ell):
    """Separated means with group-specific SDs; second coefficient grows with ell (Setting 2)."""
    b2 = (0.1 + 0.10 * ell, 0.1 + 0.15 * ell, 0.1, 0.1 + 0.20 * ell, 0.1 + 0.05 * ell)
    betas = [(b1, b) for b1, b in zip((-0.05, -0.02, -0.07, -0.01, -0.09), b2)]
    return DGP(_tuples(SEP_MEANS), _tuples(SEP_SDS), _tuples(betas))


def level_dgp(setting, level):
    """Returns (dgp, n_target) for one level of a setting."""
    param = SETTINGS[setting]["param"]
    if param == "n_target":
        return dgp_separation(0.25), int(level)
    if param == "ell":
        return dgp_signal(int(level)), N_TARGET
    return dgp_separation(float(level)), N_TARGET
