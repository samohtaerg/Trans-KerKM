"""Single C-index wrapper (lifelines convention).

`score` must be oriented so that larger = longer predicted survival
(kernel methods: mu; Cox: minus the log partial hazard). Tied predictions get
half credit (lifelines convention). No admissible pair -> NaN with a reason.
"""
from __future__ import annotations

import numpy as np
import lifelines
from lifelines.utils import concordance_index

LIFELINES_VERSION = lifelines.__version__


def c_index(Y, score, delta):
    score = np.asarray(score, float)
    if not np.all(np.isfinite(score)):
        return float("nan"), "non-finite prediction"
    try:
        return float(concordance_index(Y, score, delta)), None
    except ZeroDivisionError:
        return float("nan"), "no admissible pairs"


def has_admissible_pairs(Y, delta):
    return not np.isnan(c_index(Y, np.zeros(len(Y)), delta)[0])
