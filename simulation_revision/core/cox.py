"""Unpenalized Cox baselines (lifelines CoxPHFitter, penalizer=0).

Warnings are recorded; a failed fit returns score=None with the reason. No silent
fallback to another model.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

COLS = ["X1", "X2"]


def fit_predict_cox(X_train, Y_train, d_train, X_query):
    df = pd.DataFrame(np.asarray(X_train, float), columns=COLS)
    df["time"] = np.asarray(Y_train, float)
    df["event"] = np.asarray(d_train, int)
    info = {"n_train": int(len(df)), "warnings": [], "failure": None, "coef": None}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            cph = CoxPHFitter(penalizer=0.0)
            cph.fit(df, duration_col="time", event_col="event")
            lp = np.asarray(cph.predict_log_partial_hazard(
                pd.DataFrame(np.asarray(X_query, float), columns=COLS))).ravel()
            info["coef"] = cph.params_.tolist()
            score = -lp                         # larger = longer survival
        except Exception as e:                   # noqa: BLE001  (recorded, not hidden)
            info["failure"] = f"{type(e).__name__}: {e}"[:300]
            score = None
        # library deprecation notices (e.g. datetime.utcnow inside lifelines) are not fit warnings
        info["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:200]}" for x in w
                                   if not issubclass(x.category, (DeprecationWarning, FutureWarning))})
    return score, info
