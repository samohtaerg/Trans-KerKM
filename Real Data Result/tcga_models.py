"""Four survival prediction models used in the nine-cancer TCGA analysis."""

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from scipy.spatial.distance import cdist


FEATURES = [
    "age_at_index", "gender_numeric", "num_treatments", "chemotherapy",
    "radiation", "surgery", "hormone_therapy",
]
BANDWIDTHS = np.logspace(-1.0, 0.0, 5)
SOURCE_PENALTIES = np.r_[np.logspace(0.0, 1.0, 5), np.inf]


class _RiskSets:
    """Event and at-risk kernel mass for one training sample at each death time."""

    def __init__(self, features, times, events, death_times):
        order = np.argsort(times, kind="stable")
        self.features = features[order]
        times = times[order]
        self.risk_start = np.searchsorted(times, death_times)
        self.death_rows = np.flatnonzero(events[order])
        observed_deaths, self.group_start = np.unique(
            times[self.death_rows], return_index=True
        )
        self.death_columns = np.searchsorted(death_times, observed_deaths)

    def masses(self, weights):
        shape = (len(weights), len(self.risk_start))
        events = np.zeros(shape)
        at_risk = np.zeros(shape)
        if weights.shape[1]:
            suffix_sums = np.cumsum(weights[:, ::-1], axis=1)[:, ::-1]
            present = self.risk_start < weights.shape[1]
            at_risk[:, present] = suffix_sums[:, self.risk_start[present]]
            if len(self.death_rows):
                events[:, self.death_columns] = np.add.reduceat(
                    weights[:, self.death_rows], self.group_start, axis=1
                )
        return events, at_risk


class _KernelKM:
    def __init__(self, target, source):
        xt, tt, et = target
        xs, ts, es = source
        observed = np.unique(np.r_[tt, ts])
        deaths = np.unique(np.r_[tt[et.astype(bool)], ts[es.astype(bool)]])
        self.target = _RiskSets(xt, tt, et, deaths)
        self.source = _RiskSets(xs, ts, es, deaths)

        # For trapezoidal integration, a change in survival at a death divides
        # the preceding interval at its midpoint. Follow-up is positive in TCGA.
        previous = np.r_[0.0, observed[:-1]][np.searchsorted(observed, deaths)]
        self.widths = np.diff(np.r_[0.0, (previous + deaths) / 2, observed[-1]])

    def predict(self, features, bandwidths, penalties):
        dt = cdist(features, self.target.features, "sqeuclidean")
        ds = cdist(features, self.source.features, "sqeuclidean")
        predictions = []
        for sigma in bandwidths:
            target_events, target_risk = self.target.masses(np.exp(-dt / (2 * sigma**2)))
            source_events, source_risk = self.source.masses(np.exp(-ds / (2 * sigma**2)))
            for penalty in penalties:
                risk = target_risk + source_risk / penalty
                events = target_events + source_events / penalty
                hazard = np.divide(events, risk, out=np.zeros_like(risk), where=risk > 0)
                survival = np.cumprod(1 - hazard, axis=1).clip(0, 1)
                predictions.append(self.widths[0] + survival @ self.widths[1:])
        return np.asarray(predictions)


def _training_arrays(frame):
    return (
        np.asfortranarray(frame[FEATURES].to_numpy()),
        frame["T"].to_numpy(),
        frame["E"].to_numpy(),
    )


def _kernel_scores(target, source, test_features, seed, penalties):
    xt, tt, et = target
    xs, ts, es = source
    reference = np.vstack((xs, xt))
    mean, scale = reference.mean(axis=0), reference.std(axis=0)
    scale[scale == 0] = 1
    xt, xs = (xt - mean) / scale, (xs - mean) / scale
    source = (xs, ts, es)
    shuffled = np.random.RandomState(seed).permutation(len(tt))
    cv_scores = []
    for validation in np.array_split(shuffled, 3):
        val = np.sort(validation)
        train = np.ones(len(tt), dtype=bool)
        train[val] = False
        times, events = tt[val], et[val].astype(bool)
        comparable = events[:, None] & (
            (times[:, None] < times) | ((times[:, None] == times) & ~events)
        )
        early, late = np.nonzero(comparable)
        if not len(early):
            return None, None
        model = _KernelKM((xt[train], tt[train], et[train]), source)
        predictions = model.predict(xt[val], BANDWIDTHS, penalties)
        a, b = predictions[:, early], predictions[:, late]
        cv_scores.append(((a < b).sum(axis=1) + 0.5 * (a == b).sum(axis=1)) / len(early))

    # The first maximum retains the smallest bandwidth, then the smallest penalty.
    average = np.mean(cv_scores, axis=0)
    best = np.argmax(average)
    if average[best] <= 0:
        return None, None
    i, j = divmod(int(best), len(penalties))
    sigma, penalty = BANDWIDTHS[i], penalties[j]
    model = _KernelKM((xt, tt, et), source)
    unique, inverse = np.unique(test_features, axis=0, return_inverse=True)
    standardized = (unique - mean) / scale
    scores = np.empty(len(unique))
    for start in range(0, len(unique), 96):
        batch = slice(start, start + 96)
        scores[batch] = model.predict(standardized[batch], [sigma], [penalty])[0]
    return scores[inverse.reshape(-1)], {"sigma": float(sigma), "lambda": float(penalty)}


def _cox_scores(train, test):
    columns = FEATURES + ["T", "E"]
    try:
        model = CoxPHFitter(penalizer=0.0)
        model.fit(train[columns].reset_index(drop=True), duration_col="T", event_col="E")
        scores = -model.predict_partial_hazard(test[FEATURES]).to_numpy()
    except (ConvergenceError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        warnings.warn(f"Cox fit unavailable: {error}", RuntimeWarning)
        return None
    return scores if np.isfinite(scores).all() else None


def predict_scores(source, target, test, seed):
    """Return test scores (higher means longer survival) and selected kernel parameters."""
    target_arrays = _training_arrays(target)
    source_arrays = _training_arrays(source)
    test_features = test[FEATURES].to_numpy()
    scores, tuning = {}, {}
    for name, reference, penalties in (
        ("Trans-KerKM", source_arrays, SOURCE_PENALTIES),
        ("Target-KerKM", tuple(values[:0] for values in source_arrays), [1.0]),
    ):
        scores[name], params = _kernel_scores(
            target_arrays, reference, test_features, seed, penalties
        )
        if params is not None:
            tuning[name] = params
    scores["Pooled-Cox"] = _cox_scores(pd.concat([source, target], ignore_index=True), test)
    scores["Target-Cox"] = _cox_scores(target, test)
    return scores, tuning
