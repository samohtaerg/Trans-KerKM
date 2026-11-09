"""Acceptance checks (spec section 6). Run: python -m pytest simulation_revision/tests -q"""
import numpy as np
import pytest
from scipy.special import logsumexp

from simulation_revision.configs import PANELS, dgp_gamma, level_config
from simulation_revision.core.cv import (LAMBDA_GRID, SIGMA_GRID, cross_validate,
                                         final_predict, make_folds)
from simulation_revision.core.dgp import (GH_NODES_CHECK, TARGET_CENSOR_RATE,
                                          balanced_censor_rate, calibrate_theta)
from simulation_revision.core.kernel_km import (KernelKMEvaluator, TargetScaler,
                                                _km_rmst_sorted, predict_rmst)
from simulation_revision.core.scoring import c_index
from simulation_revision.pipeline import cv_seed, make_data, run_level


# ------------------------------------------------------------- helpers
def reference_rmst(z, Xt, Yt, dt, Xs, Ys, ds, sigma, lam, tau):
    """Direct loop implementation (per-time logsumexp) used to check the vectorized code."""
    lw = -np.sum((Xt - z) ** 2, 1) / (2 * sigma ** 2)
    Y, d = Yt, dt
    if Xs is not None and not np.isinf(lam):
        lws = -np.sum((Xs - z) ** 2, 1) / (2 * sigma ** 2) - np.log(lam)
        lw, Y, d = np.concatenate([lw, lws]), np.concatenate([Yt, Ys]), np.concatenate([dt, ds])
    times = np.unique(Y[(d == 1) & (Y <= tau)])
    S, mu, prev = 1.0, 0.0, 0.0
    for t in times:
        mu += S * (t - prev)
        h = np.exp(logsumexp(lw[(Y == t) & (d == 1)]) - logsumexp(lw[Y >= t]))
        S *= 1 - min(h, 1.0)
        prev = t
    return mu + S * (tau - prev)


def toy(seed=0, n_t=40, n_s=120):
    r = np.random.default_rng(seed)
    Xt, Xs = r.normal(size=(n_t, 2)), r.normal(0.5, 1.2, size=(n_s, 2))
    Yt = np.round(r.exponential(5, n_t), 1) + 0.1     # rounding creates ties
    Ys = np.round(r.exponential(4, n_s), 1) + 0.1
    dt, ds = r.binomial(1, 0.8, n_t), r.binomial(1, 0.8, n_s)
    return Xt, Yt, dt, Xs, Ys, ds


# ------------------------------------------------------------- check 7: hand computations
def test_unweighted_km_rmst_by_hand():
    # Y = 1(e), 2(c), 3(e), 4(e); tau = 5.  S: 1 on [0,1), 3/4 on [1,3), 3/8 on [3,4), 0 on [4,5]
    Y = np.array([1., 2., 3., 4.]); d = np.array([1, 0, 1, 1])
    mu = _km_rmst_sorted(np.zeros((1, 4)), Y, d, tau=5.0)
    assert mu[0] == pytest.approx(1 + 0.75 * 2 + 0.375 * 1 + 0)


def test_weighted_km_by_hand():
    # weights 1, 2, 1 at Y = 1(e), 2(e), 3(c); tau = 3
    # t=1: h = 1/4 -> S=3/4 ; t=2: h = 2/3 -> S = 1/4
    Y = np.array([1., 2., 3.]); d = np.array([1, 1, 0])
    L = np.log(np.array([[1., 2., 1.]]))
    assert _km_rmst_sorted(L, Y, d, 3.0)[0] == pytest.approx(1 + 0.75 + 0.25)


def test_zero_weight_and_censored_nodes_do_not_change_mu():
    Y = np.array([1., 2., 3., 4.]); d = np.array([1, 0, 1, 1])
    base = _km_rmst_sorted(np.zeros((1, 4)), Y, d, 5.0)
    # a zero-weight event node at t=2.5
    Y2 = np.array([1., 2., 2.5, 3., 4.]); d2 = np.array([1, 0, 1, 1, 1])
    L2 = np.array([[0., 0., -np.inf, 0., 0.]])
    np.testing.assert_array_equal(_km_rmst_sorted(L2, Y2, d2, 5.0), base)


def test_tied_predictions_get_half_credit():
    Y = np.array([1., 2., 3.]); d = np.array([1, 1, 1])
    assert c_index(Y, np.array([0., 0., 0.]), d)[0] == pytest.approx(0.5)
    assert c_index(Y, np.array([1., 2., 2.]), d)[0] == pytest.approx((2 + 0.5) / 3)


# ------------------------------------------------------------- check 10: vectorized vs reference
@pytest.mark.parametrize("sigma,lam", [(0.1, 1.0), (0.3, 10.0), (1.0, 3.0), (10.0, 100.0), (0.5, np.inf)])
def test_vectorized_matches_reference(sigma, lam):
    Xt, Yt, dt, Xs, Ys, ds = toy()
    Q = np.random.default_rng(9).normal(size=(15, 2)) * 2
    tau = Yt.max()
    ev = KernelKMEvaluator(Q, Xt, Yt, dt, tau, Xs, Ys, ds)
    ref = [reference_rmst(z, Xt, Yt, dt, Xs, Ys, ds, sigma, lam, tau) for z in Q]
    np.testing.assert_allclose(ev.rmst(sigma, lam), ref, rtol=1e-10)


def test_far_query_is_finite_with_small_sigma():
    Xt, Yt, dt, Xs, Ys, ds = toy()
    Q = np.array([[50.0, -50.0]])                       # every linear weight underflows
    ev = KernelKMEvaluator(Q, Xt, Yt, dt, Yt.max(), Xs, Ys, ds)
    assert np.all(np.isfinite(ev.rmst(0.1, 1.0)))


# ------------------------------------------------------------- check 6: lambda = inf
def test_lambda_inf_equals_target_only_fixed_sigma():
    Xt, Yt, dt, Xs, Ys, ds = toy()
    tgt, src = dict(X=Xt, Y=Yt, delta=dt), dict(X=Xs, Y=Ys, delta=ds)
    Q = np.random.default_rng(3).normal(size=(30, 2))
    for s in SIGMA_GRID:
        a = predict_rmst(Q, tgt, src, s, np.inf)
        b = predict_rmst(Q, tgt, None, s, np.inf)
        np.testing.assert_array_equal(a, b)


def test_lambda_inf_cv_equals_target_kerkm_cv():
    Xt, Yt, dt, Xs, Ys, ds = toy(n_t=50)
    tgt, src = dict(X=Xt, Y=Yt, delta=dt), dict(X=Xs, Y=Ys, delta=ds)
    folds = make_folds(50, 123)
    a = cross_validate(tgt, src, folds, SIGMA_GRID, [np.inf])
    b = cross_validate(tgt, None, folds, SIGMA_GRID, [np.inf])
    assert a["best"] == b["best"] and a["mean_scores"] == b["mean_scores"]
    Q = np.random.default_rng(4).normal(size=(20, 2))
    np.testing.assert_array_equal(final_predict(tgt, src, Q, *a["best"])[0],
                                  final_predict(tgt, None, Q, *b["best"])[0])
    # the lambda=inf rows of the full Trans-KerKM table equal the Target-KerKM table
    full = cross_validate(tgt, src, folds, SIGMA_GRID, LAMBDA_GRID)
    inf_rows = [i for i, (s, l) in enumerate(full["candidates"]) if np.isinf(l)]
    assert [full["mean_scores"][i] for i in inf_rows] == b["mean_scores"]


# ------------------------------------------------------------- checks 4, 5: no leakage
def test_query_outcomes_and_other_queries_do_not_change_predictions():
    Xt, Yt, dt, Xs, Ys, ds = toy()
    tgt, src = dict(X=Xt, Y=Yt, delta=dt), dict(X=Xs, Y=Ys, delta=ds)
    Q = np.random.default_rng(5).normal(size=(25, 2))
    full = predict_rmst(Q, tgt, src, 0.5, 10.0)            # outcomes of Q are never an input
    sub = predict_rmst(Q[:7], tgt, src, 0.5, 10.0)          # drop other query points
    more = predict_rmst(np.vstack([Q, Q + 3]), tgt, src, 0.5, 10.0)
    np.testing.assert_array_equal(full[:7], sub)
    np.testing.assert_array_equal(full, more[:25])


def test_scaler_uses_target_training_only():
    Xt, Yt, dt, Xs, Ys, ds = toy()
    sc = TargetScaler(Xt)
    np.testing.assert_allclose(sc.mean_, Xt.mean(0)); np.testing.assert_allclose(sc.scale_, Xt.std(0))
    # changing the test set or the source cannot change the full-target fit
    _, sc2, tau = final_predict(dict(X=Xt, Y=Yt, delta=dt), dict(X=Xs * 5, Y=Ys, delta=ds),
                                np.zeros((3, 2)) + 99, 1.0, 10.0)
    np.testing.assert_array_equal(sc2.mean_, sc.mean_) ; assert tau == Yt.max()
    z = TargetScaler(np.column_stack([Xt[:, 0], np.ones(len(Xt))]))
    assert z.zero_var_.tolist() == [False, True] and z.scale_[1] == 1.0


def test_test_outcomes_do_not_change_selection_or_predictions():
    cfg, source, target, test = make_data("S3a", 10001, 1)
    r1, p1 = run_level(cfg, source, target, test, cv_seed(10001, "S3a", 1))
    test2 = dict(test); test2["Y"] = test["Y"][::-1].copy(); test2["delta"] = 1 - test["delta"]
    r2, p2 = run_level(cfg, source, target, test2, cv_seed(10001, "S3a", 1))
    for m in ("Trans-KerKM", "Target-KerKM", "Pooled-Cox", "Target-Cox"):
        np.testing.assert_array_equal(p1[m], p2[m])
    assert r1["cv"]["Trans-KerKM"]["best"] == r2["cv"]["Trans-KerKM"]["best"]


# ------------------------------------------------------------- check 3: IDs
def test_ids_disjoint_and_folds_disjoint():
    cfg, source, target, test = make_data("S1", 10002, 5)
    ids = [set(source["id"]), set(target["id"]), set(test["id"])]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    for tr, va in make_folds(len(target["Y"]), 7):
        assert not set(target["id"][tr]) & set(target["id"][va])


def test_setting1_nested_quotas():
    sizes = PANELS["S1"]["levels"]
    prev = None
    for i, n in enumerate(sizes):
        _, _, t, _ = make_data("S1", 10003, i)
        assert len(t["Y"]) == n and np.all(np.bincount(t["G"], minlength=5) == n // 5)
        if prev is not None:
            assert set(prev) <= set(t["id"])
        prev = t["id"]


# ------------------------------------------------------------- checks 2, 8: DGP and censoring
def test_s1_and_s3a_gamma025_configs_equal():
    a, b = level_config("S1", 50), level_config("S3a", 0.25)
    assert a["dgp"] == b["dgp"] and a["n_target"] == b["n_target"] and a["mix_target"] == b["mix_target"]


@pytest.mark.parametrize("panel", list(PANELS))
def test_theta_calibration(panel):
    for lv in PANELS[panel]["levels"]:
        dgp = level_config(panel, lv)["dgp"]
        th = calibrate_theta(dgp)
        assert abs(balanced_censor_rate(th, dgp) - TARGET_CENSOR_RATE) <= 1e-8
        assert abs(balanced_censor_rate(th, dgp, GH_NODES_CHECK) - TARGET_CENSOR_RATE) <= 1e-8


def test_theta_matches_monte_carlo():
    dgp = dgp_gamma(1.0)
    th = calibrate_theta(dgp)
    r = np.random.default_rng(0)
    m, s, b, h0 = dgp.arrays()
    rates = []
    for g in range(5):
        X = r.normal(m[g], s[g], size=(400_000, 2))
        lam = h0[g] * np.exp(X @ b[g])
        rates.append(np.mean(th / (th + lam)))
    assert np.mean(rates) == pytest.approx(0.10, abs=1e-3)
