# Simulation revision: changes relative to `Simulation/*.py`

The three original scripts (`Target_Size.py`, `Signal_Level.py`, `Feature_Separation.py`)
and their results are kept unchanged. `simulation_revision/` replaces them with one common
core plus five explicit panel configurations. Results from the new protocol must be
regenerated; old figures are not results of this implementation.

## New protocol decisions (to be disclosed in the paper)

| | Old implementation | Revised protocol |
|---|---|---|
| A. Target replication | Signal/Feature: each target row repeated 10x before CV (`np.repeat`); Target_Size: none | Removed. 50 target patients are 50 rows; borrowing strength is controlled only by lambda |
| B. Tuning grid | sigma 0.1–1 (S1, S3) or 0.1–10 (S2); lambda 1–10 (S1, S3) or 0.1–10 (S2) | All panels: sigma = logspace(-1, 1, 5); lambda = logspace(0, 2, 5) + {inf} |
| C. Standardization | Fit on source+target (S2, S3) or source+target+**test** (S1) | Fit on target training data only (ddof=0); refit inside each CV fold; source and test are only transformed |
| D. Prediction summary | Trapezoid area under the KM curve up to the largest source/target time | Exact step-function integral of S(t\|z) on [0, tau], tau = max target-training Y |
| E. Censoring | Group-specific theta_g = (0.1/0.9) h0_g exp(beta_g' mu_g) (depends on the latent group; actual rate differs from 10%) | One C ~ Exp(theta) for all groups and roles, independent of (G, X, T); theta solves the balanced-reference expected censoring rate = 10% (Gauss-Hermite, residual <= 1e-8) |

## Other implementation fixes

- CV folds: 3 (S1) / 5 (S2, S3) → 5 everywhere; folds drawn once on the target patients and reused by every candidate and both kernel methods.
- Distance-based leave-one-out (`K > 0.999` zeroed) removed: validation/test points are never training points, and genuinely close neighbors now count.
- Time grid and risk sets come only from training data that enter the estimator; query outcomes are never passed to the predictor.
- lambda = inf runs the target-only branch, numerically identical to Target-KerKM (tested at fixed sigma and through full CV).
- Weighted sums computed in log space; no 0/0 from underflow, no smoothing constant.
- Failures are recorded as NA with a reason (no 0 / 0.5 substitutes); a fold without admissible pairs fails the replicate's kernel CV.
- Tie-breaking in CV: first candidate in a fixed order (lambda = inf first, then decreasing lambda; increasing sigma).
- Cox: lifelines `CoxPHFitter(penalizer=0)`, fitted on the same target-scaler coordinates; Pooled-Cox uses source + target without replication.
- Seeds: `SeedSequence(20261108, spawn_key=(rep, panel, level, role, group, stream))`; separate streams for X, U and C. Setting 1 shares source/test across n_target and uses nested target subsamples (first n_g rows of each group).
- Data: fixed group quotas as before; patient IDs disjoint across source/target/test.
- MC SE = sample SD / sqrt(N_valid), computed from saved results; paired differences use valid pairs.
- Saved per replicate: config and code hashes, git commit, package versions, theta, censoring counts by role and group, CV score tables, selected parameters, test C-indices, failures, runtime, and test Y/delta with all four methods' scores (`.npz`).

## Data-generating settings (unchanged design, now explicit in `configs.py`)

- Setting 1 (Fig 9a): balanced, gamma = 0.25, weak beta, n_target in {50, ..., 1600}.
- Settings 2a/2b (Fig 9b/9c): "separate" means (= mu0 + 1·Delta) **with group-specific SDs**, ell = 0..7,
  beta_2 = (0.1+0.10ell, 0.1+0.15ell, 0.1, 0.1+0.20ell, 0.1+0.05ell); ell = 2 equals the weak beta.
- Settings 3a/3b (Fig 9d/9e): gamma in {0, 0.25, ..., 2}, common SD (3, 0.5), weak beta.
- balanced/unbalanced differ only in the target/test mixture (0.2,...,0.2) vs (0.5, 0.2, 0.3, 0, 0).

## Note for the manuscript

With one common theta, censoring is 10% in the balanced reference population but varies by
group (pilot: roughly 0–42% across groups) and is not 10% in the unbalanced target/test.
Report the realized rates from `summary/censoring.csv`.
