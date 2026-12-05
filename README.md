# Trans-KerKM

Code for **Local Transfer Learning for Individualized Survival Prediction in Rare Cancers: A Pan-Cancer TCGA Study**.

---

## Requirements

The demo and the TCGA analysis use

```
numpy==2.0.2
scikit-learn==1.6.1
scipy==1.13.1
lifelines==0.30.0
pandas==2.2.2
```

The simulation pins its own versions in `Simulation/requirements.txt`.

---

## Demo

The demo illustrates Trans-KerKM with one simulated dataset and an imbalanced target mixture. It uses a fixed seed, subgroup-specific censoring and a reduced tuning grid.

**Google Colab** (no setup required):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1iD5HMgU08i5X3aI9z2pNCohy_skvXmQP#scrollTo=d6wk-ykGeE7L)

**Local:**

```bash
pip install numpy scipy scikit-learn lifelines
python demo/trans_kerkm_demo_py.py
```

**Expected runtime:** under 60 seconds. 


**Expected output:**
```
============================================================
Results Summary
============================================================
Method                       C-index
------------------------------------
Trans-KerKM                   0.7557 <-- proposed
Target-KerKM                  0.7298
Pool-Cox                      0.6058
Target-Cox                    0.6108
============================================================
```

---
## Simulation

Section 5 presents the five simulation designs in Figure 8a–e. The [formal simulation code used for the manuscript](https://github.com/samohtaerg/Trans-KerKM/tree/7d4abf2c73d845fb37758ea0ceec38a59b385629) is archived on GitHub. The `Simulation/` directory contains the current implementation.

### Settings

Every setting has five latent groups, n_source = 2000, an independent test set of 1000 patients, and 100 replicates. The source always contains the five groups in equal shares; the target and test samples are either *balanced* (equal shares) or *imbalanced* (shares 0.5, 0.2, 0.3, 0, 0).

| Setting | Figure | Target/test mixture | Varied parameter | n_target |
|---|---|---|---|---|
| 1  | 8a | balanced   | target sample size, 50 to 1600 | varied |
| 2a | 8b | balanced   | signal level ℓ = 0, …, 7 | 50 |
| 2b | 8c | imbalanced | signal level ℓ = 0, …, 7 | 50 |
| 3a | 8d | balanced   | feature separation γ = 0, 0.25, …, 2 | 50 |
| 3b | 8e | imbalanced | feature separation γ = 0, 0.25, …, 2 | 50 |

Within group g, X ~ N(μ_g, diag(sd_g²)), the event time follows a Cox model with baseline hazard h0_g and coefficients β_g, and censoring is C ~ Exp(θ) with one θ for all groups, calibrated so that the balanced population has 10% expected censoring. Settings 1 and 3 use group means μ0 + γΔ_g with a common SD (Setting 1: γ = 0.25). Setting 2 uses fixed separated means with group-specific SDs, and the second coefficient of β_g grows with ℓ. All values are in `Simulation/settings.py`.

### Methods

- **Trans-KerKM**: kernel-weighted Kaplan–Meier on target + source; source units are down-weighted by λ.
- **Target-KerKM**: the same estimator on the target sample only (λ = ∞).
- **Pooled-Cox**: Cox model on target + source.
- **Target-Cox**: Cox model on the target sample only.

The kernel methods predict the restricted mean survival time up to the largest target training time, after standardizing covariates with the target training mean and SD. σ ∈ {0.1, 0.32, 1, 3.2, 10} and λ ∈ {1, 3.2, 10, 32, 100, ∞} are chosen by 5-fold cross-validation on the target sample. All methods are scored by the C-index on the test set.

### Run

Create the environment once:

```bash
python3 -m venv /scratch/<user>/venvs/kerkm_sim
/scratch/<user>/venvs/kerkm_sim/bin/pip install -r Simulation/requirements.txt
```

Set `ACCOUNT`, `PY` and `OUT` at the top of `Simulation/hpc/run_all.sh`, then

```bash
bash Simulation/hpc/run_all.sh
```

This submits one SLURM array per setting (replicates 0–99) and a final job that writes the summary tables and figures. Each replicate takes under a minute on one core.

Without SLURM:

```bash
for S in S1 S2a S2b S3a S3b; do for r in $(seq 0 99); do
  python Simulation/run.py --setting $S --rep $r --out results
done; done
python Simulation/summarize.py --out results
```

### Output

- `results/raw/<setting>/rep_<r>.json`: test C-index of each method, selected (σ, λ), θ and censoring rates, for every level.
- `results/summary/`: `cindex_summary.csv` (mean, SD, Monte Carlo SE), `paired_differences.csv` (Trans-KerKM minus each competitor), `censoring.csv`, `selected_params.csv`.
- `results/figures/fig9{a..e}_<setting>.pdf|png`: Figure 8 panels retain the original `fig9` filenames. Error bars are Monte Carlo standard errors.

The code that produced the figures in the earlier version of the paper is kept under the git tag `original-simulation`.

## TCGA

The main analysis uses 5,371 patients from BRCA, GBM, OV, UCEC, KIRC, HNSC, LGG, THCA and PRAD. Each draw selects `J` target cancers, samples 50 target patients and samples 20% of the remaining nine-cancer cohort as the source. The other patients from the selected cancers form the test set. The kernel methods use three-fold cross-validation on the target training sample.

### Prepare the data

Download one clinical JSON export for each of the nine projects from the [GDC Data Portal](https://portal.gdc.cancer.gov/projects) into one directory. The manuscript used the March 5, 2026 exports, named, for example, `clinical.project-tcga-brca.2026-03-05.json`. From the repository root, run:

```bash
python "Real Data Result/TCGA Dataset/tcga_data_cleaning.py" --raw-dir /path/to/clinical_exports --output tcga_nine.json
```

The seven covariates are age, sex, total treatment entries and counts of chemotherapy, radiation, surgery and hormone-therapy entries from the first listed diagnosis. The five projects bundled in `Real Data Result/TCGA Dataset/` are an earlier example.

### Run the analysis

```bash
python "Real Data Result/run_tcga.py" --data tcga_nine.json --j 9 --seed 0 --out results/tcga
```

Each run writes one JSON file with the four methods' overall, within-cancer and cancer-specific C-indices, test event counts and the selected tuning parameters. Within-cancer concordance pools comparable pairs from the same cancer. The manuscript uses draws with at least 20 test events. For each `J` from 1 to 9, the main analysis uses seeds 0–999 and the additional 100-draw comparison uses 34000–34099. On SLURM, `KERKM_K` and `SLURM_ARRAY_TASK_ID` supply the defaults for `--j` and `--seed`.
