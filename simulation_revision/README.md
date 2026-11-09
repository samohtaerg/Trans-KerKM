# Trans-KerKM simulation (revised protocol)

Reproduces Figure 9a–e (Settings 1, 2a, 2b, 3a, 3b). See `CHANGES.md` for differences from `Simulation/`.

## One command on the HPC

```bash
cd ~/Trans-KerKM && git pull
bash simulation_revision/hpc/run_all.sh
```

This creates the venv (first time only), runs the acceptance tests, snapshots the code into
the run directory, submits one SLURM array (replicates 0–99) per panel, and submits an
aggregate-and-plot job that starts after all arrays end. Settings live in `hpc/config.sh`.

Pilot (replicates 10000–10009, not part of the formal results):

```bash
RUN_ID=pilot REPS=10000-10009 bash simulation_revision/hpc/run_all.sh
```

Without SLURM: `bash simulation_revision/hpc/run_local.sh`.

## Outputs (`$RUN_DIR`)

- `raw/<panel>/rep_<k>.json|.npz` – everything for one replicate
- `summary/cindex_summary.csv` – planned vs valid N, mean, SD, MC SE per panel/level/method
- `summary/paired_differences.csv` – Trans-KerKM minus each competitor (valid pairs, MC SE)
- `summary/censoring.csv` – theta, theoretical and realized censoring (overall and by group)
- `summary/failures.csv`, `summary/selected_params.csv`
- `figures/fig9{a..e}_<panel>.pdf|.png` – error bars are Monte Carlo SE

## Layout

```
core/dgp.py        data generation, theta calibration
core/kernel_km.py  scaler, kernel-weighted KM, exact RMST
core/cv.py         grids, 5-fold CV, final fit
core/cox.py        unpenalized Cox baselines
core/scoring.py    C-index wrapper
configs.py         the five panels
pipeline.py        one replicate x one level, all four methods
run_replicate.py   entry point (one panel, one replicate)
aggregate.py, plot_figures.py
tests/             acceptance checks (python -m pytest simulation_revision/tests -q)
hpc/               run_all.sh, sim_array.sh, post.sh, setup_env.sh, config.sh, run_local.sh
```
