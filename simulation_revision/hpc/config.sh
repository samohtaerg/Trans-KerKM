#!/bin/bash
# ============================================================
# USER CONFIGURATION for the Trans-KerKM simulation (edit here only)
# Any variable can also be overridden from the command line, e.g.
#   RUN_ID=pilot REPS=10000-10009 bash simulation_revision/hpc/run_all.sh
# ============================================================
ACCOUNT="${ACCOUNT:-torch_pr_651_general}"
SCRATCH="${SCRATCH_ROOT:-/scratch/ac10374}"

# Python: a dedicated venv is created on first use from requirements.txt
PYTHON_BIN="${PYTHON_BIN:-python3}"          # interpreter used to create the venv (needs >= 3.10)
MODULE_LOAD="${MODULE_LOAD:-}"                # e.g. "module load python/3.11" if the cluster needs it
VENV="${VENV:-$SCRATCH/venvs/kerkm_sim}"

# Run identity: every run gets its own directory; old results are never overwritten
RUN_ID="${RUN_ID:-sim_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-$SCRATCH/transkerkm_sim/$RUN_ID}"
LOG_DIR="${LOG_DIR:-$SCRATCH/logs/transkerkm_sim/$RUN_ID}"

REPS="${REPS:-0-99}"                          # formal replicates; pilot uses 10000-10009
PANELS="${PANELS:-S1 S2a S2b S3a S3b}"        # Figure 9a, 9b, 9c, 9d, 9e

# Resources (pilot timing, 1 core: S1 ~20 s per replicate, others ~5 s)
SIM_CPUS="${SIM_CPUS:-1}"
SIM_MEM="${SIM_MEM:-4G}"
SIM_TIME="${SIM_TIME:-01:00:00}"
POST_MEM="${POST_MEM:-8G}"
POST_TIME="${POST_TIME:-00:30:00}"
