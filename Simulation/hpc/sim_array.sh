#!/bin/bash
#SBATCH --ntasks=1
# One replicate (SLURM_ARRAY_TASK_ID) of one setting; submitted by run_all.sh.
export OMP_NUM_THREADS=1
cd "$REPO"
"$PY" Simulation/run.py --setting "$SETTING" --rep "$SLURM_ARRAY_TASK_ID" --out "$OUT"
