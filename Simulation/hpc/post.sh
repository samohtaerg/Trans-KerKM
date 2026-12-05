#!/bin/bash
#SBATCH --ntasks=1
# Tables and the five simulation panels; runs after all arrays of run_all.sh have ended.
cd "$REPO"
"$PY" Simulation/summarize.py --out "$OUT"
