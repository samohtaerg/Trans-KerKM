#!/bin/bash
#SBATCH --ntasks=1
# Tables and Figure 9a-e; runs after all arrays of run_all.sh have ended.
cd "$REPO"
"$PY" Simulation/summarize.py --out "$OUT"
