#!/bin/bash
# Same pipeline without SLURM (pilot / laptop check). Default: pilot reps 10000-10009.
#   bash simulation_revision/hpc/run_local.sh [RUN_DIR] [REPS]
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$HPC_DIR/../.." && pwd)"
RUN_DIR="${1:-$REPO_DIR/sim_runs/pilot_$(date +%Y%m%d_%H%M%S)}"
REPS="${2:-10000-10009}"
PY="${PY:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd "$REPO_DIR"
"$PY" -m pytest simulation_revision/tests -q -p no:cacheprovider
first="${REPS%-*}"; last="${REPS#*-}"
for P in S1 S2a S2b S3a S3b; do
    for r in $(seq "$first" "$last"); do
        "$PY" -m simulation_revision.run_replicate --panel "$P" --rep "$r" --run-dir "$RUN_DIR"
    done
done
"$PY" -m simulation_revision.aggregate --run-dir "$RUN_DIR" --reps "$REPS"
"$PY" -m simulation_revision.plot_figures --run-dir "$RUN_DIR"
echo "Done: $RUN_DIR"
