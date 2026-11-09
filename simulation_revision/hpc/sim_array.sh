#!/bin/bash
#SBATCH --ntasks=1
#
# One replicate (= SLURM_ARRAY_TASK_ID) of one panel. Submitted by run_all.sh, which
# passes PANEL, RUN_DIR, CODE_DIR, PY, MODULE_LOAD, GIT_COMMIT via --export.
set -euo pipefail
: "${PANEL:?}" "${RUN_DIR:?}" "${CODE_DIR:?}" "${PY:?}"
[ -n "${MODULE_LOAD:-}" ] && eval "$MODULE_LOAD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

cd "$CODE_DIR"
"$PY" -m simulation_revision.run_replicate --panel "$PANEL" --rep "$SLURM_ARRAY_TASK_ID" --run-dir "$RUN_DIR"
echo "Completed: panel=${PANEL} rep=${SLURM_ARRAY_TASK_ID}"
