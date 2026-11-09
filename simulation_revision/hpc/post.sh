#!/bin/bash
#SBATCH --ntasks=1
#
# Runs after all simulation arrays finish (dependency afterany): aggregate + Figure 9a-e.
set -euo pipefail
: "${RUN_DIR:?}" "${CODE_DIR:?}" "${PY:?}" "${REPS:?}"
[ -n "${MODULE_LOAD:-}" ] && eval "$MODULE_LOAD"
export MPLBACKEND=Agg

cd "$CODE_DIR"
"$PY" -m simulation_revision.aggregate --run-dir "$RUN_DIR" --reps "$REPS"
"$PY" -m simulation_revision.plot_figures --run-dir "$RUN_DIR"
echo "Figures: $RUN_DIR/figures"
echo "Tables:  $RUN_DIR/summary"
