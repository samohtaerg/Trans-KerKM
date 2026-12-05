#!/bin/bash
# Submit all simulations, then the summary job that writes the tables and the five simulation panels.
#   bash Simulation/hpc/run_all.sh
set -euo pipefail

ACCOUNT=torch_pr_651_general
PY=/scratch/ac10374/venvs/kerkm_sim/bin/python
OUT=/scratch/ac10374/transkerkm_sim/$(date +%Y%m%d_%H%M%S)
REPS=0-99

HPC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HPC/../.." && pwd)"
mkdir -p "$OUT/logs"
EXPORT="ALL,OUT=$OUT,PY=$PY,REPO=$REPO"

DEP=""
for S in S1 S2a S2b S3a S3b; do
    J=$(sbatch --parsable --account=$ACCOUNT --job-name=kerkm_$S --array=$REPS \
        --cpus-per-task=1 --mem=4G --time=01:00:00 --output="$OUT/logs/${S}_%a.out" \
        --export="$EXPORT,SETTING=$S" "$HPC/sim_array.sh")
    DEP="$DEP:${J%%;*}"
done

sbatch --account=$ACCOUNT --job-name=kerkm_summary --dependency=afterany$DEP \
    --cpus-per-task=1 --mem=8G --time=00:30:00 --output="$OUT/logs/summary.out" \
    --export="$EXPORT" "$HPC/post.sh"

echo "Results: $OUT"
