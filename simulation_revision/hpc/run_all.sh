#!/bin/bash
# ============================================================
# Master script: from a fresh `git pull` to Figure 9a-e.
#
#   cd ~/Trans-KerKM && git pull
#   bash simulation_revision/hpc/run_all.sh                       # formal run, reps 0-99
#   RUN_ID=pilot REPS=10000-10009 bash simulation_revision/hpc/run_all.sh   # pilot
#
# Steps: (1) venv  (2) acceptance tests (abort on failure)  (3) snapshot code into the
# run directory  (4) one SLURM array per panel  (5) aggregate + plot job that starts
# after all arrays end (afterany: failed replicates are counted, not hidden).
# ============================================================
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$HPC_DIR/../.." && pwd)"
source "$HPC_DIR/config.sh"

if [ -e "$RUN_DIR" ]; then
    echo "[abort] $RUN_DIR already exists; choose a new RUN_ID" >&2; exit 1
fi
mkdir -p "$RUN_DIR" "$LOG_DIR"

# (1) environment
bash "$HPC_DIR/setup_env.sh"
PY="$VENV/bin/python"

# (2) acceptance tests (~10 s)
if [ "${SKIP_TESTS:-0}" != "1" ]; then
    echo "[tests] running acceptance tests"
    (cd "$REPO_DIR" && OMP_NUM_THREADS=1 "$PY" -m pytest simulation_revision/tests -q -p no:cacheprovider) \
        | tee "$RUN_DIR/tests.log"
fi

# (3) snapshot code + provenance (a later git pull cannot change queued jobs)
GIT_COMMIT="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$REPO_DIR" status --porcelain -- simulation_revision 2>/dev/null)" ]; then
    GIT_COMMIT="${GIT_COMMIT}-dirty"
fi
CODE_DIR="$RUN_DIR/code"
mkdir -p "$CODE_DIR"
cp -r "$REPO_DIR/simulation_revision" "$CODE_DIR/"
find "$CODE_DIR" -name "__pycache__" -type d -prune -exec rm -rf {} +
echo "$GIT_COMMIT" > "$RUN_DIR/git_commit.txt"
"$PY" -m pip freeze > "$RUN_DIR/pip_freeze.txt"
cp "$HPC_DIR/config.sh" "$RUN_DIR/config_used.sh"
{ echo "RUN_ID=$RUN_ID"; echo "REPS=$REPS"; echo "PANELS=$PANELS"; echo "GIT_COMMIT=$GIT_COMMIT"; } > "$RUN_DIR/run_info.txt"

EXPORTS="ALL,RUN_DIR=$RUN_DIR,CODE_DIR=$CODE_DIR,PY=$PY,GIT_COMMIT=$GIT_COMMIT,REPS=$REPS,MODULE_LOAD=$MODULE_LOAD"

# (4) one array per panel
DEP=""
for P in $PANELS; do
    JID=$(sbatch --parsable \
        --account="$ACCOUNT" --job-name="kerkm_sim_$P" --array="$REPS" \
        --cpus-per-task="$SIM_CPUS" --mem="$SIM_MEM" --time="$SIM_TIME" \
        --output="$LOG_DIR/${P}_%A_%a.out" --error="$LOG_DIR/${P}_%A_%a.err" \
        --export="$EXPORTS,PANEL=$P" "$HPC_DIR/sim_array.sh")
    JID="${JID%%;*}"
    echo "[submit] $P -> job $JID"
    DEP="$DEP:$JID"
done

# (5) aggregate + figures after every array has ended
PJID=$(sbatch --parsable \
    --account="$ACCOUNT" --job-name="kerkm_sim_post" --dependency="afterany$DEP" \
    --cpus-per-task=1 --mem="$POST_MEM" --time="$POST_TIME" \
    --output="$LOG_DIR/post_%j.out" --error="$LOG_DIR/post_%j.err" \
    --export="$EXPORTS" "$HPC_DIR/post.sh")
echo "[submit] post-processing -> job ${PJID%%;*} (after$DEP)"
echo
echo "Run directory: $RUN_DIR"
echo "Logs:          $LOG_DIR"
echo "Figures will appear in $RUN_DIR/figures when job ${PJID%%;*} finishes."
