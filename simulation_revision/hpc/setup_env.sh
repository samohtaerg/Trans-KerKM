#!/bin/bash
# Create the venv once (skipped if it already imports every package).
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HPC_DIR/config.sh"
[ -n "$MODULE_LOAD" ] && eval "$MODULE_LOAD"

if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c "import numpy, scipy, sklearn, pandas, lifelines, matplotlib, pytest" 2>/dev/null; then
    echo "[env] using existing venv $VENV"
else
    echo "[env] creating venv $VENV"
    mkdir -p "$(dirname "$VENV")"
    "$PYTHON_BIN" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip -q
    "$VENV/bin/python" -m pip install -q -r "$HPC_DIR/../requirements.txt"
fi
"$VENV/bin/python" -c "import sys, numpy, scipy, sklearn, pandas, lifelines, matplotlib; print('[env] python', sys.version.split()[0], '| numpy', numpy.__version__, '| lifelines', lifelines.__version__)"
