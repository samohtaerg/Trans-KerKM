"""Entry point: one replicate of one panel (all levels).

    python -m simulation_revision.run_replicate --panel S2b --rep 7 --run-dir RUN_DIR

Writes RUN_DIR/raw/<panel>/rep_<rep>.json (all bookkeeping) and .npz (test Y/delta and
the four methods' test scores, enough to recompute every C-index).
An existing output is reused only if its config hash and code hash match; otherwise abort.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .configs import PANELS, config_hash, panel_config_dict
from .pipeline import cv_seed, make_data, run_level

PKG_DIR = Path(__file__).resolve().parent


def code_hash():
    h = hashlib.sha256()
    for f in sorted(PKG_DIR.rglob("*.py")):
        if "tests" in f.parts:
            continue
        h.update(f.relative_to(PKG_DIR).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def git_version():
    if os.environ.get("GIT_COMMIT"):          # set by run_all.sh (jobs run from a code snapshot)
        return os.environ["GIT_COMMIT"]
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PKG_DIR, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=PKG_DIR, capture_output=True, text=True, timeout=10).stdout.strip()
        return rev + ("-dirty" if dirty else "") if rev else "unknown"
    except Exception:            # noqa: BLE001
        return "unknown"


def environment():
    import lifelines, pandas, scipy, sklearn
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "lifelines": lifelines.__version__,
            "pandas": pandas.__version__}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return None if np.isnan(o) else ("inf" if np.isinf(o) else o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run(panel, rep, run_dir, levels=None):
    out_dir = Path(run_dir) / "raw" / panel
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath, npath = out_dir / f"rep_{rep}.json", out_dir / f"rep_{rep}.npz"
    chash, khash = config_hash(panel), code_hash()
    if jpath.exists():
        old = json.loads(jpath.read_text())
        if old.get("config_hash") == chash and old.get("code_hash") == khash and old.get("complete"):
            print(f"[skip] {jpath} already complete with matching hashes")
            return
        raise SystemExit(f"{jpath} exists with different config/code hash or incomplete; use a new run dir")

    t0 = time.time()
    p = PANELS[panel]
    level_idx = range(len(p["levels"])) if levels is None else levels
    rec = {"panel": panel, "figure": p["figure"], "rep": rep, "config_hash": chash, "code_hash": khash,
           "git": git_version(), "env": environment(), "config": panel_config_dict(panel), "levels": []}
    preds, cache = {}, {}
    for i in level_idx:
        cfg, source, target, test = make_data(panel, rep, i, cache)
        res, pr = run_level(cfg, source, target, test, cv_seed(rep, panel, i))
        res["level_index"] = i
        rec["levels"].append(res)
        preds.update({f"L{i}_{k}": np.asarray(v) for k, v in pr.items()})
        cs = " ".join(f"{m}={res['methods'][m]['c_index']:.4f}" for m in res["methods"])
        print(f"[{panel} rep={rep}] {p['param']}={cfg['level']}: {cs}  ({res['runtime_sec']:.1f}s)", flush=True)
    rec["runtime_sec"] = time.time() - t0
    rec["complete"] = levels is None
    np.savez_compressed(npath, **preds)
    tmp = jpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean(rec)))
    os.replace(tmp, jpath)
    print(f"[done] {panel} rep={rep} in {rec['runtime_sec']:.1f}s -> {jpath}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True, choices=list(PANELS))
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--levels", type=int, nargs="*", default=None, help="level indices (debug only)")
    a = ap.parse_args(argv)
    run(a.panel, a.rep, a.run_dir, a.levels)


if __name__ == "__main__":
    main()
