"""Aggregate replicate outputs of a run into summary tables.

    python -m simulation_revision.aggregate --run-dir RUN_DIR [--reps 0-99]

Writes RUN_DIR/summary/: cindex_summary.csv, paired_differences.csv, censoring.csv,
failures.csv, selected_params.csv, summary.json. MC SE = sample SD / sqrt(N_valid).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .configs import N_REPS, PANELS, config_hash
from .pipeline import METHODS


def parse_reps(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _stats(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n == 0:
        return n, None, None, None
    sd = float(np.std(x, ddof=1)) if n > 1 else None
    return n, float(np.mean(x)), sd, (sd / np.sqrt(n) if sd is not None else None)


def _write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def aggregate(run_dir, reps):
    run_dir = Path(run_dir)
    out = run_dir / "summary"; out.mkdir(parents=True, exist_ok=True)
    summ, paired, cens, fails, params = [], [], [], [], []
    js = {"reps_planned": len(reps), "panels": {}}
    for panel, p in PANELS.items():
        recs, missing = [], []
        for r in reps:
            f = run_dir / "raw" / panel / f"rep_{r}.json"
            if not f.exists():
                missing.append(r); continue
            rec = json.loads(f.read_text())
            if not rec.get("complete"):
                missing.append(r); continue
            recs.append(rec)
        if not recs:
            continue
        hashes = {(x["config_hash"], x["code_hash"]) for x in recs}
        if len(hashes) > 1:
            raise SystemExit(f"{panel}: replicates were produced by different config/code versions: {hashes}")
        if recs[0]["config_hash"] != config_hash(panel):
            print(f"[warn] {panel}: stored config hash differs from current code's config")
        for r in missing:
            fails.append({"panel": panel, "rep": r, "level": "", "method": "ALL", "reason": "missing output"})
        pj = {"figure": p["figure"], "param": p["param"], "levels": p["levels"], "n_files": len(recs),
              "code_hash": recs[0]["code_hash"], "git": recs[0].get("git"), "methods": {}}
        for i, lv in enumerate(p["levels"]):
            per = [x["levels"][i] for x in recs]
            for m in METHODS:
                vals = [L["methods"][m]["c_index"] for L in per]
                n, mean, sd, se = _stats(vals)
                summ.append({"panel": panel, "figure": p["figure"], "param": p["param"],
                             "level": lv, "method": m, "n_planned": len(reps), "n_valid": n,
                             "mean": mean, "sd": sd, "mc_se": se})
                pj["methods"].setdefault(m, {"mean": [], "mc_se": [], "n_valid": []})
                pj["methods"][m]["mean"].append(mean); pj["methods"][m]["mc_se"].append(se)
                pj["methods"][m]["n_valid"].append(n)
                for x, L in zip(recs, per):
                    mm = L["methods"][m]
                    if mm["c_index"] is None:
                        fails.append({"panel": panel, "rep": x["rep"], "level": lv, "method": m,
                                      "reason": mm.get("failure")})
                    for wmsg in mm.get("warnings", []) or []:
                        fails.append({"panel": panel, "rep": x["rep"], "level": lv, "method": m,
                                      "reason": "warning: " + wmsg})
            for m in METHODS[1:]:
                diffs = [(L["methods"]["Trans-KerKM"]["c_index"] - L["methods"][m]["c_index"])
                         if None not in (L["methods"]["Trans-KerKM"]["c_index"], L["methods"][m]["c_index"])
                         else None for L in per]
                n, mean, sd, se = _stats(diffs)
                paired.append({"panel": panel, "level": lv, "comparison": f"Trans-KerKM - {m}",
                               "n_valid_pairs": n, "mean_diff": mean, "sd": sd, "mc_se": se,
                               "n_trans_better": int(sum(1 for d in diffs if d is not None and d > 0))})
            for role in ("source", "target", "test"):
                row = {"panel": panel, "level": lv, "role": role, "theta": per[0]["theta"]["theta"],
                       "theoretical_balanced_rate": per[0]["theta"]["balanced_rate_theoretical"],
                       "mean_rate": _stats([L["censoring"][role]["rate"] for L in per])[1]}
                for g in range(1, 6):
                    rates = [L["censoring"][role]["by_group"].get(str(g), {}).get("rate") for L in per]
                    row[f"mean_rate_g{g}"] = _stats(rates)[1]
                cens.append(row)
            for m in ("Trans-KerKM", "Target-KerKM"):
                cnt = Counter(tuple(L["cv"][m]["best"]) for L in per if L["cv"][m]["best"] is not None)
                for (s, l), c in sorted(cnt.items(), key=lambda kv: -kv[1]):
                    params.append({"panel": panel, "level": lv, "method": m, "sigma": s, "lambda": l, "count": c})
        js["panels"][panel] = pj
    _write_csv(out / "cindex_summary.csv", summ)
    _write_csv(out / "paired_differences.csv", paired)
    _write_csv(out / "censoring.csv", cens)
    _write_csv(out / "failures.csv", fails or [{"panel": "", "rep": "", "level": "", "method": "", "reason": "none"}])
    _write_csv(out / "selected_params.csv", params)
    (out / "summary.json").write_text(json.dumps(js, indent=1))
    print(f"[aggregate] wrote {out}")
    return js


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--reps", default=f"0-{N_REPS - 1}")
    a = ap.parse_args(argv)
    aggregate(a.run_dir, parse_reps(a.reps))


if __name__ == "__main__":
    main()
