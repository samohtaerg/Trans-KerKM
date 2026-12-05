# -*- coding: utf-8 -*-
"""
tcga_data_cleaning.py
---------------------
Combine GDC clinical JSON exports into the survival analysis table.

Usage
-----
    python tcga_data_cleaning.py --raw-dir PATH --output tcga_nine.json

With no arguments, process the bundled five-project example.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

# Project order in the manuscript input, retained for seeded sampling.
PAPER_CANCERS = ('brca', 'gbm', 'ov', 'ucec', 'kirc', 'hnsc', 'lgg', 'thca', 'prad')

# Bundled five-project example.
EXAMPLE_DIR = Path(__file__).resolve().parent / "Raw Data"
FILE_MAPPING = {
    'brca': 'clinical.project-tcga-brca.2025-07-25.json',
    'ov':   'clinical.project-tcga-ov.2025-07-25.json',
    'luad': 'clinical.project-tcga-luad.2025-07-25.json',
    'gbm':  'clinical.project-tcga-gbm.2025-07-25.json',
    'ucec': 'clinical.project-tcga-ucec.2025-07-25.json',
}


def json_to_dataframe_final(json_data):
    """Extract survival follow-up and counts of first-diagnosis treatment records."""
    rows = []
    for patient in json_data:
        row = {}
        row['submitter_id'] = patient.get('submitter_id')

        demo = patient.get('demographic') or {}
        row['age_at_index'] = demo.get('age_at_index')
        row['vital_status'] = demo.get('vital_status')
        row['gender'] = demo.get('gender')

        diagnoses = patient.get('diagnoses') or []
        diag = (diagnoses[0] or {}) if diagnoses else {}
        follow_ups = patient.get('follow_ups') or []
        fu = next((f for f in follow_ups
                   if f and f.get('timepoint_category') == 'Last Contact'), {})
        row['survival_time'] = fu.get('days_to_follow_up') or diag.get('days_to_last_follow_up')

        treatments = diag.get('treatments') or []
        treatment_types = [t.get('treatment_type') or '' for t in treatments if t is not None]
        row['num_treatments']  = len(treatment_types)
        row['chemotherapy']    = sum(1 for t in treatment_types if 'Chemotherapy' in t)
        row['radiation']       = sum(1 for t in treatment_types if 'Radiation' in t)
        row['surgery']         = sum(1 for t in treatment_types if 'Surgery' in t)
        row['hormone_therapy'] = sum(1 for t in treatment_types if 'Hormone' in t)

        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path,
                        help="directory of GDC project clinical JSON exports for the nine manuscript cancers")
    parser.add_argument("--output", type=Path,
                        help="output JSON (default: tcga_nine.json for the manuscript cohort)")
    args = parser.parse_args()

    if args.raw_dir is None:
        paths = {name: EXAMPLE_DIR / filename for name, filename in FILE_MAPPING.items()}
        output = args.output or Path("combined_survival_final.json")
    else:
        paths = {}
        for name in PAPER_CANCERS:
            matches = list(args.raw_dir.glob(f"clinical.project-tcga-{name}.*.json"))
            if len(matches) != 1:
                parser.error(f"Expected one clinical export for TCGA-{name.upper()} in "
                             f"{args.raw_dir}, found {len(matches)}.")
            paths[name] = matches[0]
        output = args.output or Path("tcga_nine.json")

    dfs = []
    for name, path in paths.items():
        with path.open(encoding="utf-8") as f:
            df = json_to_dataframe_final(json.load(f))
        print(f"Loaded {name}: {len(df)} records")
        df['cancer_type'] = name
        dfs.append(df)
    combined_df = pd.concat(dfs, ignore_index=True)

    # Filter and prepare survival outcomes
    survival_df = combined_df[
        (combined_df['survival_time'] > 0) &
        (combined_df['vital_status'].isin(['Alive', 'Dead'])) &
        (combined_df['age_at_index'].notna())
    ].copy()

    survival_df['T'] = survival_df['survival_time']
    survival_df['E'] = (survival_df['vital_status'] == 'Dead').astype(int)
    survival_df['gender_numeric'] = (survival_df['gender'] == 'male').astype(int)

    final_features = [
        'age_at_index', 'gender_numeric', 'num_treatments',
        'chemotherapy', 'radiation', 'surgery', 'hormone_therapy'
    ]
    final_df = survival_df[['T', 'E'] + final_features + ['cancer_type', 'gender']].dropna()

    # Save
    final_df.to_json(output, orient='records', indent=2)
    print(f"\nSaved: {output}")
    print(f"Records: {len(final_df)}")
