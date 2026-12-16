"""Inspect schemas, nulls, duplicates, and anomalies across downloaded raw CSVs."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw data"

csv_files = sorted(
    p for p in RAW_DIR.glob("*.csv")
    if p.name != "ckan_soil_health_card_nutrient_analysis.csv"
)

for path in csv_files:
    print("=" * 80)
    print(f"FILE: {path.name} ({path.stat().st_size:,} bytes)")
    df = pd.read_csv(path, low_memory=False)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"Exact duplicate rows: {df.duplicated().sum():,}")

    # Check whitespace / weird placeholder strings in object columns
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        s = df[c].dropna().astype(str)
        leading_trailing = (s != s.str.strip()).sum()
        placeholders = s.str.strip().str.lower().isin(["", "-", "na", "n/a", "nan", "null", "none", "--", ".."]).sum()
        if leading_trailing or placeholders or df[c].isna().sum() > 0:
            print(f"  [OBJ] {c}: nulls={df[c].isna().sum():,}, untrimmed={leading_trailing:,}, placeholders={placeholders:,}, nunique={df[c].nunique(dropna=True):,}")
        else:
            print(f"  [OBJ] {c}: clean strings, nunique={df[c].nunique(dropna=True):,}")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        nulls = df[c].isna().sum()
        neg = (df[c] < 0).sum()
        zeros = (df[c] == 0).sum()
        print(f"  [NUM] {c} ({df[c].dtype}): nulls={nulls:,}, min={df[c].min()}, max={df[c].max()}, neg={neg:,}, zeros={zeros:,}")

    # Sample values for key categorical columns
    for c in obj_cols[:5]:
        vals = df[c].dropna().astype(str).str.strip().unique()[:8].tolist()
        print(f"  Sample {c}: {vals}")
