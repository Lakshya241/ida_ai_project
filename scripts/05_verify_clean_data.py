"""Independent verification suite for all cleaned files in 'clean data/'."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw data"
CLEAN_DIR = ROOT / "clean data"

BAD_STATE_TOKENS = {
    "Laddakh",
    "DADRA & NAGAR HAVE",
    "ANDAMAN & NICOBAR",
    "JAMMU & KASHMIR",
    "Jammu And Kashmir",
    "Andaman And Nicobar Islands",
    "CHHATISGARH",
    "TAMILNADU",
    "NCT of DELHI",
}
PLACEHOLDERS = {"", "-", "--", "..", "na", "n/a", "nan", "null", "none"}


def verify_standard_csv(path: Path) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = pd.read_csv(path, low_memory=False)
    dtype_warns = [str(w.message) for w in caught if issubclass(w.category, pd.errors.DtypeWarning)]

    dup_count = int(df.duplicated().sum())
    obj_cols = df.select_dtypes(include="object").columns.tolist()

    untrimmed = 0
    placeholder_hits = 0
    bad_states = []
    assert not any("\n" in c or "\r" in c for c in df.columns), f"{path.name}: newline in header"
    newline_cells = 0
    for c in obj_cols:
        s = df[c].dropna().astype(str)
        untrimmed += int((s != s.str.strip()).sum())
        newline_cells += int(s.str.contains(r"[\r\n]", regex=True).sum())
        if path.name != "github_india_district_DATA_DICTIONARY_clean.csv":
            placeholder_hits += int(s.str.strip().str.lower().isin(PLACEHOLDERS).sum())
        if any(k in c.lower() for k in ["state", "stname", "region_name"]):
            found = sorted(set(s) & BAD_STATE_TOKENS)
            if found:
                bad_states.extend(found)

    # Domain checks
    neg_issues = {}
    pct_issues = {}
    for c in df.select_dtypes(include=[np.number]).columns:
        cl = c.lower()
        if any(k in cl for k in ["area", "production", "yield", "rainfall", "_mm", "wells", "fertilizer", "pesticide", "population", "value", "sample_count", "soil_total_n", "soil_soc", "soil_cec", "soil_bulk", "soil_ph"]) or c in ["N", "P", "K"]:
            n_neg = int((df[c] < 0).sum())
            if n_neg > 0:
                neg_issues[c] = n_neg
        if "departure_pct" in cl:
            n_bad_dep = int((df[c] < -100).sum())
            if n_bad_dep > 0:
                pct_issues[c] = n_bad_dep
        elif ("percent" in cl or "pct" in cl or "deficient_in" in cl or cl == "humidity") and "coarse_frag" not in cl:
            # note: soil_clay_pct, humidity_pct, pct_of_samples, etc. must be 0..100
            n_bad_pct = int(((df[c] < 0) | (df[c] > 100)).sum())
            if n_bad_pct > 0:
                pct_issues[c] = n_bad_pct

    assert not dtype_warns, f"{path.name}: DtypeWarning {dtype_warns}"
    assert dup_count == 0, f"{path.name}: {dup_count} duplicate rows"
    assert untrimmed == 0, f"{path.name}: {untrimmed} untrimmed strings"
    assert newline_cells == 0, f"{path.name}: {newline_cells} CR/LF strings"
    assert placeholder_hits == 0, f"{path.name}: {placeholder_hits} placeholder strings"
    assert not bad_states, f"{path.name}: non-canonical state tokens {bad_states}"
    assert not neg_issues, f"{path.name}: negative values {neg_issues}"
    assert not pct_issues, f"{path.name}: invalid % values {pct_issues}"

    return {
        "file": path.name,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "size_bytes": int(path.stat().st_size),
        "nulls": int(df.isna().sum().sum()),
        "duplicates": dup_count,
        "status": "PASS",
    }


def verify_shc_stream(path: Path) -> dict:
    total = 0
    nulls = 0
    untrimmed = 0
    bad_states = set()
    soil_ph_bad = 0
    neg_vals = 0
    seen_keys = set()
    dup_keys = 0

    for chunk in pd.read_csv(path, chunksize=500_000, dtype=str):
        total += len(chunk)
        nulls += int(chunk.isna().sum().sum())
        for c in ["year", "state_name", "district_name", "block_name", "village_name", "nutrient_type", "nutrient_name", "nutrient_level"]:
            s = chunk[c].dropna()
            untrimmed += int((s != s.str.strip()).sum())
        bad_states.update(set(chunk["state_name"].unique()) & BAD_STATE_TOKENS)
        soil_ph_bad += int((chunk["nutrient_name"] == "Soil Ph").sum())
        v = pd.to_numeric(chunk["value"], errors="raise")
        neg_vals += int((v < 0).sum())

        keys = (
            chunk["year"] + "|" + chunk["state_code"] + "|" + chunk["district_code"] + "|"
            + chunk["block_code"] + "|" + chunk["village_code"] + "|"
            + chunk["nutrient_name"] + "|" + chunk["nutrient_level"]
        )
        for k in keys:
            h = hash(k)
            if h in seen_keys:
                dup_keys += 1
            else:
                seen_keys.add(h)

    assert nulls == 0, f"{path.name}: {nulls} nulls"
    assert untrimmed == 0, f"{path.name}: {untrimmed} untrimmed strings"
    assert not bad_states, f"{path.name}: bad states {bad_states}"
    assert soil_ph_bad == 0, f"{path.name}: {soil_ph_bad} 'Soil Ph' strings"
    assert neg_vals == 0, f"{path.name}: {neg_vals} negative values"
    assert dup_keys == 0, f"{path.name}: {dup_keys} duplicate composite keys"

    return {
        "file": path.name,
        "rows": int(total),
        "cols": 14,
        "size_bytes": int(path.stat().st_size),
        "nulls": int(nulls),
        "duplicates": int(dup_keys),
        "status": "PASS",
    }


def main() -> None:
    results = []
    for path in sorted(CLEAN_DIR.glob("*.csv")):
        if path.name == "ckan_soil_health_card_nutrient_analysis_clean.csv":
            res = verify_shc_stream(path)
        else:
            res = verify_standard_csv(path)
        results.append(res)
        print(f"[PASS] {res['file']}: {res['rows']:,} rows x {res['cols']} cols | {res['size_bytes']/1e6:.2f} MB | nulls={res['nulls']:,} | dups={res['duplicates']}")

    summary_path = ROOT / "scripts" / "verification_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL {len(results)} CLEAN DATASETS PASSED VERIFICATION!")


if __name__ == "__main__":
    main()
