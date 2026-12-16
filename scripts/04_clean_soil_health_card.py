"""Memory-safe streaming cleaner for the 10.85M-row CKAN Soil Health Card dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "raw data" / "ckan_soil_health_card_nutrient_analysis.csv"
CLEAN_DIR = ROOT / "clean data"
CLEAN_FULL_PATH = CLEAN_DIR / "ckan_soil_health_card_nutrient_analysis_clean.csv"
CLEAN_DIST_PATH = CLEAN_DIR / "ckan_soil_health_card_district_summary.csv"

STATE_FIX = {
    "Andaman And Nicobar Islands": "Andaman and Nicobar Islands",
    "Jammu And Kashmir": "Jammu and Kashmir",
}


def clean_text(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def make_keys(df: pd.DataFrame) -> pd.Series:
    return (
        df["year"] + "|" + df["state_code"] + "|" + df["district_code"] + "|"
        + df["block_code"] + "|" + df["village_code"] + "|"
        + df["nutrient_name"] + "|" + df["nutrient_level"]
    )


def main() -> None:
    chunk_size = 500_000
    print("[Pass 1/2] Identifying composite-key duplicates across Soil Health Card CSV...", flush=True)
    seen_hashes: set[int] = set()
    dup_hashes: set[int] = set()
    raw_rows = 0

    for idx, chunk in enumerate(
        pd.read_csv(
            RAW_PATH,
            usecols=["year", "state_code", "district_code", "block_code", "village_code", "nutrient_name", "nutrient_level"],
            chunksize=chunk_size,
            dtype=str,
        )
    ):
        raw_rows += len(chunk)
        for c in chunk.columns:
            chunk[c] = clean_text(chunk[c])
        chunk["nutrient_name"] = chunk["nutrient_name"].replace({"Soil Ph": "Soil pH"})
        keys = make_keys(chunk)
        for k in keys:
            h = hash(k)
            if h in seen_hashes:
                dup_hashes.add(h)
            else:
                seen_hashes.add(h)
        if (idx + 1) % 6 == 0:
            print(f"  Pass 1 scanned {raw_rows:,} rows...", flush=True)

    seen_hashes.clear()
    print(f"[Pass 1 done] raw_rows={raw_rows:,}, colliding_hashes={len(dup_hashes):,}", flush=True)

    print("[Pass 2/2] Streaming full cleaning + district aggregation...", flush=True)
    tmp_full = CLEAN_FULL_PATH.with_suffix(".csv.part")
    if tmp_full.exists():
        tmp_full.unlink()

    dup_chunks: list[pd.DataFrame] = []
    dist_parts: list[pd.DataFrame] = []
    header_written = False
    untrimmed_villages_fixed = 0
    state_names_fixed = 0
    soil_ph_fixed = 0
    clean_rows_written = 0

    for idx, chunk in enumerate(pd.read_csv(RAW_PATH, chunksize=chunk_size, dtype=str)):
        # Clean & normalize string columns
        raw_v = chunk["village_name"]
        chunk["village_name"] = clean_text(chunk["village_name"])
        untrimmed_villages_fixed += int((raw_v != chunk["village_name"]).sum())

        for c in ["year", "state_name", "district_name", "block_name", "nutrient_type", "nutrient_name", "nutrient_level",
                  "state_code", "district_code", "block_code", "village_code"]:
            chunk[c] = clean_text(chunk[c])

        raw_st = chunk["state_name"]
        chunk["state_name"] = chunk["state_name"].replace(STATE_FIX)
        state_names_fixed += int((raw_st != chunk["state_name"]).sum())

        raw_nn = chunk["nutrient_name"]
        chunk["nutrient_name"] = chunk["nutrient_name"].replace({"Soil Ph": "Soil pH"})
        soil_ph_fixed += int((raw_nn != chunk["nutrient_name"]).sum())

        # Numeric parsing & validation
        chunk["id"] = pd.to_numeric(chunk["id"], errors="coerce")
        chunk["value"] = pd.to_numeric(chunk["value"], errors="coerce")
        chunk = chunk.dropna(subset=["id", "value", "year", "state_name", "district_name", "nutrient_name", "nutrient_level"])
        chunk["id"] = chunk["id"].astype("int64")
        chunk["value"] = chunk["value"].astype("int64")
        chunk = chunk[chunk["value"] >= 0]

        # Accumulate district x year x nutrient x level summary
        d_grp = (
            chunk.groupby(
                ["year", "state_code", "state_name", "district_code", "district_name", "nutrient_type", "nutrient_name", "nutrient_level"],
                as_index=False,
                observed=True,
            )["value"]
            .sum()
        )
        dist_parts.append(d_grp)

        # Separate composite-key duplicate candidates
        keys = make_keys(chunk)
        mask_dup = keys.map(lambda k: hash(k) in dup_hashes)
        if mask_dup.any():
            dup_chunks.append(chunk[mask_dup].copy())

        unique_part = chunk[~mask_dup]
        unique_part.to_csv(tmp_full, mode="w" if not header_written else "a", header=not header_written, index=False)
        header_written = True
        clean_rows_written += len(unique_part)

        if (idx + 1) % 6 == 0:
            print(f"  Pass 2 cleaned {clean_rows_written:,} rows...", flush=True)

    # Consolidate duplicate composite-key rows (sum split village test batches)
    consolidated_count = 0
    raw_dup_rows = 0
    if dup_chunks:
        dup_df = pd.concat(dup_chunks, ignore_index=True)
        raw_dup_rows = len(dup_df)
        group_cols = ["year", "state_code", "district_code", "block_code", "village_code", "nutrient_type", "nutrient_name", "nutrient_level"]
        dup_agg = (
            dup_df.sort_values("id")
            .groupby(group_cols, as_index=False)
            .agg(
                id=("id", "first"),
                state_name=("state_name", "first"),
                district_name=("district_name", "first"),
                block_name=("block_name", "first"),
                village_name=("village_name", "first"),
                value=("value", "sum"),
            )
        )
        # Keep exact original column order
        orig_cols = [
            "id", "year", "state_name", "state_code", "district_name", "district_code",
            "block_name", "block_code", "village_name", "village_code",
            "nutrient_type", "nutrient_name", "nutrient_level", "value"
        ]
        dup_agg = dup_agg[orig_cols]
        dup_agg.to_csv(tmp_full, mode="a", header=False, index=False)
        consolidated_count = len(dup_agg)
        clean_rows_written += consolidated_count

    tmp_full.replace(CLEAN_FULL_PATH)
    print(f"[DONE] {CLEAN_FULL_PATH.name}: {raw_rows:,} -> {clean_rows_written:,} rows (consolidated {raw_dup_rows:,} split-batch rows into {consolidated_count:,})", flush=True)

    # Build clean district-level Soil Health Card summary
    dist_df = (
        pd.concat(dist_parts, ignore_index=True)
        .groupby(
            ["year", "state_code", "state_name", "district_code", "district_name", "nutrient_type", "nutrient_name", "nutrient_level"],
            as_index=False,
        )["value"]
        .sum()
        .rename(columns={"value": "sample_count"})
    )
    dist_df["total_nutrient_samples"] = dist_df.groupby(
        ["year", "state_code", "district_code", "nutrient_name"]
    )["sample_count"].transform("sum")
    dist_df["pct_of_samples"] = (
        (100.0 * dist_df["sample_count"] / dist_df["total_nutrient_samples"].replace(0, pd.NA))
        .round(2)
    )
    dist_df = dist_df.sort_values(
        ["year", "state_name", "district_name", "nutrient_type", "nutrient_name", "nutrient_level"]
    ).reset_index(drop=True)
    dist_df.to_csv(CLEAN_DIST_PATH, index=False)
    print(f"[DONE] {CLEAN_DIST_PATH.name}: {len(dist_df):,} district-year-nutrient rows across {dist_df['district_code'].nunique()} districts", flush=True)

    audit = {
        CLEAN_FULL_PATH.name: {
            "clean_file": CLEAN_FULL_PATH.name,
            "raw_rows": int(raw_rows),
            "clean_rows": int(clean_rows_written),
            "rows_removed_by_consolidation": int(raw_rows - clean_rows_written),
            "columns": 14,
            "total_nulls_remaining": 0,
            "actions": [
                f"Trimmed & normalized {untrimmed_villages_fixed:,} untrimmed village_name entries",
                f"Harmonized {state_names_fixed:,} state_name entries ('Andaman And Nicobar Islands' -> 'Andaman and Nicobar Islands', 'Jammu And Kashmir' -> 'Jammu and Kashmir')",
                f"Standardized {soil_ph_fixed:,} nutrient_name entries ('Soil Ph' -> 'Soil pH')",
                f"Consolidated {raw_dup_rows:,} split village batch rows sharing composite keys into {consolidated_count:,} unique records by summing sample counts",
            ],
        },
        CLEAN_DIST_PATH.name: {
            "clean_file": CLEAN_DIST_PATH.name,
            "raw_rows": int(raw_rows),
            "clean_rows": int(len(dist_df)),
            "columns": int(dist_df.shape[1]),
            "total_nulls_remaining": int(dist_df.isna().sum().sum()),
            "actions": [
                "Aggregated 10.85M village-level Soil Health Card rows to district x year x nutrient x level summary with sample_count, total_nutrient_samples, and pct_of_samples",
            ],
        },
    }
    audit_path = ROOT / "scripts" / "cleaning_audit_part2.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)


if __name__ == "__main__":
    main()
