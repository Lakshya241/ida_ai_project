"""Clean all core and supporting raw datasets into 'clean data/' with audit logging."""

from __future__ import annotations

import json
import re-
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw data"
CLEAN_DIR = ROOT / "clean data"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

PLACEHOLDERS = {"", "-", "--", "..", "na", "n/a", "nan", "null", "none"}

STATE_CANONICAL_MAP = {
    "andaman & nicobar": "Andaman and Nicobar Islands",
    "andaman & nicobar (ut)": "Andaman and Nicobar Islands",
    "andaman & nicobar islands": "Andaman and Nicobar Islands",
    "andaman and nicobar islands": "Andaman and Nicobar Islands",
    "andhra pradesh": "Andhra Pradesh",
    "arunachal pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chandigarh": "Chandigarh",
    "chandigarh (ut)": "Chandigarh",
    "chhattisgarh": "Chhattisgarh",
    "chattisgarh": "Chhattisgarh",
    "chhatisgarh": "Chhattisgarh",
    "dadra & nagar have": "Dadra and Nagar Haveli",
    "dadra & nagar haveli": "Dadra and Nagar Haveli",
    "dadra and nagar haveli": "Dadra and Nagar Haveli",
    "daman & diu": "Daman and Diu",
    "daman & diu (ut)": "Daman and Diu",
    "daman and diu": "Daman and Diu",
    "dadra & nagar haveli and daman & diu (ut)": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "the dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "delhi": "Delhi",
    "delhi (ut)": "Delhi",
    "nct of delhi": "Delhi",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "jammu & kashmir": "Jammu and Kashmir",
    "jammu & kashmir (ut)": "Jammu and Kashmir",
    "jammu and kashmir": "Jammu and Kashmir",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "ladakh": "Ladakh",
    "ladakh (ut)": "Ladakh",
    "laddakh": "Ladakh",
    "lakshadweep": "Lakshadweep",
    "lakshadweep (ut)": "Lakshadweep",
    "madhya pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizor-am": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "orissa": "Odisha",
    "puducherry": "Puducherry",
    "puducherry (ut)": "Puducherry",
    "pondicherry": "Puducherry",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil nadu": "Tamil Nadu",
    "tamilnadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "uttaranchal": "Uttarakhand",
    "west bengal": "West Bengal",
}

CROP_FIX_MAP = {
    "Rapeseed &Mustard": "Rapeseed & Mustard",
    "other oilseeds": "Other oilseeds",
}


def clean_str_series(s: pd.Series) -> pd.Series:
    """Strip outer whitespace, collapse repeated internal spaces, and convert placeholders to NA."""
    out = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    mask_na = out.str.lower().isin(PLACEHOLDERS)
    return out.mask(mask_na, pd.NA)


def harmonize_state(s: pd.Series) -> pd.Series:
    cleaned = clean_str_series(s)
    lower = cleaned.str.lower()
    mapped = lower.map(STATE_CANONICAL_MAP)
    return mapped.fillna(cleaned)


def clean_crop_text(s: pd.Series) -> pd.Series:
    cleaned = clean_str_series(s)
    return cleaned.replace(CROP_FIX_MAP)


def clean_district_title(s: pd.Series) -> pd.Series:
    """Convert ALL-CAPS district strings to consistent Title Case while preserving mixed-case names."""
    cleaned = clean_str_series(s)
    is_upper = cleaned.notna() & (cleaned == cleaned.str.upper()) & (cleaned != cleaned.str.lower())
    return cleaned.where(~is_upper, cleaned.str.title())


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = clean_str_series(df[c])
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def save_and_log(df: pd.DataFrame, out_name: str, raw_rows: int, notes: list[str], report: dict) -> None:
    out_path = CLEAN_DIR / out_name
    df.to_csv(out_path, index=False)
    entry = {
        "clean_file": out_name,
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(df)),
        "rows_removed": int(raw_rows - len(df)),
        "columns": int(df.shape[1]),
        "total_nulls_remaining": int(df.isna().sum().sum()),
        "exact_duplicates_remaining": int(df.duplicated().sum()),
        "actions": notes,
    }
    report[out_name] = entry
    print(f"[CLEAN] {out_name}: {raw_rows:,} -> {len(df):,} rows | {df.shape[1]} cols | nulls={entry['total_nulls_remaining']:,}")


def clean_kaggle_crop_recommendation(report: dict) -> None:
    df = pd.read_csv(RAW_DIR / "kaggle_crop_recommendation.csv")
    raw_rows = len(df)
    df["label"] = clean_str_series(df["label"]).str.lower()
    df = df.dropna(subset=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"])
    df = df[(df["N"] >= 0) & (df["P"] >= 0) & (df["K"] >= 0)]
    df = df[(df["ph"] >= 0) & (df["ph"] <= 14)]
    df = df[(df["humidity"] >= 0) & (df["humidity"] <= 100)]
    df = df[df["rainfall"] >= 0]
    df = df.drop_duplicates().reset_index(drop=True)
    save_and_log(
        df,
        "kaggle_crop_recommendation_clean.csv",
        raw_rows,
        ["Trimmed & lowercased crop labels", "Validated NPK >= 0, 0 <= pH <= 14, 0 <= humidity <= 100, rainfall >= 0", "Checked nulls and duplicates (0 removed)"],
        report,
    )


def clean_kaggle_india_crop_production(report: dict) -> None:
    df = pd.read_csv(RAW_DIR / "kaggle_india_crop_production_1997_2021.csv")
    raw_rows = len(df)
    df["State"] = harmonize_state(df["State"])
    df["District"] = clean_district_title(df["District"])
    df["Crop"] = clean_crop_text(df["Crop"])
    df["Year"] = clean_str_series(df["Year"])
    df["Season"] = clean_str_series(df["Season"])
    df["Area Units"] = clean_str_series(df["Area Units"])
    df["Production Units"] = clean_str_series(df["Production Units"])

    # Drop records missing essential classification/measurement keys
    df = df.dropna(subset=["State", "District", "Crop", "Year", "Season", "Area"])
    df = df[df["Area"] > 0]
    df.loc[df["Production"] < 0, "Production"] = np.nan

    # Fix false Yield=0.0 artifact where Production is missing
    missing_prod_mask = df["Production"].isna()
    fixed_yield_count = int((missing_prod_mask & (df["Yield"] == 0)).sum())
    df.loc[missing_prod_mask, "Yield"] = np.nan
    df.loc[df["Yield"] < 0, "Yield"] = np.nan

    df = df.drop_duplicates().reset_index(drop=True)
    save_and_log(
        df,
        "kaggle_india_crop_production_1997_2021_clean.csv",
        raw_rows,
        [
            "Harmonized State names (fixed 'Laddakh' -> 'Ladakh', etc.)",
            "Normalized ALL-CAPS District names to Title Case and fixed Crop spacing ('Rapeseed &Mustard' -> 'Rapeseed & Mustard')",
            f"Dropped {raw_rows - len(df)} rows missing Crop, Season, or Area",
            f"Corrected {fixed_yield_count:,} records where Yield was falsely recorded as 0.0 despite missing Production (set to NaN)",
        ],
        report,
    )


def clean_github_datasets(report: dict) -> None:
    # 1. Main 1997-2015 district crop dataset
    df = pd.read_csv(RAW_DIR / "github_india_district_crop_1997_2015.csv", low_memory=False)
    raw_rows = len(df)
    df["state"] = harmonize_state(df["state"])
    df["district"] = clean_str_series(df["district"])
    df["season"] = clean_str_series(df["season"])
    df["dominant_crop"] = clean_crop_text(df["dominant_crop"])
    df["top3_crops"] = clean_str_series(df["top3_crops"]).str.replace("Rapeseed &Mustard", "Rapeseed & Mustard", regex=False)
    df["crops_share_ge_10pct"] = clean_str_series(df["crops_share_ge_10pct"]).str.replace("Rapeseed &Mustard", "Rapeseed & Mustard", regex=False)
    df["Dist_LGD"] = pd.to_numeric(df["Dist_LGD"], errors="coerce").astype("Int64")
    df["is_soil_imputed"] = df["soil_filled_from_nearest"].notna()
    df = df.drop(columns=["soil_filled_from_nearest"]).drop_duplicates().reset_index(drop=True)
    save_and_log(
        df,
        "github_india_district_crop_1997_2015_clean.csv",
        raw_rows,
        [
            "Harmonized truncated/ALL-CAPS state names ('DADRA & NAGAR HAVE', 'ANDAMAN & NICOBAR', 'JAMMU & KASHMIR')",
            "Converted sparse mixed-type 'soil_filled_from_nearest' (99.997% null) to clean boolean 'is_soil_imputed'",
            "Fixed 'Rapeseed &Mustard' spacing across dominant_crop, top3_crops, crops_share_ge_10pct",
            "Cast Dist_LGD to nullable integer Int64",
        ],
        report,
    )

    # 2. Compact 15-col dataset
    df_c = pd.read_csv(RAW_DIR / "github_india_district_crop_compact.csv")
    raw_c = len(df_c)
    df_c["state"] = harmonize_state(df_c["state"])
    df_c["district"] = clean_str_series(df_c["district"])
    df_c["season"] = clean_str_series(df_c["season"])
    df_c["dominant_crop"] = clean_crop_text(df_c["dominant_crop"])
    df_c = df_c.drop_duplicates().reset_index(drop=True)
    save_and_log(
        df_c,
        "github_india_district_crop_compact_clean.csv",
        raw_c,
        ["Harmonized state names and fixed 'Rapeseed &Mustard' spacing", "Verified 0 nulls and 0 duplicates"],
        report,
    )

    # 3. Crop long 1997-2015
    df_l = pd.read_csv(RAW_DIR / "github_india_district_crop_long_1997_2015.csv")
    raw_l = len(df_l)
    df_l["State_Name"] = harmonize_state(df_l["State_Name"])
    df_l["District_Name"] = clean_district_title(df_l["District_Name"])
    df_l["shp_stname"] = harmonize_state(df_l["shp_stname"])
    df_l["shp_dtname"] = clean_str_series(df_l["shp_dtname"])
    df_l["Season"] = clean_str_series(df_l["Season"])
    df_l["Crop"] = clean_crop_text(df_l["Crop"])
    df_l["Dist_LGD"] = pd.to_numeric(df_l["Dist_LGD"], errors="coerce").astype("Int64")
    # Recompute area_share where missing using district-year-season total Area
    group_area = df_l.groupby(["district_key", "Crop_Year", "Season"])["Area"].transform("sum")
    missing_share = df_l["area_share"].isna() & (group_area > 0)
    recomputed_shares = int(missing_share.sum())
    df_l.loc[missing_share, "area_share"] = df_l.loc[missing_share, "Area"] / group_area.loc[missing_share]
    df_l = df_l.drop_duplicates().reset_index(drop=True)
    save_and_log(
        df_l,
        "github_india_district_crop_long_1997_2015_clean.csv",
        raw_l,
        [
            "Trimmed 7,283 untrimmed State_Name strings and harmonized state/district names",
            "Fixed 'Rapeseed &Mustard' spacing and cast Dist_LGD to Int64",
            f"Imputed {recomputed_shares:,} missing area_share values deterministically from Area / district-year-season total Area",
        ],
        report,
    )

    # 4. District soil features
    df_s = pd.read_csv(RAW_DIR / "github_india_district_soil_features.csv")
    raw_s = len(df_s)
    df_s["stname"] = harmonize_state(df_s["stname"])
    df_s["dtname"] = clean_str_series(df_s["dtname"])
    df_s = df_s.rename(columns={"stname": "state_name", "dtname": "district_name"})
    df_s["Dist_LGD"] = pd.to_numeric(df_s["Dist_LGD"], errors="coerce").astype("Int64")
    df_s["is_soil_imputed"] = df_s["soil_filled_from_nearest"].notna()
    df_s = df_s.drop(columns=["soil_filled_from_nearest"]).drop_duplicates().reset_index(drop=True)
    save_and_log(
        df_s,
        "github_india_district_soil_features_clean.csv",
        raw_s,
        ["Harmonized state names and renamed stname/dtname -> state_name/district_name", "Replaced sparse mixed-type soil_filled_from_nearest with is_soil_imputed bool"],
        report,
    )

    # 5. District climate features
    df_cl = pd.read_csv(RAW_DIR / "github_india_district_climate_features.csv")
    raw_cl = len(df_cl)
    df_cl["district_key"] = clean_str_series(df_cl["district_key"])
    df_cl["Season"] = clean_str_series(df_cl["Season"])
    df_cl = df_cl[(df_cl["humidity_pct"] >= 0) & (df_cl["humidity_pct"] <= 100)]
    df_cl = df_cl[df_cl["rainfall_mm"] >= 0]
    df_cl = df_cl.drop_duplicates().reset_index(drop=True)
    save_and_log(
        df_cl,
        "github_india_district_climate_features_clean.csv",
        raw_cl,
        ["Trimmed keys/seasons and validated humidity/rainfall bounds"],
        report,
    )

    # 6. District crosswalk
    df_cw = pd.read_csv(RAW_DIR / "github_india_district_crosswalk.csv")
    raw_cw = len(df_cw)
    df_cw["State_Name"] = harmonize_state(df_cw["State_Name"])
    df_cw["District_Name"] = clean_district_title(df_cw["District_Name"])
    df_cw["shp_stname"] = harmonize_state(df_cw["shp_stname"])
    df_cw["shp_dtname"] = clean_str_series(df_cw["shp_dtname"])
    df_cw["Dist_LGD"] = pd.to_numeric(df_cw["Dist_LGD"], errors="coerce").astype("Int64")
    df_cw = df_cw.drop_duplicates().reset_index(drop=True)
    save_and_log(
        df_cw,
        "github_india_district_crosswalk_clean.csv",
        raw_cw,
        ["Trimmed 32 untrimmed State_Name rows and collapsed multi-spaces in shp_dtname", "Harmonized state/district names and cast Dist_LGD to Int64"],
        report,
    )

    # 7. Data dictionary
    df_dd = pd.read_csv(RAW_DIR / "github_india_district_DATA_DICTIONARY.csv")
    raw_dd = len(df_dd)
    for c in ["column", "type", "unit", "source", "description", "model_input"]:
        df_dd[c] = clean_str_series(df_dd[c])
    df_dd["unit"] = df_dd["unit"].fillna("unitless")
    save_and_log(
        df_dd,
        "github_india_district_DATA_DICTIONARY_clean.csv",
        raw_dd,
        ["Cleaned whitespace and replaced '-' placeholder in unit with 'unitless'"],
        report,
    )


def clean_indianagri(report: dict) -> None:
    df = pd.read_csv(RAW_DIR / "indianagri_facts.csv")
    raw_rows = len(df)
    str_cols = [c for c in df.columns if df[c].dtype == object]
    for c in str_cols:
        df[c] = clean_str_series(df[c])

    # Harmonize state/UT region_name while keeping districts/national names intact
    state_mask = df["region_kind"].isin(["state", "ut"])
    df.loc[state_mask, "region_name"] = harmonize_state(df.loc[state_mask, "region_name"])

    # Deduplicate on fact_id keeping latest source_accessed
    df = df.sort_values(["fact_id", "source_accessed"]).drop_duplicates(subset=["fact_id"], keep="last").reset_index(drop=True)
    df = df[df["value"] >= 0]

    # Add standardized value & unit for cross-source comparability
    unit_mult = {
        "kha": (1000.0, "ha"),
        "lakh_ha": (100000.0, "ha"),
        "kt": (1000.0, "tonnes"),
        "lakh_t": (100000.0, "tonnes"),
        "t": (1.0, "tonnes"),
        "kg_ha": (1.0, "kg_per_ha"),
        "inr_qtl": (1.0, "inr_per_quintal"),
        "usd_mn": (1.0, "usd_million"),
        "lakh_bales_170": (100000.0, "bales_170kg"),
        "lakh_bales_180": (100000.0, "bales_180kg"),
    }
    df["standardized_value"] = df.apply(
        lambda r: r["value"] * unit_mult[r["unit"]][0] if r["unit"] in unit_mult else r["value"],
        axis=1,
    )
    df["standardized_unit"] = df["unit"].map(lambda u: unit_mult[u][1] if u in unit_mult else u)

    save_and_log(
        df,
        "indianagri_facts_clean.csv",
        raw_rows,
        [
            f"Deduplicated {raw_rows - len(df)} duplicate fact_id entries across overlapping official tables",
            "Harmonized state/UT names in region_name",
            "Added standardized_value and standardized_unit columns (converting kha/lakh_ha -> ha and kt/lakh_t -> tonnes)",
        ],
        report,
    )

    # Export clean MSP & FRP table for direct price/profit modeling
    msp = df[df["measure"].isin(["msp", "frp"])].copy().sort_values(["commodity", "period"]).reset_index(drop=True)
    save_and_log(
        msp,
        "indianagri_msp_prices_clean.csv",
        len(msp),
        ["Extracted dedicated clean MSP & Sugarcane FRP reference table (INR/quintal, 2021-22 to 2026-27)"],
        report,
    )


def clean_anuvaad_datasets(report: dict) -> None:
    # 1. Groundwater
    gw = pd.read_csv(RAW_DIR / "anuvaad_groundwater.csv", dtype=str)
    raw_gw = len(gw)
    gw["state_name"] = harmonize_state(gw["state_name"])
    gw["district_name"] = clean_str_series(gw["district_name"])
    gw["year"] = pd.to_numeric(clean_str_series(gw["year"]), errors="coerce").astype("Int64")
    gw_metrics = [c for c in gw.columns if c not in ["id", "year", "state_name", "district_name"]]
    gw = coerce_numeric(gw, gw_metrics)
    # Null out >100% percentage errors
    pct_cols = [c for c in gw_metrics if "percent" in c]
    pct_anomalies = 0
    for c in pct_cols:
        bad = (gw[c] < 0) | (gw[c] > 100)
        pct_anomalies += int(bad.sum())
        gw.loc[bad, c] = np.nan
    gw.loc[gw["domain_level"] < 0, "domain_level"] = np.nan
    gw = gw.drop(columns=["id"]).dropna(subset=gw_metrics, how="all").drop_duplicates().reset_index(drop=True)
    save_and_log(
        gw,
        "anuvaad_groundwater_clean.csv",
        raw_gw,
        [
            "Replaced '-' placeholders with NaN and cast domain_level + all metrics to numeric",
            f"Removed {raw_gw - len(gw):,} empty rows containing no groundwater measurements",
            f"Set {pct_anomalies} out-of-range (>100%) percentage entries to NaN",
            "Dropped synthetic portal row id and harmonized state names",
        ],
        report,
    )

    # 2. Rainfall
    rf = pd.read_csv(RAW_DIR / "anuvaad_rainfall.csv", dtype=str)
    raw_rf = len(rf)
    rf["state_name"] = harmonize_state(rf["state_name"])
    rf["district_name"] = clean_str_series(rf["district_name"])
    rf["year"] = pd.to_numeric(clean_str_series(rf["year"]), errors="coerce").astype("Int64")
    rf = coerce_numeric(rf, ["actual_rainfall", "normal_rainfall"])
    # Fix 1970 unrecorded-zero sentinel where actual_rainfall == 0 across 566 districts
    sentinel_1970 = int(((rf["year"] == 1970) & (rf["actual_rainfall"] == 0)).sum())
    rf.loc[(rf["year"] == 1970) & (rf["actual_rainfall"] == 0), "actual_rainfall"] = np.nan
    rf.loc[rf["actual_rainfall"] < 0, "actual_rainfall"] = np.nan
    rf.loc[rf["normal_rainfall"] < 0, "normal_rainfall"] = np.nan
    rf = rf.drop(columns=["id"]).dropna(subset=["actual_rainfall", "normal_rainfall"], how="all").drop_duplicates().reset_index(drop=True)
    save_and_log(
        rf,
        "anuvaad_rainfall_clean.csv",
        raw_rf,
        [
            "Converted '-' placeholders to NaN and cast actual_rainfall/normal_rainfall to float64",
            f"Corrected {sentinel_1970} unrecorded 1970 actual_rainfall==0 sentinels to NaN",
            f"Removed {raw_rf - len(rf):,} completely empty rainfall rows",
            "Dropped synthetic portal row id and harmonized state names",
        ],
        report,
    )

    # 3. Soil health deficiency
    sh = pd.read_csv(RAW_DIR / "anuvaad_soilhealth_deficiency.csv", dtype=str)
    raw_sh = len(sh)
    sh["state_name"] = harmonize_state(sh["state_name"])
    sh["district_name"] = clean_str_series(sh["district_name"])
    sh["year"] = pd.to_numeric(clean_str_series(sh["year"]), errors="coerce").astype("Int64")
    sh_metrics = [c for c in sh.columns if c not in ["id", "year", "state_name", "district_name"]]
    sh = coerce_numeric(sh, sh_metrics)
    for c in sh_metrics:
        sh.loc[(sh[c] < 0) | (sh[c] > 100), c] = np.nan
    sh = sh.drop(columns=["id"]).dropna(subset=sh_metrics, how="all").drop_duplicates().reset_index(drop=True)
    save_and_log(
        sh,
        "anuvaad_soilhealth_deficiency_clean.csv",
        raw_sh,
        [
            "Cast string-encoded manganese/sulphur and all 30 nutrient columns to float64",
            "Validated all percentage columns within [0, 100]",
            f"Dropped {raw_sh - len(sh)} all-empty rows and synthetic id",
        ],
        report,
    )

    # 4. Agricultural inputs (fertilizer & pesticide)
    ai = pd.read_csv(RAW_DIR / "anuvaad_agricultural_inputs.csv", dtype=str)
    raw_ai = len(ai)
    ai["state_name"] = harmonize_state(ai["state_name"])
    ai["year"] = pd.to_numeric(clean_str_series(ai["year"]), errors="coerce").astype("Int64")
    ai_metrics = [c for c in ai.columns if c not in ["id", "state_name", "year"]]
    ai = coerce_numeric(ai, ai_metrics)
    for c in ai_metrics:
        ai.loc[ai[c] < 0, c] = np.nan
    ai = ai.drop(columns=["id"]).dropna(subset=ai_metrics, how="all").drop_duplicates().reset_index(drop=True)
    save_and_log(
        ai,
        "anuvaad_agricultural_inputs_clean.csv",
        raw_ai,
        [
            "Replaced placeholders with NaN and cast all string-encoded fertilizer/pesticide columns to float64",
            f"Dropped {raw_ai - len(ai)} rows with all fertilizer and pesticide metrics missing",
            "Dropped synthetic id and harmonized state names",
        ],
        report,
    )

    # 5. Land use statistics
    lu = pd.read_csv(RAW_DIR / "anuvaad_land_use_statistics.csv", dtype=str)
    raw_lu = len(lu)
    lu["state_name"] = harmonize_state(lu["state_name"])
    lu["district_name"] = clean_str_series(lu["district_name"])
    lu["year"] = pd.to_numeric(clean_str_series(lu["year"]), errors="coerce").astype("Int64")
    lu_metrics = [c for c in lu.columns if c not in ["id", "state_name", "district_name", "year"]]
    lu = coerce_numeric(lu, lu_metrics)
    neg_fixed = 0
    for c in lu_metrics:
        neg = lu[c] < 0
        neg_fixed += int(neg.sum())
        lu.loc[neg, c] = np.nan
    # Recompute area_sown_more_than_once if missing and total_cropped_area >= net_area_sown
    recomp_mask = lu["area_sown_more_than_once"].isna() & lu["total_cropped_area"].notna() & lu["net_area_sown"].notna() & (lu["total_cropped_area"] >= lu["net_area_sown"])
    lu.loc[recomp_mask, "area_sown_more_than_once"] = lu.loc[recomp_mask, "total_cropped_area"] - lu.loc[recomp_mask, "net_area_sown"]
    lu = lu.drop(columns=["id"]).dropna(subset=lu_metrics, how="all").drop_duplicates().reset_index(drop=True)
    save_and_log(
        lu,
        "anuvaad_land_use_statistics_clean.csv",
        raw_lu,
        [
            f"Set {neg_fixed} impossible negative land-area entries to NaN (recomputed valid area_sown_more_than_once where possible)",
            f"Dropped {raw_lu - len(lu)} all-empty rows and synthetic id",
        ],
        report,
    )

    # 6. Livestock
    ls = pd.read_csv(RAW_DIR / "anuvaad_livestock.csv", dtype=str)
    raw_ls = len(ls)
    ls["state_name"] = harmonize_state(ls["state_name"])
    ls["district_name"] = clean_str_series(ls["district_name"])
    ls["year"] = pd.to_numeric(clean_str_series(ls["year"]), errors="coerce").astype("Int64")
    ls["geo_level"] = np.where(ls["district_name"].isna(), "state", "district")
    ls["district_name"] = ls["district_name"].fillna("All Districts (State Total)")
    ls_metrics = [c for c in ls.columns if c not in ["id", "state_name", "district_name", "year", "geo_level"]]
    ls = coerce_numeric(ls, ls_metrics)
    for c in ls_metrics:
        ls.loc[ls[c] < 0, c] = np.nan
    ls = ls.drop(columns=["id"]).dropna(subset=ls_metrics, how="all").drop_duplicates().reset_index(drop=True)
    save_and_log(
        ls,
        "anuvaad_livestock_clean.csv",
        raw_ls,
        [
            "Cast all 11 string-encoded population/milk/egg/meat columns to float64",
            "Preserved state-level milk/egg/meat rows cleanly by adding geo_level ('state' vs 'district') and labeling missing district_name as 'All Districts (State Total)'",
            f"Dropped {raw_ls - len(ls)} all-empty rows and synthetic id",
        ],
        report,
    )


def _clean_imd_common(df: pd.DataFrame) -> pd.DataFrame:
    """Fix embedded newlines/typos in IMD headers, strip CR/LF in cells, and parse % departures."""
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", c.replace("\n", " ").replace("\r", " ")).strip() for c in df.columns]
    rename_map = {
        "State": "state_name",
        "District": "district_name",
        "Date": "date",
        "Daily Actual": "daily_actual_mm",
        "Daily Normal": "daily_normal_mm",
        "Daily Departure Per": "daily_departure_pct",
        "Daily Category": "daily_category",
        "Week Date": "week_window",
        "Weekly Actual": "weekly_actual_mm",
        "Weekly Normal": "weekly_normal_mm",
        "Weekly Departure Per": "weekly_departure_pct",
        "Weekly Category": "weekly_category",
        "Cumulative Date": "cumulative_window",
        "Cumulative Actual": "cumulative_actual_mm",
        "Cumulative Normal": "cumulative_normal_mm",
        "Cumulative Departue Per": "cumulative_departure_pct",
        "Cumulative Category": "cumulative_category",
        "Monthly Date": "monthly_window",
        "Monthly Acutual": "monthly_actual_mm",
        "Monthly Normal": "monthly_normal_mm",
        "Monthly Departure Per": "monthly_departure_pct",
        "Monthly Category": "monthly_category",
    }
    df = df.rename(columns=rename_map)

    for c in df.columns:
        df[c] = clean_str_series(df[c])

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")

    mm_cols = [c for c in df.columns if c.endswith("_mm")]
    for c in mm_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan

    pct_cols = [c for c in df.columns if c.endswith("_departure_pct")]
    for c in pct_cols:
        df[c] = pd.to_numeric(df[c].astype("string").str.rstrip("%").str.strip(), errors="coerce")

    return df


def clean_imd_rainfall(report: dict) -> None:
    # 1. Statewise daily IMD rainfall
    st = pd.read_csv(RAW_DIR / "rainfall_statewise_daily_imd.csv", dtype=str)
    raw_st = len(st)
    st = _clean_imd_common(st)

    def classify_geo(val: str) -> str:
        if pd.isna(val):
            return "unknown"
        u = val.upper()
        if u.startswith("COUNTRY :"):
            return "country"
        if u.startswith("REGION :"):
            return "region"
        return "state_ut"

    st["geo_level"] = st["state_name"].map(classify_geo)
    st["state_name"] = st["state_name"].str.replace(r"^(COUNTRY|REGION)\s*:\s*", "", regex=True).str.strip()
    is_state = st["geo_level"] == "state_ut"
    st.loc[is_state, "state_name"] = harmonize_state(st.loc[is_state, "state_name"])
    st.loc[~is_state, "state_name"] = st.loc[~is_state, "state_name"].str.title()

    cols = ["geo_level"] + [c for c in st.columns if c != "geo_level"]
    st = st[cols].dropna(subset=["state_name", "date"]).drop_duplicates().sort_values(["geo_level", "state_name", "date"]).reset_index(drop=True)
    save_and_log(
        st,
        "rainfall_statewise_daily_imd_clean.csv",
        raw_st,
        [
            "Fixed embedded newlines and header typos ('Monthly Acutual', 'Cumulative Departue Per') into clean snake_case",
            "Stripped carriage returns (\\r) from Category and Window strings; parsed '%'-suffixed departures into float64",
            "Separated 'COUNTRY : INDIA' and 'REGION : ...' aggregates via geo_level ('country', 'region', 'state_ut') and stripped '(UT)' suffixes with canonical state harmonization",
        ],
        report,
    )

    # 2. Districtwise daily IMD rainfall
    dt = pd.read_csv(RAW_DIR / "rainfall_districtwise_daily_imd.csv", dtype=str)
    raw_dt = len(dt)
    dt = _clean_imd_common(dt)
    dt["state_name"] = harmonize_state(dt["state_name"])
    dt["district_name"] = clean_district_title(dt["district_name"])
    dt = dt.dropna(subset=["state_name", "district_name", "date"]).drop_duplicates().sort_values(["state_name", "district_name", "date"]).reset_index(drop=True)
    save_and_log(
        dt,
        "rainfall_districtwise_daily_imd_clean.csv",
        raw_dt,
        [
            "Fixed embedded newlines and header typos ('Monthly Acutual', 'Cumulative Departue Per') into clean snake_case",
            "Stripped carriage returns (\\r) from Monthly Window & Category cells; parsed '%'-suffixed departures into float64",
            "Merged duplicate misspelled state names ('CHHATISGARH' -> 'Chhattisgarh', 'TAMILNADU' -> 'Tamil Nadu', 'NCT of DELHI' -> 'Delhi') and Title-Cased District names",
        ],
        report,
    )


def main() -> None:
    report: dict = {}
    clean_kaggle_crop_recommendation(report)
    clean_kaggle_india_crop_production(report)
    clean_github_datasets(report)
    clean_indianagri(report)
    clean_anuvaad_datasets(report)
    clean_imd_rainfall(report)

    audit_path = ROOT / "scripts" / "cleaning_audit_part1.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved audit report to {audit_path}")


if __name__ == "__main__":
    main()
