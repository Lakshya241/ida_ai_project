"""Clean all newly fetched free public web datasets and fuse into AgriGuide v3 feature stores.

1. Clean raw CSVs -> clean data/:
   - nasa_power_india_monthly_1997_2023_clean.csv
   - kaggle_indian_states_crop_inputs_1997_2020_clean.csv
   - github_icrisat_district_level_clean.csv (converts <0 ICRISAT sentinels to NaN)
   - anuvaad_crops_seasonal_clean.csv
   - github_crop_prediction_soil_moisture_clean.csv

2. Build expanded v3 web feature stores -> models/:
   - models/nasa_season_weather_store.csv (District-grid x Crop_Year x Season agroclimatology + anomalies)
   - models/icrisat_pre97_baseline.csv    (Strictly <=1996 leak-free historical district baselines)
   - models/state_crop_year_inputs.csv    (State x Year fertilizer/ha, pesticide/ha & annual rainfall)
   - models/anuvaad_crops_kharif_share.csv
   - Updates models/district_feature_store.csv with lat_g/lon_g, NASA moisture/solar normals, & ICRISAT baseline
"""

from __future__ import annotations

import calendar
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agriguide_v2_engine import canon_state, norm_name

ROOT = SCRIPTS_DIR.parent
RAW_DIR = ROOT / "raw data"
CLEAN_DIR = ROOT / "clean data"
MODELS_DIR = ROOT / "models"


def clean_nasa_power() -> pd.DataFrame:
    print("[1/5] Cleaning nasa_power_india_monthly_1997_2023.csv...", flush=True)
    df = pd.read_csv(RAW_DIR / "nasa_power_india_monthly_1997_2023.csv")
    df = df.drop_duplicates(subset=["lat_g", "lon_g", "year", "month"]).sort_values(["lat_g", "lon_g", "year", "month"]).reset_index(drop=True)
    days_arr = np.array([calendar.monthrange(int(y), int(m))[1] for y, m in zip(df["year"], df["month"])], dtype=float)
    df["precip_mm_month"] = (df["PRECTOTCORR"].astype(float) * days_arr).round(2)
    # Impute rare GWETROOT gaps with grid-month climatology
    df["GWETROOT"] = df["GWETROOT"].fillna(df.groupby(["lat_g", "lon_g", "month"])["GWETROOT"].transform("median"))
    df["GWETROOT"] = df["GWETROOT"].fillna(df.groupby("month")["GWETROOT"].transform("median"))
    df.to_csv(CLEAN_DIR / "nasa_power_india_monthly_1997_2023_clean.csv", index=False)
    print(f"  Cleaned NASA monthly: {df.shape} (0 nulls GWETROOT={int(df['GWETROOT'].isna().sum())})", flush=True)
    return df


def clean_kaggle_state_inputs() -> pd.DataFrame:
    print("[2/5] Cleaning kaggle_indian_states_crop_inputs_1997_2020.csv...", flush=True)
    df = pd.read_csv(RAW_DIR / "kaggle_indian_states_crop_inputs_1997_2020.csv")
    for col in ("Crop", "Season", "State"):
        df[col] = df[col].astype(str).str.strip()
    df["state_norm"] = df["State"].map(canon_state)
    df["fert_kg_per_ha_ext"] = (df["Fertilizer"] / df["Area"].replace(0, np.nan)).round(4)
    df["pest_kg_per_ha_ext"] = (df["Pesticide"] / df["Area"].replace(0, np.nan)).round(5)
    df = df.drop_duplicates(subset=["State", "Crop_Year", "Season", "Crop"]).reset_index(drop=True)
    df.to_csv(CLEAN_DIR / "kaggle_indian_states_crop_inputs_1997_2020_clean.csv", index=False)
    print(f"  Cleaned Kaggle state-crop inputs: {df.shape}", flush=True)
    return df


def clean_icrisat() -> pd.DataFrame:
    print("[3/5] Cleaning github_icrisat_district_level.csv (removing <0 sentinels)...", flush=True)
    df = pd.read_csv(RAW_DIR / "github_icrisat_district_level.csv")
    df["State Name"] = df["State Name"].astype(str).str.strip()
    df["Dist Name"] = df["Dist Name"].astype(str).str.strip()
    df["state_norm"] = df["State Name"].map(canon_state)
    df["district_norm"] = df["Dist Name"].map(norm_name)
    metric_cols = [c for c in df.columns if "(" in c]
    for col in metric_cols:
        df.loc[df[col] < 0, col] = np.nan
    df = df.drop_duplicates(subset=["Dist Code", "Year"]).reset_index(drop=True)
    df.to_csv(CLEAN_DIR / "github_icrisat_district_level_clean.csv", index=False)
    print(f"  Cleaned ICRISAT district dataset: {df.shape}", flush=True)
    return df


def clean_anuvaad_crops() -> pd.DataFrame:
    print("[4/5] Cleaning anuvaad_crops_seasonal.csv...", flush=True)
    df = pd.read_csv(RAW_DIR / "anuvaad_crops_seasonal.csv")
    for col in ("state_name", "district_name", "crop"):
        df[col] = df[col].astype(str).str.strip()
    num_cols = [c for c in df.columns if c not in ("state_name", "district_name", "crop")]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["state_norm"] = df["state_name"].map(canon_state)
    df["district_norm"] = df["district_name"].map(norm_name)
    df = df.drop_duplicates(subset=["state_norm", "district_norm", "year", "crop"]).reset_index(drop=True)
    df.to_csv(CLEAN_DIR / "anuvaad_crops_seasonal_clean.csv", index=False)
    print(f"  Cleaned Anuvaad seasonal crops: {df.shape}", flush=True)
    return df


def clean_github_crop_sm() -> pd.DataFrame:
    print("[5/5] Cleaning github_crop_prediction_soil_moisture.csv...", flush=True)
    df = pd.read_csv(RAW_DIR / "github_crop_prediction_soil_moisture.csv")
    for col in ("State_Name", "District_Name", "Season", "Crop"):
        df[col] = df[col].astype(str).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    df.to_csv(CLEAN_DIR / "github_crop_prediction_soil_moisture_clean.csv", index=False)
    print(f"  Cleaned GitHub Crop Soil Moisture dataset: {df.shape}", flush=True)
    return df


def build_nasa_seasonal_store(nasa: pd.DataFrame) -> pd.DataFrame:
    """Aggregate NASA monthly cells into exact Indian agricultural seasons + moisture/rain anomalies."""
    print("\nBuilding seasonal NASA POWER store (Kharif/Rabi/Summer/Autumn/Winter/Whole Year)...", flush=True)
    # Assign Crop_Year alignment: Nov/Dec belong to same year's Rabi crop_year; Jan-Mar belong to (year-1)'s Rabi!
    w = nasa.copy()
    seasons_cfg = {
        "Kharif": (lambda m: m.isin([6, 7, 8, 9, 10]), lambda yr, m: yr),
        "Rabi": (lambda m: m.isin([11, 12, 1, 2, 3]), lambda yr, m: np.where(m <= 3, yr - 1, yr)),
        "Summer": (lambda m: m.isin([3, 4, 5]), lambda yr, m: yr),
        "Autumn": (lambda m: m.isin([8, 9, 10]), lambda yr, m: yr),
        "Winter": (lambda m: m.isin([12, 1, 2]), lambda yr, m: np.where(m <= 2, yr - 1, yr)),
        "Whole Year": (lambda m: m.between(1, 12), lambda yr, m: yr),
    }

    parts = []
    for s_name, (m_fn, cy_fn) in seasons_cfg.items():
        sub = w[m_fn(w["month"])].copy()
        sub["Crop_Year"] = cy_fn(sub["year"], sub["month"])
        sub = sub[sub["Crop_Year"].between(1997, 2022)]
        grp = (
            sub.groupby(["lat_g", "lon_g", "Crop_Year"], as_index=False)
            .agg(
                nasa_rain_mm=("precip_mm_month", "sum"),
                nasa_gwet_root=("GWETROOT", "mean"),
                nasa_gwet_top=("GWETTOP", "mean"),
                nasa_solar=("ALLSKY_SFC_SW_DWN", "mean"),
                nasa_tmean=("T2M", "mean"),
                nasa_tmax=("T2M_MAX", "mean"),
                nasa_tmin=("T2M_MIN", "mean"),
                nasa_heat_max=("T2M_MAX", "max"),
                nasa_cold_min=("T2M_MIN", "min"),
                nasa_rh=("RH2M", "mean"),
                nasa_wind=("WS2M", "mean"),
            )
        )
        grp["Season_Clean"] = s_name
        grp["nasa_diurnal_range"] = (grp["nasa_tmax"] - grp["nasa_tmin"]).round(3)
        parts.append(grp)

    out = pd.concat(parts, ignore_index=True)
    # Long-term 1997-2022 grid-season normal + anomalies (strictly physical climate deviations, zero target leakage)
    climo = (
        out.groupby(["lat_g", "lon_g", "Season_Clean"], as_index=False)[["nasa_rain_mm", "nasa_gwet_root"]]
        .mean()
        .rename(columns={"nasa_rain_mm": "_norm_rain", "nasa_gwet_root": "_norm_gwet"})
    )
    out = out.merge(climo, on=["lat_g", "lon_g", "Season_Clean"], how="left")
    out["nasa_rain_anomaly"] = (out["nasa_rain_mm"] / out["_norm_rain"].clip(lower=15.0)).round(4)
    out["nasa_soil_moisture_anomaly"] = (out["nasa_gwet_root"] - out["_norm_gwet"]).round(4)
    out = out.drop(columns=["_norm_rain", "_norm_gwet"])
    out.to_csv(MODELS_DIR / "nasa_season_weather_store.csv", index=False)
    print(f"  Saved models/nasa_season_weather_store.csv: {out.shape}", flush=True)
    return out


def fuse_expanded_stores(
    nasa_seas: pd.DataFrame,
    kci: pd.DataFrame,
    ic: pd.DataFrame,
    ac: pd.DataFrame,
) -> None:
    print("\nFusing web signals into models/district_feature_store.csv & training stores...", flush=True)
    store = pd.read_csv(MODELS_DIR / "district_feature_store.csv")
    store["lat_g"] = ((store["centroid_lat"] * 2.0).round() / 2.0).round(3)
    store["lon_g"] = ((store["centroid_lon"] / 0.625).round() * 0.625).round(4)

    # 1. NASA long-term soil moisture & solar summaries per grid point
    nasa_wy = (
        nasa_seas[nasa_seas["Season_Clean"] == "Whole Year"]
        .groupby(["lat_g", "lon_g"], as_index=False)[["nasa_gwet_root", "nasa_gwet_top", "nasa_solar", "nasa_heat_max", "nasa_rain_mm"]]
        .mean()
        .rename(columns={
            "nasa_gwet_root": "nasa_annual_gwet_root",
            "nasa_gwet_top": "nasa_annual_gwet_top",
            "nasa_solar": "nasa_annual_solar",
            "nasa_heat_max": "nasa_annual_heat_max",
            "nasa_rain_mm": "nasa_annual_rain_mm",
        })
    )
    store = store.drop(columns=[c for c in ["nasa_annual_gwet_root", "nasa_annual_gwet_top", "nasa_annual_solar", "nasa_annual_heat_max", "nasa_annual_rain_mm"] if c in store.columns])
    store = store.merge(nasa_wy, on=["lat_g", "lon_g"], how="left")

    # 2. Strictly Pre-1997 (1966-1996) ICRISAT District Baseline (zero 1997-2021 target leakage!)
    ic_pre = ic[ic["Year"] <= 1996].copy()
    ic_agg = (
        ic_pre.groupby(["state_norm", "district_norm"], as_index=False)
        .agg(
            ic_pre97_rice_yld=("RICE YIELD (Kg per ha)", "mean"),
            ic_pre97_wheat_yld=("WHEAT YIELD (Kg per ha)", "mean"),
            ic_pre97_maize_yld=("MAIZE YIELD (Kg per ha)", "mean"),
            ic_pre97_sugarcane_yld=("SUGARCANE YIELD (Kg per ha)", "mean"),
            ic_pre97_cotton_yld=("COTTON YIELD (Kg per ha)", "mean"),
            ic_pre97_groundnut_yld=("GROUNDNUT YIELD (Kg per ha)", "mean"),
            ic_pre97_rice_area=("RICE AREA (1000 ha)", "mean"),
            ic_pre97_wheat_area=("WHEAT AREA (1000 ha)", "mean"),
            ic_pre97_hort_area=("FRUITS AND VEGETABLES AREA (1000 ha)", "mean"),
            ic_pre97_fodder_area=("FODDER AREA (1000 ha)", "mean"),
        )
    )
    # Convert kg/ha -> tonnes/ha to match target unit
    for y_col in [c for c in ic_agg.columns if c.endswith("_yld")]:
        ic_agg[y_col] = (ic_agg[y_col] / 1000.0).round(3)
    ic_agg.to_csv(MODELS_DIR / "icrisat_pre97_baseline.csv", index=False)

    # Match ICRISAT baseline smoothly onto district_feature_store
    import difflib
    ic_idx = ic_agg.set_index(["state_norm", "district_norm"])
    by_state = ic_agg.groupby("state_norm")["district_norm"].unique().apply(list).to_dict()
    matched_rows = []
    for _, r in store.iterrows():
        key = (r["state_norm"], r["district_norm"])
        if key not in ic_idx.index:
            m = difflib.get_close_matches(r["district_norm"], by_state.get(r["state_norm"], []), n=1, cutoff=0.75)
            key = (r["state_norm"], m[0]) if m else None
        matched_rows.append(ic_idx.loc[key].to_dict() if key in ic_idx.index else {})
    ic_matched = pd.DataFrame(matched_rows)
    for col in ic_agg.columns:
        if col not in ("state_norm", "district_norm"):
            store[col] = ic_matched[col] if col in ic_matched.columns else np.nan
            store[col] = store[col].fillna(store.groupby("state_norm")[col].transform("median")).fillna(store[col].median())

    store.to_csv(MODELS_DIR / "district_feature_store.csv", index=False)
    print(f"  Updated district_feature_store.csv: {store.shape}", flush=True)

    # 3. Kaggle State x Year x Season x Crop Fertilizer/Pesticide Input Lookup
    st_inputs = (
        kci[["state_norm", "Crop_Year", "Season", "Crop", "fert_kg_per_ha_ext", "pest_kg_per_ha_ext", "Annual_Rainfall"]]
        .rename(columns={"Crop_Year": "Year_Start", "Season": "Season_Clean", "Annual_Rainfall": "ext_state_annual_rain_mm"})
        .groupby(["state_norm", "Year_Start", "Season_Clean", "Crop"], as_index=False)
        .mean(numeric_only=True)
    )
    st_inputs.to_csv(MODELS_DIR / "state_crop_year_inputs.csv", index=False)
    print(f"  Saved state_crop_year_inputs.csv: {st_inputs.shape}", flush=True)

    # 4. Anuvaad seasonal crops Kharif share lookup
    ac_grp = (
        ac.groupby(["state_norm", "district_norm", "crop"], as_index=False)[["area_cropped_in_kharif", "area_cropped_in_kharif_and_rabi"]]
        .mean(numeric_only=True)
    )
    ac_grp["anu_kharif_share"] = (ac_grp["area_cropped_in_kharif"] / ac_grp["area_cropped_in_kharif_and_rabi"].replace(0, np.nan)).clip(0.0, 1.0).fillna(0.5).round(4)
    ac_grp[["state_norm", "district_norm", "crop", "anu_kharif_share"]].to_csv(MODELS_DIR / "anuvaad_crops_kharif_share.csv", index=False)
    print(f"  Saved anuvaad_crops_kharif_share.csv: {ac_grp.shape}", flush=True)


def main() -> None:
    nasa = clean_nasa_power()
    kci = clean_kaggle_state_inputs()
    ic = clean_icrisat()
    ac = clean_anuvaad_crops()
    clean_github_crop_sm()
    nasa_seas = build_nasa_seasonal_store(nasa)
    fuse_expanded_stores(nasa_seas, kci, ic, ac)
    print("\nAll new web datasets cleaned & fused into v3 feature stores!")


if __name__ == "__main__":
    main()
