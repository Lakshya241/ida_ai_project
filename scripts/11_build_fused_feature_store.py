"""Build unified multi-table Indian agricultural feature stores for AgriGuide AI v2.0.

Fuses all clean district, state, soil, climate, groundwater, land-use, agricultural
input, IMD rainfall departure, and MSP tables into fast lookup & ML-ready artifacts:
1. models/district_feature_store.csv        (~790 Indian districts with coordinates + all signals)
2. models/district_season_climate_store.csv (District-Year-Season climate features + district normals)
3. models/district_crop_covariance.joblib   (Real district crop yield time-series stats & covariance)
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "clean data"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def norm_name(val: object) -> str:
    """Normalize state/district strings consistently across heterogeneous Indian datasets."""
    s = str(val).lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"\b(nct of|ut of)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


STATE_ALIASES = {
    "jammu and kashmir": "jammu and kashmir",
    "jammu kashmir": "jammu and kashmir",
    "andaman and nicobar": "andaman and nicobar islands",
    "andaman nicobar islands": "andaman and nicobar islands",
    "dadra and nagar haveli": "dadra and nagar haveli and daman and diu",
    "daman and diu": "dadra and nagar haveli and daman and diu",
    "nct of delhi": "delhi",
    "delhi": "delhi",
    "orissa": "odisha",
    "pondicherry": "puducherry",
    "uttaranchal": "uttarakhand",
    "chattisgarh": "chhattisgarh",
    "telangana": "telangana",
}


def canon_state(val: object) -> str:
    n = norm_name(val)
    return STATE_ALIASES.get(n, n)


def build_state_district_mapper(
    target_keys: list[tuple[str, str]],
    source_df: pd.DataFrame,
    st_col: str,
    dt_col: str,
    cutoff: float = 0.78,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Map canonical (state, district) pairs to nearest source (state, district) inside same state."""
    src_work = source_df[[st_col, dt_col]].dropna().copy()
    src_work["_st"] = src_work[st_col].map(canon_state)
    src_work["_dt"] = src_work[dt_col].map(norm_name)
    by_state: dict[str, list[str]] = (
        src_work.groupby("_st")["_dt"].unique().apply(list).to_dict()
    )
    exact_set = set(zip(src_work["_st"], src_work["_dt"]))

    mapping: dict[tuple[str, str], tuple[str, str]] = {}
    for st, dt in target_keys:
        if (st, dt) in exact_set:
            mapping[(st, dt)] = (st, dt)
            continue
        candidates = by_state.get(st, [])
        if not candidates:
            continue
        dt_compact = dt.replace(" ", "")
        cand_map = {c.replace(" ", ""): c for c in candidates}
        if dt_compact in cand_map:
            mapping[(st, dt)] = (st, cand_map[dt_compact])
            continue
        matches = difflib.get_close_matches(dt, candidates, n=1, cutoff=cutoff)
        if matches:
            mapping[(st, dt)] = (st, matches[0])
    return mapping


def latest_by_district(
    df: pd.DataFrame,
    st_col: str,
    dt_col: str,
    sort_col: str,
    value_cols: list[str],
    agg_mode: str = "last",
) -> pd.DataFrame:
    """Reduce longitudinal district records to latest clean snapshot per normalized state-district."""
    w = df[[st_col, dt_col, sort_col] + value_cols].copy()
    w["_st"] = w[st_col].map(canon_state)
    w["_dt"] = w[dt_col].map(norm_name)
    w = w.sort_values(sort_col)
    if agg_mode == "mean_recent":
        recent = w.groupby(["_st", "_dt"], as_index=False).tail(3)
        out = recent.groupby(["_st", "_dt"], as_index=False)[value_cols + [sort_col]].mean(numeric_only=True)
    else:
        out = w.groupby(["_st", "_dt"], as_index=False).last()
    return out


def compute_composite_indices(store: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized [0..1] sustainability, drought risk, and soil health indices."""
    df = store.copy()

    # Groundwater stress: deep water table + historical decadal fall %
    depth = df["gw_depth_m"].fillna(df["gw_depth_m"].median())
    fall = df["gw_fall_pct"].fillna(0.0).clip(lower=0.0)
    depth_norm = ((depth - 2.0) / 25.0).clip(0.0, 1.0)
    fall_norm = (fall / 60.0).clip(0.0, 1.0)
    df["water_stress_index"] = (0.65 * depth_norm + 0.35 * fall_norm).round(4)

    # Drought / monsoon shock index combining IMD rainfall deficit & climatological low rainfall
    imd_dep = df["imd_cum_departure_pct"].fillna(0.0)
    deficit_norm = ((-imd_dep) / 50.0).clip(0.0, 1.0)
    dry_clim_norm = (1.0 - (df["annual_rainfall_mm"].fillna(1100.0) / 2200.0)).clip(0.0, 1.0)
    df["drought_risk_index"] = (0.60 * deficit_norm + 0.40 * dry_clim_norm).round(4)

    # Soil deficiency severity across NPK + micronutrients (Zn, Fe, B, S)
    def_cols = [
        "sh_n_def_pct", "sh_p_def_pct", "sh_k_def_pct",
        "sh_oc_def_pct", "sh_zn_def_pct", "sh_fe_def_pct",
        "sh_b_def_pct", "sh_s_def_pct",
    ]
    mean_def = df[def_cols].mean(axis=1).fillna(45.0)
    df["soil_fertility_index"] = (1.0 - (mean_def / 100.0)).clip(0.0, 1.0).round(4)
    return df


def build_district_feature_store() -> pd.DataFrame:
    print("[1/4] Loading source clean datasets...", flush=True)
    kp = pd.read_csv(
        CLEAN_DIR / "kaggle_india_crop_production_1997_2021_clean.csv",
        usecols=["State", "District"],
    ).drop_duplicates()
    kp["_st"] = kp["State"].map(canon_state)
    kp["_dt"] = kp["District"].map(norm_name)

    soil = pd.read_csv(CLEAN_DIR / "github_india_district_soil_features_clean.csv")
    soil["_st"] = soil["state_name"].map(canon_state)
    soil["_dt"] = soil["district_name"].map(norm_name)

    clim = pd.read_csv(CLEAN_DIR / "github_india_district_climate_features_clean.csv")
    cw = pd.read_csv(CLEAN_DIR / "github_india_district_crosswalk_clean.csv")
    cw["_st"] = cw["State_Name"].map(canon_state)
    cw["_dt"] = cw["District_Name"].map(norm_name)

    # Base canonical district universe: union of Kaggle districts and mapped soil/coordinate districts
    base_kp = kp.groupby(["_st", "_dt"], as_index=False).first().rename(
        columns={"State": "state_display", "District": "district_display"}
    )
    base_soil = soil.groupby(["_st", "_dt"], as_index=False).first()[
        ["_st", "_dt", "state_name", "district_name"]
    ].rename(columns={"state_name": "state_display", "district_name": "district_display"})
    base = pd.concat([base_kp, base_soil], ignore_index=True).drop_duplicates(["_st", "_dt"]).reset_index(drop=True)
    target_keys = list(zip(base["_st"], base["_dt"]))

    # Map Soil features + district_key
    soil_map = build_state_district_mapper(target_keys, soil, "state_name", "district_name")
    soil_dedup = soil.drop_duplicates(["_st", "_dt"]).set_index(["_st", "_dt"])
    soil_cols = [
        "district_key",
        "soil_ph_h2o_0_30cm", "soil_total_n_g_kg_0_30cm", "soil_soc_g_kg_0_30cm",
        "soil_cec_cmol_kg_0_30cm", "soil_clay_pct_0_30cm", "soil_sand_pct_0_30cm",
        "soil_silt_pct_0_30cm", "soil_bulk_density_kg_dm3_0_30cm", "soil_coarse_frag_pct_0_30cm",
    ]
    for c in soil_cols:
        base[c] = [
            soil_dedup.loc[soil_map[(st, dt)], c] if (st, dt) in soil_map else np.nan
            for st, dt in target_keys
        ]

    # Map Crosswalk fallback for missing district_key / LGD alignment
    cw_map = build_state_district_mapper(target_keys, cw, "State_Name", "District_Name")
    cw_dedup = cw.drop_duplicates(["_st", "_dt"]).set_index(["_st", "_dt"])
    cw_lgd = [
        cw_dedup.loc[cw_map[(st, dt)], "Dist_LGD"] if (st, dt) in cw_map else np.nan
        for st, dt in target_keys
    ]
    base["dist_lgd"] = cw_lgd
    lgd_to_dkey = soil.dropna(subset=["Dist_LGD", "district_key"]).drop_duplicates("Dist_LGD").set_index("Dist_LGD")["district_key"].to_dict()
    base["district_key"] = [
        dk if pd.notna(dk) else lgd_to_dkey.get(lgd, np.nan)
        for dk, lgd in zip(base["district_key"], base["dist_lgd"])
    ]

    # Climate normals + GPS coordinates from district_climate_features
    clim_geo = clim.groupby("district_key", as_index=False)[
        ["centroid_lat", "centroid_lon", "elevation_m", "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct", "solar_mj_m2_day", "wind_m_s"]
    ].mean(numeric_only=True)
    kharif_c = (
        clim[clim["Season"] == "Kharif"]
        .groupby("district_key", as_index=False)[["rainfall_mm", "temp_mean_c", "temp_max_c", "humidity_pct"]]
        .mean(numeric_only=True)
        .rename(columns={
            "rainfall_mm": "kharif_rainfall_mm",
            "temp_mean_c": "kharif_temp_mean_c",
            "temp_max_c": "kharif_temp_max_c",
            "humidity_pct": "kharif_humidity_pct",
        })
    )
    rabi_c = (
        clim[clim["Season"] == "Rabi"]
        .groupby("district_key", as_index=False)[["rainfall_mm", "temp_mean_c", "temp_min_c", "humidity_pct"]]
        .mean(numeric_only=True)
        .rename(columns={
            "rainfall_mm": "rabi_rainfall_mm",
            "temp_mean_c": "rabi_temp_mean_c",
            "temp_min_c": "rabi_temp_min_c",
            "humidity_pct": "rabi_humidity_pct",
        })
    )
    base = base.merge(clim_geo, on="district_key", how="left").merge(kharif_c, on="district_key", how="left").merge(rabi_c, on="district_key", how="left")

    # Fill state-level soil/geo/climate medians for newer split districts so zero NaNs break ML models
    num_fill_cols = [c for c in base.columns if c not in ("_st", "_dt", "state_display", "district_display", "district_key", "dist_lgd") and pd.api.types.is_numeric_dtype(base[c])]
    for col in num_fill_cols:
        base[col] = base[col].fillna(base.groupby("_st")[col].transform("median")).fillna(base[col].median())

    # Groundwater stress
    gw_raw = pd.read_csv(CLEAN_DIR / "anuvaad_groundwater_clean.csv").dropna(subset=["domain_level"])
    gw_snap = latest_by_district(
        gw_raw,
        "state_name",
        "district_name",
        "year",
        ["domain_level", "decadal_mean_water_Level_fluctuation_percent_fall", "decadal_mean_water_Level_fluctuation_percent_rise"],
    ).set_index(["_st", "_dt"])
    gw_map = build_state_district_mapper(target_keys, gw_raw, "state_name", "district_name")
    base["gw_year"] = [gw_snap.loc[gw_map[k], "year"] if k in gw_map else np.nan for k in target_keys]
    base["gw_depth_m"] = [gw_snap.loc[gw_map[k], "domain_level"] if k in gw_map else np.nan for k in target_keys]
    base["gw_fall_pct"] = [gw_snap.loc[gw_map[k], "decadal_mean_water_Level_fluctuation_percent_fall"] if k in gw_map else np.nan for k in target_keys]
    base["gw_rise_pct"] = [gw_snap.loc[gw_map[k], "decadal_mean_water_Level_fluctuation_percent_rise"] if k in gw_map else np.nan for k in target_keys]

    # Soil deficiency (NPK + micronutrients)
    sh_raw = pd.read_csv(CLEAN_DIR / "anuvaad_soilhealth_deficiency_clean.csv")
    sh_cols = [
        ("soils_deficient_in_nitrogen", "sh_n_def_pct"),
        ("soils_deficient_in_phosphorus", "sh_p_def_pct"),
        ("soils_deficient_in_potassium", "sh_k_def_pct"),
        ("soils_deficient_in_organic_carbon", "sh_oc_def_pct"),
        ("soils_deficient_in_zinc", "sh_zn_def_pct"),
        ("soils_deficient_in_iron", "sh_fe_def_pct"),
        ("soils_deficient_in_boron", "sh_b_def_pct"),
        ("soils_deficient_in_sulphur", "sh_s_def_pct"),
    ]
    sh_snap = latest_by_district(sh_raw, "state_name", "district_name", "year", [c[0] for c in sh_cols]).set_index(["_st", "_dt"])
    sh_map = build_state_district_mapper(target_keys, sh_raw, "state_name", "district_name")
    for src_c, dst_c in sh_cols:
        base[dst_c] = [sh_snap.loc[sh_map[k], src_c] if k in sh_map else np.nan for k in target_keys]

    # CKAN Soil Health Card EC Salinity %
    ckan_raw = pd.read_csv(CLEAN_DIR / "ckan_soil_health_card_district_summary.csv")
    ec_sal = ckan_raw[(ckan_raw["nutrient_name"] == "Electrical Conductivity") & (ckan_raw["nutrient_level"] == "Saline")].copy()
    ec_snap = latest_by_district(ec_sal, "state_name", "district_name", "year", ["pct_of_samples"]).set_index(["_st", "_dt"])
    ec_map = build_state_district_mapper(target_keys, ec_sal, "state_name", "district_name")
    base["saline_pct"] = [ec_snap.loc[ec_map[k], "pct_of_samples"] if k in ec_map else np.nan for k in target_keys]

    # Land Use Statistics (cropping intensity & fallow share)
    lus_raw = pd.read_csv(CLEAN_DIR / "anuvaad_land_use_statistics_clean.csv")
    lus_raw["cropping_intensity"] = (lus_raw["total_cropped_area"] / lus_raw["net_area_sown"].replace(0, np.nan)).clip(1.0, 3.0)
    lus_raw["fallow_ratio"] = (lus_raw["total_fallow_land"] / (lus_raw["net_area_sown"] + lus_raw["total_fallow_land"]).replace(0, np.nan)).clip(0.0, 1.0)
    lus_snap = latest_by_district(lus_raw, "state_name", "district_name", "year", ["net_area_sown", "total_cropped_area", "area_sown_more_than_once", "cropping_intensity", "fallow_ratio"]).set_index(["_st", "_dt"])
    lus_map = build_state_district_mapper(target_keys, lus_raw, "state_name", "district_name")
    for c in ["net_area_sown", "total_cropped_area", "area_sown_more_than_once", "cropping_intensity", "fallow_ratio"]:
        base[c] = [lus_snap.loc[lus_map[k], c] if k in lus_map else np.nan for k in target_keys]

    # State Agricultural Inputs (Fertilizer kg/ha & Pesticide)
    inp_raw = pd.read_csv(CLEAN_DIR / "anuvaad_agricultural_inputs_clean.csv")
    inp_raw["_st"] = inp_raw["state_name"].map(canon_state)
    inp_snap = inp_raw.sort_values("year").groupby("_st", as_index=False).last().set_index("_st")
    for src_c, dst_c in [
        ("fertilizer_consumption_per_ha", "fert_kg_per_ha"),
        ("fertilizer_consumed_per_ha_nitrogenous", "fert_n_kg_per_ha"),
        ("fertilizer_consumed_per_ha_phosphatic", "fert_p_kg_per_ha"),
        ("fertilizer_consumed_per_ha_potash", "fert_k_kg_per_ha"),
        ("total_pesticide_consumption", "state_total_pesticide"),
    ]:
        base[dst_c] = [inp_snap.loc[st, src_c] if st in inp_snap.index else np.nan for st, _ in target_keys]

    # Latest IMD Rainfall Departure %
    imd_raw = pd.read_csv(CLEAN_DIR / "rainfall_districtwise_daily_imd_clean.csv")
    imd_snap = latest_by_district(
        imd_raw,
        "state_name",
        "district_name",
        "date",
        ["cumulative_actual_mm", "cumulative_normal_mm", "cumulative_departure_pct", "cumulative_category", "monthly_departure_pct"],
    ).set_index(["_st", "_dt"])
    imd_map = build_state_district_mapper(target_keys, imd_raw, "state_name", "district_name")
    base["imd_date"] = [imd_snap.loc[imd_map[k], "date"] if k in imd_map else None for k in target_keys]
    base["imd_cum_actual_mm"] = [imd_snap.loc[imd_map[k], "cumulative_actual_mm"] if k in imd_map else np.nan for k in target_keys]
    base["imd_cum_normal_mm"] = [imd_snap.loc[imd_map[k], "cumulative_normal_mm"] if k in imd_map else np.nan for k in target_keys]
    base["imd_cum_departure_pct"] = [imd_snap.loc[imd_map[k], "cumulative_departure_pct"] if k in imd_map else np.nan for k in target_keys]
    base["imd_monthly_departure_pct"] = [imd_snap.loc[imd_map[k], "monthly_departure_pct"] if k in imd_map else np.nan for k in target_keys]
    base["imd_cum_category"] = [imd_snap.loc[imd_map[k], "cumulative_category"] if k in imd_map else "N/A" for k in target_keys]

    # Hierarchical state-median then national-median imputation on remaining numeric gaps
    exclude_str = {"_st", "_dt", "state_display", "district_display", "district_key", "dist_lgd", "imd_date", "imd_cum_category"}
    for col in base.columns:
        if col not in exclude_str and pd.api.types.is_numeric_dtype(base[col]):
            base[col] = base[col].fillna(base.groupby("_st")[col].transform("median")).fillna(base[col].median())

    base = compute_composite_indices(base)
    base = base.rename(columns={"_st": "state_norm", "_dt": "district_norm"})
    base.to_csv(MODELS_DIR / "district_feature_store.csv", index=False)
    print(f"  Saved district_feature_store.csv: {base.shape[0]} districts x {base.shape[1]} features", flush=True)

    # Save District-Year-Season Climate table keyed by district_key for exact historical yield training
    print("[2/4] Saving district-year-season climate lookup...", flush=True)
    clim_out = clim[
        [
            "district_key", "Crop_Year", "Season", "temp_mean_c", "temp_max_c", "temp_min_c",
            "humidity_pct", "solar_mj_m2_day", "wind_m_s", "rainfall_mm", "rain_days_proxy_mm_per_day",
            "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct", "elevation_m",
        ]
    ].copy()
    clim_out.to_csv(MODELS_DIR / "district_season_climate_store.csv", index=False)
    print(f"  Saved district_season_climate_store.csv: {clim_out.shape}", flush=True)
    return base


def build_crop_covariance_store() -> None:
    """Compute real historical per-crop yield statistics and district/state yield covariance matrices."""
    print("[3/4] Building historical crop yield volatility & covariance store...", flush=True)
    kp = pd.read_csv(
        CLEAN_DIR / "kaggle_india_crop_production_1997_2021_clean.csv",
        usecols=["State", "District", "Crop", "Season", "Year", "Area", "Yield", "Production Units"],
    )
    kp = kp[kp["Production Units"] == "Tonnes"].dropna(subset=["Yield", "Area"]).copy()
    kp["state_norm"] = kp["State"].map(canon_state)
    kp["district_norm"] = kp["District"].map(norm_name)
    kp["season_norm"] = kp["Season"].astype(str).str.strip()
    kp["year_int"] = kp["Year"].astype(str).str.slice(0, 4).astype(int)

    # Trim extreme reporting errors per crop (top 0.5%) ONLY for risk covariance stability
    q995 = kp.groupby("Crop")["Yield"].transform(lambda s: s.quantile(0.995))
    kp_trim = kp[kp["Yield"] <= q995].copy()

    # District-crop-season summary stats
    dcs_stats = (
        kp_trim.groupby(["state_norm", "district_norm", "season_norm", "Crop"], as_index=False)
        .agg(
            n_years=("year_int", "nunique"),
            mean_yield=("Yield", "mean"),
            std_yield=("Yield", "std"),
            median_area=("Area", "median"),
            latest_year=("year_int", "max"),
        )
    )
    dcs_stats["std_yield"] = dcs_stats["std_yield"].fillna(dcs_stats["mean_yield"] * 0.25)

    # State-crop return correlation matrices (across years) for smooth fallback covariance
    state_pivots: dict[str, pd.DataFrame] = {}
    for st, sub in kp_trim.groupby("state_norm"):
        piv = sub.pivot_table(index="year_int", columns="Crop", values="Yield", aggfunc="mean")
        if piv.shape[0] >= 5 and piv.shape[1] >= 2:
            # Fill missing years with crop column mean only for correlation calculation
            corr = piv.corr(min_periods=4).fillna(0.0)
            state_pivots[st] = corr

    # National crop correlation matrix fallback
    nat_piv = kp_trim.pivot_table(index="year_int", columns="Crop", values="Yield", aggfunc="mean")
    nat_corr = nat_piv.corr(min_periods=5).fillna(0.0)

    # Latest MSP mapping table
    msp_df = pd.read_csv(CLEAN_DIR / "indianagri_msp_prices_clean.csv")
    latest_msp = msp_df.sort_values("period").groupby("commodity_name", as_index=False).last()
    msp_dict = dict(zip(latest_msp["commodity_name"], latest_msp["value"]))

    joblib.dump(
        {
            "dcs_stats": dcs_stats,
            "state_corr": state_pivots,
            "nat_corr": nat_corr,
            "latest_msp": msp_dict,
        },
        MODELS_DIR / "district_crop_covariance.joblib",
        compress=3,
    )
    print(f"  [4/4] Saved district_crop_covariance.joblib ({len(dcs_stats)} district-crop-season entries)", flush=True)


def main() -> None:
    build_district_feature_store()
    build_crop_covariance_store()


if __name__ == "__main__":
    main()
