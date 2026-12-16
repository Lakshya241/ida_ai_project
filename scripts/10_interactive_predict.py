"""Interactive & CLI prediction tool for AgriGuide AI (with live RL feedback option)."""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "clean data"
MODELS_DIR = ROOT / "models"

CROP_TO_MSP = {
    "rice": "Paddy (Common)",
    "maize": "Maize",
    "wheat": "Wheat",
    "ragi": "Ragi (Finger Millet)",
    "bajra": "Bajra (Pearl Millet)",
    "jowar": "Jowar (Hybrid)",
    "barley": "Barley",
    "gram": "Gram (Chana)",
    "chickpea": "Gram (Chana)",
    "lentil": "Lentil (Masur)",
    "masoor": "Lentil (Masur)",
    "mungbean": "Moong",
    "moong(green gram)": "Moong",
    "blackgram": "Urad",
    "urad": "Urad",
    "pigeonpeas": "Tur (Arhar)",
    "arhar/tur": "Tur (Arhar)",
    "groundnut": "Groundnut",
    "soyabean": "Soybean",
    "soybean": "Soybean",
    "sunflower": "Sunflower",
    "sesamum": "Sesamum (Til)",
    "safflower": "Safflower",
    "rapeseed & mustard": "Rapeseed & Mustard",
    "niger seed": "Nigerseed",
    "cotton": "Cotton (Medium Staple)",
    "cotton(lint)": "Cotton (Medium Staple)",
    "jute": "Jute",
    "sugarcane": "Sugarcane",
}


def prompt_float(label: str, default: float) -> float:
    raw = input(f"  {label} [default={default}]: ").strip()
    return float(raw) if raw else default


def prompt_str(label: str, default: str) -> str:
    raw = input(f"  {label} [default={default}]: ").strip()
    return raw if raw else default


def filter_state_district(df: pd.DataFrame, state_col: str, dist_col: str, state: str, district: str) -> pd.DataFrame:
    st_sub = df[df[state_col].str.lower() == state.strip().lower()]
    if st_sub.empty:
        return st_sub
    dt_sub = st_sub[st_sub[dist_col].str.lower() == district.strip().lower()]
    if not dt_sub.empty:
        return dt_sub
    candidates = st_sub[dist_col].dropna().unique().tolist()
    matches = difflib.get_close_matches(district.strip(), candidates, n=1, cutoff=0.75)
    if matches:
        return st_sub[st_sub[dist_col] == matches[0]]
    return st_sub.iloc[0:0]


def lookup_district_row(ind_df: pd.DataFrame, state: str, district: str, season: str) -> pd.Series | None:
    st_mask = ind_df["state"].str.lower() == state.strip().lower()
    ss_mask = ind_df["season"].str.lower() == season.strip().lower()
    dt_sub = filter_state_district(ind_df, "state", "district", state, district)
    sub = dt_sub[dt_sub["season"].str.lower() == season.strip().lower()] if not dt_sub.empty else dt_sub
    if sub.empty and not dt_sub.empty:
        sub = dt_sub
    if sub.empty:
        sub = ind_df[st_mask & ss_mask]
    return sub.iloc[-1] if not sub.empty else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Test AgriGuide AI ML + RL models with custom inputs.")
    parser.add_argument("--n", type=float, help="Nitrogen (N)")
    parser.add_argument("--p", type=float, help="Phosphorus (P)")
    parser.add_argument("--k", type=float, help="Potassium (K)")
    parser.add_argument("--temp", type=float, help="Temperature in °C")
    parser.add_argument("--humidity", type=float, help="Relative humidity (%)")
    parser.add_argument("--ph", type=float, help="Soil pH")
    parser.add_argument("--rainfall", type=float, help="Rainfall (mm)")
    parser.add_argument("--state", type=str, help="Indian State/UT name (e.g. Karnataka)")
    parser.add_argument("--district", type=str, help="Indian District name (e.g. Mandya)")
    parser.add_argument("--season", type=str, help="Season (Kharif, Rabi, Whole Year, Summer, Autumn, Winter)")
    parser.add_argument("--area", type=float, help="Cultivated area in hectares")
    parser.add_argument("--feedback", type=str, default=None, help="Optional verified crop label for live RL update test")
    parser.add_argument("--save-rl", action="store_true", help="Persist live RL update back to crop_recommendation_rl_bundle.joblib")
    args = parser.parse_args()

    interactive = args.n is None
    if interactive:
        print("=== AgriGuide AI — Custom Input Prediction & RL Tester ===")
        n_val = prompt_float("Nitrogen (N, e.g. 90)", 90.0)
        p_val = prompt_float("Phosphorus (P, e.g. 42)", 42.0)
        k_val = prompt_float("Potassium (K, e.g. 43)", 43.0)
        temp_val = prompt_float("Temperature (°C, e.g. 22.0)", 22.0)
        hum_val = prompt_float("Humidity (%, e.g. 82.0)", 82.0)
        ph_val = prompt_float("Soil pH (e.g. 6.5)", 6.5)
        rain_val = prompt_float("Rainfall (mm, e.g. 205.0)", 205.0)
        state_val = prompt_str("State", "Karnataka")
        dist_val = prompt_str("District", "Mandya")
        season_val = prompt_str("Season (Kharif/Rabi/Whole Year/Summer/Autumn/Winter)", "Kharif")
        area_val = prompt_float("Area (hectares)", 2.0)
    else:
        n_val = args.n
        p_val = args.p if args.p is not None else 42.0
        k_val = args.k if args.k is not None else 43.0
        temp_val = args.temp if args.temp is not None else 25.0
        hum_val = args.humidity if args.humidity is not None else 75.0
        ph_val = args.ph if args.ph is not None else 6.5
        rain_val = args.rainfall if args.rainfall is not None else 150.0
        state_val = args.state or "Karnataka"
        dist_val = args.district or "Mandya"
        season_val = args.season or "Kharif"
        area_val = args.area if args.area is not None else 2.0

    print("\nLoading saved RL model bundles...")
    cr_bundle = joblib.load(MODELS_DIR / "crop_recommendation_rl_bundle.joblib")
    ind_bundle = joblib.load(MODELS_DIR / "india_district_crop_rl_bundle.joblib")
    prod_bundle = joblib.load(MODELS_DIR / "india_production_rl_bundle.joblib")

    # 1. Soil-Climate Crop Recommendation RL Output
    x_raw = np.array([[n_val, p_val, k_val, temp_val, hum_val, ph_val, rain_val]], dtype=float)
    x_scaled = cr_bundle["scaler"].transform(x_raw)
    rf_probs = cr_bundle["rf_rl"].predict_proba(x_scaled)[0]
    mlp_probs = cr_bundle["mlp_rl"].predict_proba(x_scaled)[0]

    print("\n--- [Output 1] Soil & Weather RL Crop Recommendation (22-Crop Model) ---")
    print("  Top-3 Crops (RF RL):")
    for idx in np.argsort(rf_probs)[-3:][::-1]:
        print(f"    * {cr_bundle['classes'][idx]:14s} -> confidence = {rf_probs[idx] * 100:.2f}%")
    mlp_top = cr_bundle["classes"][int(np.argmax(mlp_probs))]
    print(f"  Contextual Bandit (MLP RL) Top-1: {mlp_top} ({np.max(mlp_probs) * 100:.2f}%)")

    # 2. India District RL Crop Suitability Output
    ind_df = pd.read_csv(CLEAN_DIR / "github_india_district_crop_1997_2015_clean.csv")
    row = lookup_district_row(ind_df, state_val, dist_val, season_val)
    top_regional_crop = None
    print(f"\n--- [Output 2] Regional District RL Suitability ({dist_val}, {state_val}, {season_val}) ---")
    if row is not None:
        soil_cols = [c for c in ind_df.columns if c.startswith("soil_") and c.endswith("_0_30cm")]
        clim_cols = [
            "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct", "rainfall_mm",
            "rain_days_proxy_mm_per_day", "solar_mj_m2_day", "wind_m_s",
            "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct", "elevation_m",
        ]
        # Blend user's provided pH/temp/humidity/rainfall over district baseline
        feat_series = row[soil_cols + clim_cols].copy()
        feat_series["soil_ph_h2o_0_30cm"] = ph_val
        feat_series["temp_mean_c"] = temp_val
        feat_series["humidity_pct"] = hum_val
        feat_series["rainfall_mm"] = rain_val
        season_vec = [1.0 if f"season_{season_val.strip().title()}" == s else 0.0 for s in ind_bundle["features"] if s.startswith("season_")]
        x_ind = np.array([feat_series.to_numpy(dtype=float).tolist() + season_vec])
        ind_probs = ind_bundle["rf_rl"].predict_proba(x_ind)[0]
        top3_ind = np.argsort(ind_probs)[-3:][::-1]
        top_regional_crop = ind_bundle["classes"][top3_ind[0]]
        for idx in top3_ind:
            print(f"    * {ind_bundle['classes'][idx]:20s} -> suitability = {ind_probs[idx] * 100:.2f}%")
    else:
        print("  (District not matched in 1997-2015 polygon table; using Soil-Climate model output)")

    # 3. Expected Production (Tonnes) + MSP Gross Return Estimate
    target_crop = top_regional_crop or cr_bundle["classes"][int(np.argmax(rf_probs))].title()
    ym = prod_bundle["yield_prior_maps"]
    dcs_key = f"{dist_val.title()}__{target_crop}__{season_val.title()}"
    dc_key = f"{dist_val.title()}__{target_crop}"
    y_est = (
        ym["dcs"].get(dcs_key)
        or ym["dc"].get(dc_key)
        or ym["c"].get(target_crop)
        or ym["g"]
    )
    # Note: ExtraTrees model was trained on district-level Area aggregates (often 1,000-250,000 ha).
    # For farm-scale queries (<500 ha), query the model at a representative district reference area
    # to obtain realistic regional yield (t/ha) and scale linearly to the farmer's plot size.
    kp_df = pd.read_csv(CLEAN_DIR / "kaggle_india_crop_production_1997_2021_clean.csv", usecols=["State", "District", "Crop", "Season", "Area"])
    kp_match = kp_df[
        (kp_df["State"].str.lower() == state_val.lower())
        & (kp_df["District"].str.lower() == dist_val.lower())
        & (kp_df["Crop"].str.lower() == target_crop.lower())
    ]
    ref_area = float(kp_match["Area"].median()) if not kp_match.empty else max(area_val, 1000.0)
    query_area = ref_area if area_val < 500.0 else area_val

    prod_df_row = pd.DataFrame([{
        "State": state_val.title(),
        "District": dist_val.title(),
        "Crop": target_crop,
        "Season": season_val.title(),
        "District_Crop": dc_key,
        "District_Crop_Season": dcs_key,
        "State_Crop_Season": f"{state_val.title()}__{target_crop}__{season_val.title()}",
        "Year_Start": 2021,
        "Area": query_area,
        "Log_Area": np.log1p(query_area),
    }])
    x_base = prod_bundle["pre"].transform(prod_df_row[prod_bundle["feat_cols"]])
    ep = float(y_est) * query_area
    x_prod = np.column_stack([x_base, [ep], [np.log1p(max(ep, 0))]])
    pred_ref_tonnes = float(prod_bundle["et_rl"].predict(x_prod)[0])
    implied_yield_t_ha = pred_ref_tonnes / max(query_area, 1e-6)
    pred_tonnes = implied_yield_t_ha * area_val if area_val < 500.0 else pred_ref_tonnes
    pred_qtl = pred_tonnes * 10.0

    print(f"\n--- [Output 3] Production Forecast & Estimated Return ({target_crop}, {area_val} ha) ---")
    print(f"  Estimated Regional Yield: {implied_yield_t_ha:.2f} tonnes/ha")
    print(f"  Predicted Farm Production ({area_val} ha): {pred_tonnes:.2f} tonnes ({pred_qtl:.1f} quintals)")

    msp_df = pd.read_csv(CLEAN_DIR / "indianagri_msp_prices_clean.csv")
    msp_key = CROP_TO_MSP.get(target_crop.lower())
    if msp_key:
        m_sub = msp_df[msp_df["commodity_name"] == msp_key].sort_values("period")
        if not m_sub.empty:
            latest = m_sub.iloc[-1]
            est_return = pred_qtl * float(latest["value"])
            print(f"  Latest Support Price ({latest['commodity_name']}, {latest['period']}): Rs {latest['value']:,.0f}/quintal")
            print(f"  Estimated Gross Return (at MSP): Rs {est_return:,.0f} (decision-support estimate, not profit guarantee)")

    # 4. Water, Soil Deficiency & IMD Rainfall Risk Context
    print(f"\n--- [Output 4] District Water, Soil & Rainfall Context ---")
    gw_df = pd.read_csv(CLEAN_DIR / "anuvaad_groundwater_clean.csv")
    gw_sub = filter_state_district(gw_df, "state_name", "district_name", state_val, dist_val).dropna(subset=["domain_level"])
    if not gw_sub.empty:
        g_last = gw_sub.sort_values("year").iloc[-1]
        print(f"  Groundwater Level ({int(g_last['year'])}): {g_last['domain_level']:.2f} m")

    imd_df = pd.read_csv(CLEAN_DIR / "rainfall_districtwise_daily_imd_clean.csv")
    imd_sub = filter_state_district(imd_df, "state_name", "district_name", state_val, dist_val)
    if not imd_sub.empty:
        i_last = imd_sub.sort_values("date").iloc[-1]
        print(f"  Latest IMD Cumulative Rainfall ({i_last['date']}, {i_last['district_name']}): {i_last['cumulative_actual_mm']} mm vs Normal {i_last['cumulative_normal_mm']} mm (Category: {i_last['cumulative_category']})")

    sh_df = pd.read_csv(CLEAN_DIR / "anuvaad_soilhealth_deficiency_clean.csv")
    sh_sub = filter_state_district(sh_df, "state_name", "district_name", state_val, dist_val)
    if not sh_sub.empty:
        s_last = sh_sub.sort_values("year").iloc[-1]
        print(f"  District Soil Deficiency ({int(s_last['year'])}): N={s_last['soils_deficient_in_nitrogen']}% | P={s_last['soils_deficient_in_phosphorus']}% | K={s_last['soils_deficient_in_potassium']}% | Zn={s_last['soils_deficient_in_zinc']}%")

    # 5. Live RL Feedback Verification (Online partial_fit on user/expert confirmed crop)
    fb = args.feedback
    if interactive and fb is None:
        fb_in = input("\n[Live RL Feedback] Enter confirmed crop name (e.g. rice, maize) to test online RL learning, or press Enter to skip: ").strip()
        fb = fb_in if fb_in else None

    if fb:
        fb_low = fb.strip().lower()
        if fb_low in cr_bundle["classes"]:
            fb_idx = cr_bundle["classes"].index(fb_low)
            pred_before = cr_bundle["classes"][int(np.argmax(mlp_probs))]
            reward = 1.0 if pred_before == fb_low else -1.0
            prob_before = float(mlp_probs[fb_idx])
            cr_bundle["mlp_rl"].partial_fit(x_scaled, [fb_idx], classes=np.arange(len(cr_bundle["classes"])))
            prob_after = float(cr_bundle["mlp_rl"].predict_proba(x_scaled)[0][fb_idx])
            print(f"\n[RL Online Update] Predicted={pred_before}, True={fb_low}, Reward={reward:+.1f}")
            print(f"  MLP Policy probability for '{fb_low}': {prob_before * 100:.2f}% -> {prob_after * 100:.2f}% after RL update!")
            if args.save_rl:
                joblib.dump(cr_bundle, MODELS_DIR / "crop_recommendation_rl_bundle.joblib", compress=3)
                print("  Saved updated RL bundle to models/crop_recommendation_rl_bundle.joblib")
        else:
            print(f"\n[RL Feedback skipped] '{fb}' not in 22-crop label set: {cr_bundle['classes']}")


if __name__ == "__main__":
    main()
