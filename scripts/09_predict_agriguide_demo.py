"""End-to-end AgriGuide AI inference & RL online verification using saved models."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "clean data"
MODELS_DIR = ROOT / "models"


def run_demo() -> None:
    cr_bundle = joblib.load(MODELS_DIR / "crop_recommendation_rl_bundle.joblib")
    ind_bundle = joblib.load(MODELS_DIR / "india_district_crop_rl_bundle.joblib")
    prod_bundle = joblib.load(MODELS_DIR / "india_production_rl_bundle.joblib")

    # Sample farmer input (e.g., Mandya district, Karnataka, Kharif)
    state_name = "Karnataka"
    district_name = "Mandya"
    season = "Kharif"
    area_ha = 2.0

    # 1. Lab Crop Recommendation RL Prediction
    soil_weather = np.array([[85.0, 48.0, 42.0, 24.5, 81.0, 6.4, 215.0]])
    sw_scaled = cr_bundle["scaler"].transform(soil_weather)
    cr_probs = cr_bundle["rf_rl"].predict_proba(sw_scaled)[0]
    top3_idx = np.argsort(cr_probs)[-3:][::-1]
    print("=== 1. Soil-Climate RL Crop Recommendation (Top-3) ===")
    for idx in top3_idx:
        print(f"  - {cr_bundle['classes'][idx]}: prob={cr_probs[idx]:.4f}")

    # 2. India District Suitability RL Prediction (using district soil + climate row)
    ind_df = pd.read_csv(CLEAN_DIR / "github_india_district_crop_1997_2015_clean.csv")
    row = ind_df[(ind_df["state"] == state_name) & (ind_df["district"] == district_name) & (ind_df["season"] == season)].iloc[-1]
    soil_cols = [c for c in ind_df.columns if c.startswith("soil_") and c.endswith("_0_30cm")]
    clim_cols = [
        "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct", "rainfall_mm",
        "rain_days_proxy_mm_per_day", "solar_mj_m2_day", "wind_m_s",
        "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct", "elevation_m",
    ]
    season_vec = [1.0 if f"season_{season}" == s else 0.0 for s in ind_bundle["features"] if s.startswith("season_")]
    x_ind = np.array([row[soil_cols + clim_cols].to_numpy(dtype=float).tolist() + season_vec])
    ind_probs = ind_bundle["rf_rl"].predict_proba(x_ind)[0]
    top3_ind = np.argsort(ind_probs)[-3:][::-1]
    print(f"\n=== 2. India District RL Crop Suitability ({district_name}, {state_name}, {season}) ===")
    for idx in top3_ind:
        print(f"  - {ind_bundle['classes'][idx]}: prob={ind_probs[idx]:.4f}")

    # 3. Production & MSP Return Estimate for top recommended crop
    top_crop = ind_bundle["classes"][top3_ind[0]]
    sample_prod = pd.DataFrame([{
        "State": state_name,
        "District": district_name,
        "Crop": top_crop,
        "Season": season,
        "District_Crop": f"{district_name}__{top_crop}",
        "District_Crop_Season": f"{district_name}__{top_crop}__{season}",
        "State_Crop_Season": f"{state_name}__{top_crop}__{season}",
        "Year_Start": 2020,
        "Area": area_ha,
        "Log_Area": np.log1p(area_ha),
    }])
    x_base = prod_bundle["pre"].transform(sample_prod[prod_bundle["feat_cols"]])
    ym = prod_bundle["yield_prior_maps"]
    y_est = (
        ym["dcs"].get(sample_prod["District_Crop_Season"].iloc[0])
        or ym["dc"].get(sample_prod["District_Crop"].iloc[0])
        or ym["c"].get(top_crop)
        or ym["g"]
    )
    ep = float(y_est) * area_ha
    x_prod = np.column_stack([x_base, [ep], [np.log1p(max(ep, 0))]])
    pred_tonnes = float(prod_bundle["et_rl"].predict(x_prod)[0])

    msp_df = pd.read_csv(CLEAN_DIR / "indianagri_msp_prices_clean.csv")
    latest_msp = msp_df[msp_df["commodity_name"].str.contains("Paddy|Rice|Maize|Wheat", case=False, na=False)].sort_values("period").tail(2)

    gw_df = pd.read_csv(CLEAN_DIR / "anuvaad_groundwater_clean.csv")
    gw_sub = gw_df[(gw_df["state_name"] == state_name) & (gw_df["district_name"] == district_name)].dropna(subset=["domain_level"]).tail(1)

    imd_df = pd.read_csv(CLEAN_DIR / "rainfall_districtwise_daily_imd_clean.csv")
    imd_sub = imd_df[(imd_df["state_name"] == state_name) & (imd_df["district_name"] == district_name)].tail(1)

    print(f"\n=== 3. Production & Advisory Context ({top_crop}, {area_ha} ha) ===")
    print(f"  - Predicted Production ({area_ha} ha): {pred_tonnes:.2f} tonnes ({pred_tonnes * 10:.1f} quintals)")
    if not latest_msp.empty:
        print("  - Reference Latest MSP (INR/qtl):")
        for _, m in latest_msp.iterrows():
            print(f"    * {m['commodity_name']} ({m['period']}): Rs {m['value']:,.0f}/qtl")
    if not gw_sub.empty:
        print(f"  - Latest Groundwater Domain Level ({int(gw_sub['year'].iloc[0])}): {gw_sub['domain_level'].iloc[0]} m")
    if not imd_sub.empty:
        print(f"  - Latest IMD Cumulative Rainfall ({imd_sub['date'].iloc[0]}): {imd_sub['cumulative_actual_mm'].iloc[0]} mm (Category: {imd_sub['cumulative_category'].iloc[0]})")

    print("\nALL 3 SAVED RL BUNDLES VERIFIED END-TO-END!")


if __name__ == "__main__":
    run_demo()
