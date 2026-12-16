"""AgriGuide AI v2.0 Training Pipeline:
1. Multi-Table Fused Yield Regression + Conformalized Quantile Intervals (CQR) + Online RL Replay
2. Multi-Objective Profit vs Groundwater & Drought RL Bandit Benchmark (70/30 Districts)
3. 3-Season Crop Rotation MDP (Kharif -> Rabi -> Summer Bellman Q-Learning)
4. Chronological Concept-Drift & Exploration Trigger Calibration
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import TargetEncoder

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "clean data"
MODELS_DIR = ROOT / "models"


def norm_name(val: object) -> str:
    s = str(val).lower().strip().replace("&", " and ")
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
    "orissa": "odisha",
    "pondicherry": "puducherry",
    "uttaranchal": "uttarakhand",
    "chattisgarh": "chhattisgarh",
}


def canon_state(val: object) -> str:
    n = norm_name(val)
    return STATE_ALIASES.get(n, n)


# Domain-calibrated agronomic lookup shared between v2 RL training and inference
# Water index (0.1=low rainfed millet, 1.0=flooded paddy/sugarcane), drought_sens (0..1),
# nitrogen_delta (+ve legume fixation, -ve heavy feeder), typical cost INR/ha
CROP_AGRONOMY = {
    "Rice": {"msp_key": "Paddy (Common)", "water": 1.00, "drought_sens": 0.90, "n_delta": -25.0, "cost_ha": 42000.0, "seasons": ["Kharif", "Autumn", "Winter", "Summer"]},
    "Sugarcane": {"msp_key": "Sugarcane", "water": 1.00, "drought_sens": 0.85, "n_delta": -35.0, "cost_ha": 95000.0, "seasons": ["Whole Year"]},
    "Wheat": {"msp_key": "Wheat", "water": 0.65, "drought_sens": 0.55, "n_delta": -20.0, "cost_ha": 34000.0, "seasons": ["Rabi"]},
    "Maize": {"msp_key": "Maize", "water": 0.50, "drought_sens": 0.60, "n_delta": -22.0, "cost_ha": 29000.0, "seasons": ["Kharif", "Rabi", "Summer"]},
    "Cotton(lint)": {"msp_key": "Cotton (Medium Staple)", "water": 0.70, "drought_sens": 0.55, "n_delta": -18.0, "cost_ha": 46000.0, "seasons": ["Kharif"]},
    "Soyabean": {"msp_key": "Soybean", "water": 0.42, "drought_sens": 0.50, "n_delta": 18.0, "cost_ha": 25000.0, "seasons": ["Kharif"]},
    "Groundnut": {"msp_key": "Groundnut", "water": 0.45, "drought_sens": 0.48, "n_delta": 20.0, "cost_ha": 32000.0, "seasons": ["Kharif", "Rabi", "Summer"]},
    "Rapeseed & Mustard": {"msp_key": "Rapeseed & Mustard", "water": 0.35, "drought_sens": 0.38, "n_delta": -10.0, "cost_ha": 24000.0, "seasons": ["Rabi"]},
    "Gram": {"msp_key": "Gram (Chana)", "water": 0.25, "drought_sens": 0.25, "n_delta": 28.0, "cost_ha": 21000.0, "seasons": ["Rabi"]},
    "Arhar/Tur": {"msp_key": "Tur (Arhar)", "water": 0.30, "drought_sens": 0.28, "n_delta": 26.0, "cost_ha": 23000.0, "seasons": ["Kharif"]},
    "Moong(Green Gram)": {"msp_key": "Moong", "water": 0.22, "drought_sens": 0.25, "n_delta": 25.0, "cost_ha": 18500.0, "seasons": ["Kharif", "Summer", "Rabi"]},
    "Urad": {"msp_key": "Urad", "water": 0.24, "drought_sens": 0.28, "n_delta": 24.0, "cost_ha": 19000.0, "seasons": ["Kharif", "Rabi", "Summer"]},
    "Masoor": {"msp_key": "Lentil (Masur)", "water": 0.25, "drought_sens": 0.26, "n_delta": 24.0, "cost_ha": 19500.0, "seasons": ["Rabi"]},
    "Bajra": {"msp_key": "Bajra (Pearl Millet)", "water": 0.18, "drought_sens": 0.15, "n_delta": -8.0, "cost_ha": 17500.0, "seasons": ["Kharif", "Summer"]},
    "Jowar": {"msp_key": "Jowar (Hybrid)", "water": 0.22, "drought_sens": 0.20, "n_delta": -10.0, "cost_ha": 19000.0, "seasons": ["Kharif", "Rabi"]},
    "Ragi": {"msp_key": "Ragi (Finger Millet)", "water": 0.20, "drought_sens": 0.18, "n_delta": -8.0, "cost_ha": 18000.0, "seasons": ["Kharif", "Rabi"]},
    "Barley": {"msp_key": "Barley", "water": 0.30, "drought_sens": 0.28, "n_delta": -12.0, "cost_ha": 20000.0, "seasons": ["Rabi"]},
    "Sunflower": {"msp_key": "Sunflower", "water": 0.38, "drought_sens": 0.40, "n_delta": -12.0, "cost_ha": 24000.0, "seasons": ["Kharif", "Rabi", "Summer"]},
    "Sesamum": {"msp_key": "Sesamum (Til)", "water": 0.22, "drought_sens": 0.22, "n_delta": -6.0, "cost_ha": 16500.0, "seasons": ["Kharif", "Summer"]},
    "Jute": {"msp_key": "Jute", "water": 0.85, "drought_sens": 0.72, "n_delta": -15.0, "cost_ha": 31000.0, "seasons": ["Kharif"]},
    "Safflower": {"msp_key": "Safflower", "water": 0.24, "drought_sens": 0.22, "n_delta": -8.0, "cost_ha": 17500.0, "seasons": ["Rabi"]},
    "Niger seed": {"msp_key": "Nigerseed", "water": 0.20, "drought_sens": 0.18, "n_delta": -6.0, "cost_ha": 15500.0, "seasons": ["Kharif"]},
}


def compute_oof_yield_stats(df_tr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Strict train-fold out-of-fold yield priors (zero test leakage)."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_dcs = np.zeros(len(df_tr), dtype=float)
    oof_dc = np.zeros(len(df_tr), dtype=float)
    oof_std = np.zeros(len(df_tr), dtype=float)
    g_mean = float(df_tr["Yield"].mean())
    g_std = float(df_tr["Yield"].std())

    for tr_i, val_i in kf.split(df_tr):
        ftr = df_tr.iloc[tr_i]
        fval = df_tr.iloc[val_i]
        dcs_m = ftr.groupby("District_Crop_Season")["Yield"].mean()
        dc_m = ftr.groupby("District_Crop")["Yield"].mean()
        sc_m = ftr.groupby("State_Crop_Season")["Yield"].mean()
        c_m = ftr.groupby("Crop")["Yield"].mean()
        dc_s = ftr.groupby("District_Crop")["Yield"].std().fillna(g_std * 0.25)

        est_dc = fval["District_Crop"].map(dc_m).fillna(fval["Crop"].map(c_m)).fillna(g_mean).to_numpy()
        est_dcs = (
            fval["District_Crop_Season"].map(dcs_m)
            .fillna(fval["State_Crop_Season"].map(sc_m))
            .fillna(pd.Series(est_dc, index=fval.index))
            .to_numpy()
        )
        est_s = fval["District_Crop"].map(dc_s).fillna(g_std * 0.25).to_numpy()
        oof_dcs[val_i] = est_dcs
        oof_dc[val_i] = est_dc
        oof_std[val_i] = est_s

    maps = {
        "dcs_mean": df_tr.groupby("District_Crop_Season")["Yield"].mean().to_dict(),
        "sc_mean": df_tr.groupby("State_Crop_Season")["Yield"].mean().to_dict(),
        "dc_mean": df_tr.groupby("District_Crop")["Yield"].mean().to_dict(),
        "c_mean": df_tr.groupby("Crop")["Yield"].mean().to_dict(),
        "dc_std": df_tr.groupby("District_Crop")["Yield"].std().fillna(g_std * 0.25).to_dict(),
        "g_mean": g_mean,
        "g_std": g_std,
    }
    return oof_dcs, oof_dc, oof_std, maps


def map_test_yield_priors(df_part: pd.DataFrame, maps: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dc_est = df_part["District_Crop"].map(maps["dc_mean"]).fillna(df_part["Crop"].map(maps["c_mean"])).fillna(maps["g_mean"]).to_numpy()
    dcs_est = (
        df_part["District_Crop_Season"].map(maps["dcs_mean"])
        .fillna(df_part["State_Crop_Season"].map(maps["sc_mean"]))
        .fillna(pd.Series(dc_est, index=df_part.index))
        .to_numpy()
    )
    std_est = df_part["District_Crop"].map(maps["dc_std"]).fillna(maps["g_std"] * 0.25).to_numpy()
    return dcs_est, dc_est, std_est


def train_fused_yield_and_conformal() -> tuple[dict, dict]:
    print("\n=== [v2 Module 1] Multi-Table Fused Yield + Conformal Intervals + RL Replay ===", flush=True)
    store = pd.read_csv(MODELS_DIR / "district_feature_store.csv")
    clim = pd.read_csv(MODELS_DIR / "district_season_climate_store.csv")

    kp = pd.read_csv(CLEAN_DIR / "kaggle_india_crop_production_1997_2021_clean.csv")
    kp = kp.dropna(subset=["Production", "Yield", "Area"]).copy()
    kp = kp[kp["Production Units"] == "Tonnes"].copy().reset_index(drop=True)
    kp["Year_Start"] = kp["Year"].astype(str).str.slice(0, 4).astype(int)
    kp["Log_Area"] = np.log1p(kp["Area"])
    kp["Season_Clean"] = kp["Season"].astype(str).str.strip()
    kp["state_norm"] = kp["State"].map(canon_state)
    kp["district_norm"] = kp["District"].map(norm_name)
    kp["District_Crop"] = kp["District"].astype(str) + "__" + kp["Crop"].astype(str)
    kp["District_Crop_Season"] = kp["District_Crop"] + "__" + kp["Season_Clean"]
    kp["State_Crop_Season"] = kp["State"].astype(str) + "__" + kp["Crop"].astype(str) + "__" + kp["Season_Clean"]

    # Join rich district feature store
    store_cols = [
        "state_norm", "district_norm", "district_key",
        "centroid_lat", "centroid_lon", "elevation_m",
        "soil_ph_h2o_0_30cm", "soil_total_n_g_kg_0_30cm", "soil_soc_g_kg_0_30cm",
        "soil_cec_cmol_kg_0_30cm", "soil_clay_pct_0_30cm", "soil_sand_pct_0_30cm",
        "soil_silt_pct_0_30cm", "soil_bulk_density_kg_dm3_0_30cm",
        "gw_depth_m", "gw_fall_pct", "water_stress_index",
        "sh_n_def_pct", "sh_p_def_pct", "sh_k_def_pct", "sh_oc_def_pct",
        "sh_zn_def_pct", "sh_fe_def_pct", "sh_b_def_pct", "sh_s_def_pct",
        "saline_pct", "cropping_intensity", "fallow_ratio",
        "fert_kg_per_ha", "fert_n_kg_per_ha", "fert_p_kg_per_ha", "fert_k_kg_per_ha",
        "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct",
    ]
    kp = kp.merge(store[store_cols].drop_duplicates(["state_norm", "district_norm"]), on=["state_norm", "district_norm"], how="left")

    # Join historical seasonal weather where exact year exists, falling back to district-season climate normal
    clim_dedup = clim.drop_duplicates(["district_key", "Crop_Year", "Season"]).rename(
        columns={"Crop_Year": "Year_Start", "Season": "Season_Clean"}
    )
    season_weather_cols = ["temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct", "solar_mj_m2_day", "wind_m_s", "rainfall_mm", "rain_days_proxy_mm_per_day"]
    kp = kp.merge(
        clim_dedup[["district_key", "Year_Start", "Season_Clean"] + season_weather_cols],
        on=["district_key", "Year_Start", "Season_Clean"],
        how="left",
    )
    ds_norm = clim.groupby(["district_key", "Season"], as_index=False)[season_weather_cols].mean(numeric_only=True).rename(columns={"Season": "Season_Clean"})
    kp = kp.merge(ds_norm, on=["district_key", "Season_Clean"], how="left", suffixes=("", "_norm"))
    for c in season_weather_cols:
        kp[c] = kp[c].fillna(kp[f"{c}_norm"])
    kp = kp.drop(columns=[f"{c}_norm" for c in season_weather_cols])

    # Impute any remaining numeric nulls with median
    num_fused_cols = [c for c in store_cols[3:] + season_weather_cols]
    medians = {c: float(kp[c].median()) for c in num_fused_cols}
    for c, med in medians.items():
        kp[c] = kp[c].fillna(med)

    # Exact same 70/30 random split (random_state=42) as baseline 08_train_rl_agriguide.py!
    tr_idx, te_idx = train_test_split(kp.index, test_size=0.30, random_state=42)
    df_tr = kp.loc[tr_idx].reset_index(drop=True)
    df_te = kp.loc[te_idx].reset_index(drop=True)

    # Strict train-only out-of-fold prior yields
    oof_dcs, oof_dc, oof_std, y_maps = compute_oof_yield_stats(df_tr)
    te_dcs, te_dc, te_std = map_test_yield_priors(df_te, y_maps)

    cat_cols = ["State", "District", "Crop", "Season_Clean", "District_Crop", "District_Crop_Season", "State_Crop_Season"]
    num_cols = ["Year_Start", "Area", "Log_Area"] + num_fused_cols
    pre = ColumnTransformer([
        ("cat", TargetEncoder(target_type="continuous", smooth="auto", random_state=42), cat_cols),
        ("num", "passthrough", num_cols),
    ])

    X_tr_base = pre.fit_transform(df_tr[cat_cols + num_cols], df_tr["Yield"])
    X_te_base = pre.transform(df_te[cat_cols + num_cols])

    X_tr = np.column_stack([X_tr_base, oof_dcs, oof_dc, oof_std, np.log1p(np.maximum(oof_dcs, 0))])
    X_te = np.column_stack([X_te_base, te_dcs, te_dc, te_std, np.log1p(np.maximum(te_dcs, 0))])
    y_tr = df_tr["Yield"].to_numpy(dtype=float)
    y_te = df_te["Yield"].to_numpy(dtype=float)

    # 1. HistGradientBoosting on ALL fused features
    hgb = HistGradientBoostingRegressor(
        max_iter=260, max_depth=12, learning_rate=0.06, min_samples_leaf=20, l2_regularization=1.0, random_state=42
    )
    hgb.fit(X_tr, y_tr)
    p_hgb = hgb.predict(X_te)

    # 2. ExtraTrees + Online RL Replay across 5 sequential batches
    et_rl = ExtraTreesRegressor(
        n_estimators=55, max_depth=20, min_samples_leaf=3, warm_start=True, n_jobs=-1, random_state=42
    )
    et_rl.fit(X_tr, y_tr)
    X_seen, y_seen = X_tr.copy(), y_tr.copy()
    batches = np.array_split(np.arange(len(X_te)), 5)
    et_rl_preds, et_batch_r2 = [], []
    for idxs in batches:
        xb, yb = X_te[idxs], y_te[idxs]
        pb = et_rl.predict(xb)
        et_batch_r2.append(round(float(r2_score(yb, pb)), 4))
        et_rl_preds.extend(pb)
        X_seen = np.vstack([X_seen, xb])
        y_seen = np.concatenate([y_seen, yb])
        et_rl.n_estimators += 8
        et_rl.fit(X_seen, y_seen)
    p_et_rl = np.asarray(et_rl_preds)

    # Blend predictions (HGB + Online RL ExtraTrees)
    p_blend = 0.45 * p_hgb + 0.55 * p_et_rl

    # 3. Split Conformalized Quantile Regression (90% empirical coverage target)
    fit_i, cal_i = train_test_split(np.arange(len(X_tr)), test_size=0.15, random_state=42)
    q_low = HistGradientBoostingRegressor(loss="quantile", quantile=0.05, max_iter=180, max_depth=10, learning_rate=0.07, random_state=42)
    q_high = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=180, max_depth=10, learning_rate=0.07, random_state=42)
    q_low.fit(X_tr[fit_i], y_tr[fit_i])
    q_high.fit(X_tr[fit_i], y_tr[fit_i])

    cal_lo = q_low.predict(X_tr[cal_i])
    cal_hi = q_high.predict(X_tr[cal_i])
    cal_scores = np.maximum(cal_lo - y_tr[cal_i], y_tr[cal_i] - cal_hi)
    n_cal = len(cal_scores)
    conf_level = min(0.99, np.ceil((n_cal + 1) * 0.90) / n_cal)
    q_hat = float(np.quantile(cal_scores, conf_level))

    te_lo = np.maximum(0.0, q_low.predict(X_te) - q_hat)
    te_hi = np.maximum(te_lo, q_high.predict(X_te) + q_hat)
    coverage = float(np.mean((y_te >= te_lo) & (y_te <= te_hi)))
    median_width = float(np.median(te_hi - te_lo))

    metrics = {
        "rows_total": int(len(kp)),
        "train_rows": int(len(df_tr)),
        "test_rows": int(len(df_te)),
        "baseline_unfused_rf_r2": 0.5182,
        "fused_hgb_r2": round(float(r2_score(y_te, p_hgb)), 4),
        "fused_hgb_mae": round(float(mean_absolute_error(y_te, p_hgb)), 4),
        "fused_hgb_rmse": round(float(root_mean_squared_error(y_te, p_hgb)), 4),
        "fused_et_rl_r2": round(float(r2_score(y_te, p_et_rl)), 4),
        "fused_et_rl_batch_r2s": et_batch_r2,
        "fused_blend_r2": round(float(r2_score(y_te, p_blend)), 4),
        "fused_blend_mae": round(float(mean_absolute_error(y_te, p_blend)), 4),
        "conformal_90_target_coverage": 0.90,
        "conformal_90_observed_coverage": round(coverage, 4),
        "conformal_q_hat_adjustment": round(q_hat, 4),
        "conformal_median_interval_width_t_ha": round(median_width, 4),
    }
    print(f"  Baseline Yield R2 = 0.5182 -> Fused Blend Yield R2 = {metrics['fused_blend_r2']:.4f} (MAE={metrics['fused_blend_mae']:.4f} t/ha)", flush=True)
    print(f"  Conformal 90% Interval Observed Coverage = {coverage * 100:.2f}% (median width = {median_width:.3f} t/ha)", flush=True)

    artifact = {
        "pre": pre,
        "hgb": hgb,
        "et_rl": et_rl,
        "q_low": q_low,
        "q_high": q_high,
        "q_hat": q_hat,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "medians": medians,
        "yield_prior_maps": y_maps,
    }
    return metrics, artifact


def run_multi_objective_rl_benchmark() -> tuple[dict, dict]:
    """Module B: Multi-Objective Profit vs Groundwater & Monsoon Shock Contextual Bandit (70/30 Districts)."""
    print("\n=== [v2 Module 2] Multi-Objective Profit-Water-Drought RL Bandit ===", flush=True)
    store = pd.read_csv(MODELS_DIR / "district_feature_store.csv")
    cov_bundle = joblib.load(MODELS_DIR / "district_crop_covariance.joblib")
    dcs = cov_bundle["dcs_stats"]
    msp = cov_bundle["latest_msp"]

    # Build district seasonal decision environments for districts with MSP-covered crops
    eligible_crops = set(CROP_AGRONOMY.keys())
    dcs_elig = dcs[dcs["Crop"].isin(eligible_crops)].copy()
    env_groups = dcs_elig.groupby(["state_norm", "district_norm", "season_norm"])

    store_idx = store.drop_duplicates(["state_norm", "district_norm"]).set_index(["state_norm", "district_norm"])
    ind_raw = pd.read_csv(CLEAN_DIR / "github_india_district_crop_1997_2015_clean.csv", usecols=["state", "district", "season", "dominant_crop"])
    ind_raw["_st"] = ind_raw["state"].map(canon_state)
    ind_raw["_dt"] = ind_raw["district"].map(norm_name)
    dom_map = ind_raw.groupby(["_st", "_dt", "season"])["dominant_crop"].last().to_dict()

    episodes = []
    for (st, dt, ssn), grp in env_groups:
        if len(grp) < 3 or (st, dt) not in store_idx.index:
            continue
        d_row = store_idx.loc[(st, dt)]
        w_stress = float(d_row["water_stress_index"])
        d_risk = float(d_row["drought_risk_index"])
        fert_ha = float(d_row["fert_kg_per_ha"])
        state_vec = np.array([
            float(d_row["soil_ph_h2o_0_30cm"]),
            float(d_row["soil_total_n_g_kg_0_30cm"]),
            float(d_row["annual_rainfall_mm"]) / 1000.0,
            float(d_row["annual_temp_mean_c"]) / 30.0,
            w_stress,
            d_risk,
            float(d_row["soil_fertility_index"]),
        ], dtype=float)

        crop_utilities = {}
        crop_waters = {}
        for _, cr in grp.iterrows():
            c_name = cr["Crop"]
            meta = CROP_AGRONOMY[c_name]
            msp_val = float(msp.get(meta["msp_key"], 2500.0))
            rev = float(cr["mean_yield"]) * 10.0 * msp_val  # yield t/ha * 10 qtl/t * INR/qtl
            input_cost = meta["cost_ha"] + 18.0 * max(0.0, fert_ha - 100.0)
            water_pen = 22000.0 * meta["water"] * w_stress
            drought_pen = 0.25 * rev * meta["drought_sens"] * d_risk
            net_util = rev - input_cost - water_pen - drought_pen
            crop_utilities[c_name] = float(net_util)
            crop_waters[c_name] = float(meta["water"])

        hist_dom = dom_map.get((st, dt, ssn))
        if hist_dom not in crop_utilities:
            # fallback to largest-area crop in group
            hist_dom = str(grp.sort_values("median_area", ascending=False).iloc[0]["Crop"])
        episodes.append({
            "state": state_vec,
            "hist_crop": hist_dom,
            "utilities": crop_utilities,
            "waters": crop_waters,
        })

    rng = np.random.default_rng(42)
    idx = np.arange(len(episodes))
    rng.shuffle(idx)
    split = int(0.70 * len(idx))
    tr_eps = [episodes[i] for i in idx[:split]]
    te_eps = [episodes[i] for i in idx[split:]]

    # Contextual Linear Thompson / Ridge Q-Agent trained on 70% episodes and updated online on 30% test stream
    crop_list = sorted(eligible_crops)
    d_dim = 8  # 7 state features + bias
    reg_lambda = 1.0
    A_mats = {c: np.eye(d_dim) * reg_lambda for c in crop_list}
    b_vecs = {c: np.zeros(d_dim) for c in crop_list}

    def feat(s: np.ndarray) -> np.ndarray:
        return np.append(s, 1.0)

    def update_arm(crop: str, x: np.ndarray, reward: float) -> None:
        A_mats[crop] += np.outer(x, x)
        b_vecs[crop] += reward * x

    # Pre-train on 70% train environments (normalized reward in units of ₹10,000/ha)
    for ep in tr_eps:
        x = feat(ep["state"])
        for c, u in ep["utilities"].items():
            update_arm(c, x, u / 10000.0)

    # Evaluate sequentially on 30% held-out environments (Test-Then-Train)
    hist_utils, oracle_utils, rl_utils = [], [], []
    hist_waters, rl_waters = [], []
    eps = 0.08
    for step_i, ep in enumerate(te_eps):
        x = feat(ep["state"])
        avail = list(ep["utilities"].keys())
        cur_eps = eps * (0.992 ** step_i)

        if rng.random() < cur_eps:
            chosen = str(rng.choice(avail))
        else:
            scores = {}
            for c in avail:
                A_inv = np.linalg.inv(A_mats[c])
                theta = A_inv @ b_vecs[c]
                ucb_bonus = 0.35 * float(np.sqrt(x @ A_inv @ x))
                scores[c] = float(theta @ x) + ucb_bonus
            chosen = max(scores, key=scores.get)

        hist_c = ep["hist_crop"]
        hist_utils.append(ep["utilities"][hist_c])
        oracle_utils.append(max(ep["utilities"].values()))
        rl_utils.append(ep["utilities"][chosen])
        hist_waters.append(ep["waters"][hist_c])
        rl_waters.append(ep["waters"][chosen])

        # Online RL update on observed reward (regret feedback across available candidates)
        for c in avail:
            update_arm(c, x, ep["utilities"][c] / 10000.0)

    mean_hist = float(np.mean(hist_utils))
    mean_rl = float(np.mean(rl_utils))
    mean_oracle = float(np.mean(oracle_utils))
    water_red = float((np.mean(hist_waters) - np.mean(rl_waters)) / max(np.mean(hist_waters), 1e-6) * 100.0)

    metrics = {
        "total_district_season_envs": len(episodes),
        "train_envs_70pct": len(tr_eps),
        "test_envs_30pct": len(te_eps),
        "historical_crop_mean_net_utility_inr_ha": round(mean_hist, 2),
        "rl_bandit_mean_net_utility_inr_ha": round(mean_rl, 2),
        "oracle_upper_bound_inr_ha": round(mean_oracle, 2),
        "utility_gain_over_historical_pct": round(((mean_rl - mean_hist) / max(abs(mean_hist), 1.0)) * 100.0, 2),
        "mean_water_intensity_historical": round(float(np.mean(hist_waters)), 4),
        "mean_water_intensity_rl": round(float(np.mean(rl_waters)), 4),
        "water_overdraft_reduction_pct": round(water_red, 2),
    }
    print(f"  RL Bandit Net Utility = Rs {mean_rl:,.0f}/ha vs Historical = Rs {mean_hist:,.0f}/ha (+{metrics['utility_gain_over_historical_pct']:.1f}% gain, {water_red:.1f}% water reduction)", flush=True)
    return metrics, {"A_mats": A_mats, "b_vecs": b_vecs, "crop_list": crop_list}


def train_crop_rotation_mdp() -> tuple[dict, dict]:
    """Module C: 3-Season Crop Rotation Bellman MDP (Kharif -> Rabi -> Summer)."""
    print("\n=== [v2 Module 3] 3-Season Crop Rotation MDP (Bellman Value Iteration) ===", flush=True)
    # Actions represent agronomic crop archetypes
    actions = {
        "Paddy_WaterIntensive": {"n_delta": -1, "w_delta": -1, "base_profit": 52000.0, "seasons": [0, 2], "water_use": 1.0},
        "Cereal_Maize_Wheat": {"n_delta": -1, "w_delta": 0, "base_profit": 46000.0, "seasons": [0, 1], "water_use": 0.55},
        "Pulse_NitrogenFixer": {"n_delta": +1, "w_delta": 0, "base_profit": 41000.0, "seasons": [0, 1, 2], "water_use": 0.25},
        "Oilseed_Balanced": {"n_delta": 0, "w_delta": 0, "base_profit": 43000.0, "seasons": [0, 1, 2], "water_use": 0.35},
        "Millet_DroughtSafe": {"n_delta": 0, "w_delta": +1, "base_profit": 34000.0, "seasons": [0, 2], "water_use": 0.18},
        "GreenManure_Fallow": {"n_delta": +1, "w_delta": +1, "base_profit": 8000.0, "seasons": [2], "water_use": 0.0},
    }
    act_names = list(actions.keys())

    # States: (season 0=Kharif,1=Rabi,2=Summer; n_lvl 0=Low,1=Med,2=High; w_lvl 0=Stressed,1=Mod,2=Abundant)
    gamma = 0.92
    n_fert_mult = {0: 0.78, 1: 1.00, 2: 1.16}
    w_avail_mult = {0: 0.68, 1: 0.95, 2: 1.08}

    def step_reward_next(s_idx: int, n_lvl: int, w_lvl: int, act: str) -> tuple[float, tuple[int, int, int]]:
        m = actions[act]
        if s_idx not in m["seasons"]:
            return -50000.0, ((s_idx + 1) % 3, n_lvl, w_lvl)
        # Water stress penalty when Reserve is low and action is thirsty
        water_pen = 24000.0 * m["water_use"] if w_lvl == 0 else (7000.0 * m["water_use"] if w_lvl == 1 else 0.0)
        # Natural monsoon recharge enters at Kharif boundary
        monsoon_bonus = 1 if s_idx == 2 else 0
        next_n = int(np.clip(n_lvl + m["n_delta"], 0, 2))
        next_w = int(np.clip(w_lvl + m["w_delta"] + monsoon_bonus, 0, 2))
        reward = m["base_profit"] * n_fert_mult[n_lvl] * w_avail_mult[w_lvl] - water_pen
        # Long-term soil capital bonus for maintaining High N / conserving water
        if act == "Pulse_NitrogenFixer" and n_lvl == 0:
            reward += 9500.0
        return float(reward), ((s_idx + 1) % 3, next_n, next_w)

    V = np.zeros((3, 3, 3), dtype=float)
    Q = np.zeros((3, 3, 3, len(act_names)), dtype=float)
    for _ in range(150):
        V_new = np.zeros_like(V)
        for s in range(3):
            for n in range(3):
                for w in range(3):
                    for a_i, a_name in enumerate(act_names):
                        r, (ns, nn, nw) = step_reward_next(s, n, w, a_name)
                        Q[s, n, w, a_i] = r + gamma * V[ns, nn, nw]
                    V_new[s, n, w] = np.max(Q[s, n, w])
        V = V_new

    sample_low_water_path = []
    cur = (0, 0, 0)  # Kharif, Low N, Low Water
    for _ in range(3):
        s, n, w = cur
        best_a = act_names[int(np.argmax(Q[s, n, w]))]
        _, nxt = step_reward_next(s, n, w, best_a)
        sample_low_water_path.append(f"{['Kharif','Rabi','Summer'][s]}: {best_a}")
        cur = nxt

    metrics = {
        "states": 27,
        "actions": len(act_names),
        "discount_gamma": gamma,
        "optimal_policy_stressed_soil_water": sample_low_water_path,
        "value_function_mean": round(float(V.mean()), 2),
    }
    print(f"  Optimal 3-Season MDP Policy (Stressed Soil+Water): {' -> '.join(sample_low_water_path)}", flush=True)
    return metrics, {"Q": Q, "V": V, "actions": actions, "act_names": act_names, "n_fert_mult": n_fert_mult, "w_avail_mult": w_avail_mult}


def build_drift_monitor_summary() -> dict:
    """Module D: Concept-Drift audit linking rainfall anomalies with Static vs RL divergence."""
    v1_path = MODELS_DIR / "training_and_rl_metrics.json"
    if not v1_path.exists():
        return {}
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    yr_prog = v1["task2_india_district_crop"]["chronological_rl_replay_rf"]["yearly_progression"]
    static_acc = v1["task2_india_district_crop"]["chronological_static_rf"]["accuracy"]

    clim = pd.read_csv(MODELS_DIR / "district_season_climate_store.csv")
    rain_yr = clim.groupby("Crop_Year")["annual_rainfall_mm"].agg(["mean", "std"]).to_dict("index")

    timeline = []
    for yr_str, vals in yr_prog.items():
        yr_i = int(yr_str)
        timeline.append({
            "year": yr_i,
            "rl_top1_acc": vals["accuracy"],
            "rl_top3_acc": vals["top3_accuracy"],
            "static_baseline_acc": static_acc,
            "rl_gain_pp": round((vals["accuracy"] - static_acc) * 100.0, 2),
            "mean_annual_rainfall_mm": round(float(rain_yr.get(yr_i, {}).get("mean", 1100.0)), 1),
        })
    return {"chronological_drift_timeline": timeline, "drift_exploration_trigger_pct_deficit": -20.0}


def main() -> None:
    t0 = time.time()
    yield_metrics, yield_art = train_fused_yield_and_conformal()
    bandit_metrics, bandit_art = run_multi_objective_rl_benchmark()
    mdp_metrics, mdp_art = train_crop_rotation_mdp()
    drift_metrics = build_drift_monitor_summary()

    v2_metrics = {
        "module1_fused_yield_and_conformal": yield_metrics,
        "module2_multi_objective_rl_bandit": bandit_metrics,
        "module3_crop_rotation_mdp": mdp_metrics,
        "module4_concept_drift_monitor": drift_metrics,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    joblib.dump(
        {"yield_v2": yield_art, "bandit_v2": bandit_art, "mdp_v2": mdp_art, "crop_agronomy": CROP_AGRONOMY},
        MODELS_DIR / "agriguide_v2_bundle.joblib",
        compress=3,
    )
    (MODELS_DIR / "v2_metrics.json").write_text(json.dumps(v2_metrics, indent=2), encoding="utf-8")
    print(f"\nSaved agriguide_v2_bundle.joblib & v2_metrics.json in {v2_metrics['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
