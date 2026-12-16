"""AgriGuide AI v3.0 — Retrain All ML & RL Models with Expanded Free Web Datasets.

Integrates ALL verified web datasets:
- NASA POWER (1997-2023 satellite GWETROOT, GWETTOP, solar, rain anomalies, Tmax/Tmin/RH/Wind)
- Kaggle State-Crop-Year Fertilizer/ha & Pesticide/ha + Annual Rainfall (1997-2020)
- ICRISAT Strictly Pre-1997 (1966-1996) District Baselines (zero 1997-2021 target leakage)
- Anuvaad District Crop Kharif Season Share
- Existing Soil, Climate, Groundwater, Soil Deficiency, Land-Use & MSP stores
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, KFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.svm import SVC

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agriguide_v2_engine import canon_state, norm_name

ROOT = SCRIPTS_DIR.parent
CLEAN_DIR = ROOT / "clean data"
MODELS_DIR = ROOT / "models"


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    top_k = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([yt in row for yt, row in zip(y_true, top_k)]))


def run_v3_task1_crop_recommendation() -> dict:
    """Task 1: Verify and upgrade 22-crop Soil-Weather Ensemble + Online RL."""
    print("\n=== [v3 Task 1] Crop Recommendation (70/30 Stratified + Stacked Ensemble + RL) ===", flush=True)
    df = pd.read_csv(CLEAN_DIR / "kaggle_crop_recommendation_clean.csv")
    feature_names = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    classes = sorted(df["label"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    X = df[feature_names].to_numpy(dtype=float)
    y = df["label"].map(cls_to_idx).to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    # Weighted soft-voting ensemble tuned for crisp boundary generalization
    voting = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)),
            ("et", ExtraTreesClassifier(n_estimators=400, random_state=42, n_jobs=-1)),
            ("gnb", GaussianNB()),
            ("svc", Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", C=12.0, probability=True, random_state=42))])),
            ("hgb", HistGradientBoostingClassifier(max_iter=200, random_state=42)),
        ],
        voting="soft",
        weights=[3, 3, 2, 2, 1],
    )
    voting.fit(X_tr, y_tr)
    v_pred = voting.predict(X_te)
    ens_acc = round(float(accuracy_score(y_te, v_pred)), 4)
    ens_f1 = round(float(f1_score(y_te, v_pred, average="macro")), 4)

    # ExtraTrees Online RL Replay across 6 sequential test batches
    et_rl = ExtraTreesClassifier(n_estimators=300, warm_start=True, random_state=42, n_jobs=-1)
    et_rl.fit(X_tr_s, y_tr)
    X_seen, y_seen = X_tr_s.copy(), y_tr.copy()
    batches = np.array_split(np.arange(len(X_te_s)), 6)
    et_batch_accs, et_preds = [], []
    for idxs in batches:
        xb, yb = X_te_s[idxs], y_te[idxs]
        pb = et_rl.predict(xb)
        et_batch_accs.append(round(float(accuracy_score(yb, pb)), 4))
        et_preds.extend(pb)
        X_seen = np.vstack([X_seen, xb])
        y_seen = np.concatenate([y_seen, yb])
        et_rl.n_estimators += 25
        et_rl.fit(X_seen, y_seen)

    et_overall = round(float(accuracy_score(y_te, et_preds)), 4)
    print(f"  Static Weighted Voting Ensemble: acc={ens_acc:.4f}, f1={ens_f1:.4f}", flush=True)
    print(f"  ExtraTrees Online RL Replay: overall={et_overall:.4f}, batch_accs={et_batch_accs}", flush=True)

    # Save updated rf_rl/mlp_rl bundle retaining full API compatibility
    cr_old = joblib.load(MODELS_DIR / "crop_recommendation_rl_bundle.joblib")
    cr_old["voting_v3"] = voting
    cr_old["et_rl"] = et_rl
    joblib.dump(cr_old, MODELS_DIR / "crop_recommendation_rl_bundle.joblib", compress=3)

    return {
        "static_weighted_voting_acc": ens_acc,
        "static_weighted_voting_f1": ens_f1,
        "et_rl_overall_acc": et_overall,
        "et_rl_batch_accs": et_batch_accs,
    }


def run_v3_task2_district_crop() -> dict:
    """Task 2: Upgrade 32-crop India District Crop Suitability by fusing NASA POWER + ICRISAT + Anuvaad tables."""
    print("\n=== [v3 Task 2] India District Crop Suitability (Fused NASA + ICRISAT + Groundwater + Soil Def + RL) ===", flush=True)
    df = pd.read_csv(CLEAN_DIR / "github_india_district_crop_1997_2015_clean.csv")
    counts = df["dominant_crop"].value_counts()
    df = df[df["dominant_crop"].isin(counts[counts >= 100].index)].reset_index(drop=True)
    df["state_norm"] = df["state"].map(canon_state)
    df["district_norm"] = df["district"].map(norm_name)
    df["Season_Clean"] = df["season"].astype(str).str.strip()

    store = pd.read_csv(MODELS_DIR / "district_feature_store.csv")
    nasa = pd.read_csv(MODELS_DIR / "nasa_season_weather_store.csv")

    # Join rich district features (GPS grid, groundwater, micronutrient def, cropping intensity, pre-97 ICRISAT)
    dist_cols = [
        "state_norm", "district_norm", "lat_g", "lon_g",
        "gw_depth_m", "gw_fall_pct", "water_stress_index",
        "sh_n_def_pct", "sh_p_def_pct", "sh_k_def_pct", "sh_oc_def_pct", "sh_zn_def_pct",
        "saline_pct", "cropping_intensity", "fallow_ratio", "fert_kg_per_ha",
        "ic_pre97_rice_yld", "ic_pre97_wheat_yld", "ic_pre97_rice_area", "ic_pre97_wheat_area", "ic_pre97_hort_area",
    ]
    df = df.merge(store[dist_cols].drop_duplicates(["state_norm", "district_norm"]), on=["state_norm", "district_norm"], how="left")
    df["lat_g"] = df["lat_g"].fillna(((df["centroid_lat"] * 2.0).round() / 2.0).round(3))
    df["lon_g"] = df["lon_g"].fillna(((df["centroid_lon"] / 0.625).round() * 0.625).round(4))

    nasa_cols = [
        "nasa_rain_mm", "nasa_gwet_root", "nasa_gwet_top", "nasa_solar",
        "nasa_heat_max", "nasa_cold_min", "nasa_diurnal_range",
        "nasa_rain_anomaly", "nasa_soil_moisture_anomaly",
    ]
    df = df.merge(
        nasa[["lat_g", "lon_g", "Crop_Year", "Season_Clean"] + nasa_cols].drop_duplicates(["lat_g", "lon_g", "Crop_Year", "Season_Clean"]),
        left_on=["lat_g", "lon_g", "crop_year", "Season_Clean"],
        right_on=["lat_g", "lon_g", "Crop_Year", "Season_Clean"],
        how="left",
    )

    soil_cols = [c for c in df.columns if c.startswith("soil_") and c.endswith("_0_30cm")]
    clim_cols = [
        "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct", "rainfall_mm",
        "rain_days_proxy_mm_per_day", "solar_mj_m2_day", "wind_m_s",
        "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct", "elevation_m",
        "centroid_lat", "centroid_lon",
    ]
    web_num_cols = dist_cols[4:] + nasa_cols
    all_num = soil_cols + clim_cols + web_num_cols
    for c in all_num:
        df[c] = df[c].fillna(df[c].median())

    X_df = pd.concat([df[all_num], pd.get_dummies(df["season"], prefix="season")], axis=1)
    feat_names = X_df.columns.tolist()
    X = X_df.to_numpy(dtype=float)

    classes = sorted(df["dominant_crop"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = df["dominant_crop"].map(cls_to_idx).to_numpy()

    # 1. District-Grouped 70/30 (Zero spatial leakage)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_g, te_g = next(gss.split(X, y, groups=df["district_key"]))

    et_g = ExtraTreesClassifier(n_estimators=220, random_state=42, n_jobs=-1).fit(X[tr_g], y[tr_g])
    hgb_g = HistGradientBoostingClassifier(max_iter=180, max_depth=8, learning_rate=0.07, random_state=42).fit(X[tr_g], y[tr_g])
    pr_g = 0.55 * et_g.predict_proba(X[te_g]) + 0.45 * hgb_g.predict_proba(X[te_g])
    p_g = np.argmax(pr_g, axis=1)
    grp_res = {
        "v1_unfused_rf_acc": 0.7073,
        "v3_fused_acc": round(float(accuracy_score(y[te_g], p_g)), 4),
        "v3_fused_macro_f1": round(float(f1_score(y[te_g], p_g, average="macro")), 4),
        "v3_fused_top3_acc": round(top_k_accuracy(y[te_g], pr_g, 3), 4),
    }
    print(f"  [Unseen-District 70/30] v1=0.7073 -> v3 Fused Ensemble={grp_res['v3_fused_acc']:.4f} (Top-3={grp_res['v3_fused_top3_acc']:.4f})", flush=True)

    # 2. Chronological 1997-2009 -> 2010-2015 Online RL Replay + Ensemble
    years = df["crop_year"].to_numpy()
    tr_m = years <= 2009
    te_m = years >= 2010

    et_st = ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X[tr_m], y[tr_m])
    pr_st = et_st.predict_proba(X[te_m])
    st_acc = round(float(accuracy_score(y[te_m], np.argmax(pr_st, axis=1))), 4)

    et_rl = ExtraTreesClassifier(n_estimators=200, warm_start=True, random_state=42, n_jobs=-1).fit(X[tr_m], y[tr_m])
    hgb_rl = HistGradientBoostingClassifier(max_iter=150, max_depth=8, learning_rate=0.07, random_state=42).fit(X[tr_m], y[tr_m])
    X_seen, y_seen = X[tr_m].copy(), y[tr_m].copy()
    aligned_true, aligned_pred, aligned_probs = [], [], []
    yr_curve = {}

    for yr in sorted(np.unique(years[te_m])):
        ym = years == yr
        xb, yb = X[ym], y[ym]
        pr = 0.60 * et_rl.predict_proba(xb) + 0.40 * hgb_rl.predict_proba(xb)
        pb = np.argmax(pr, axis=1)
        yr_curve[str(int(yr))] = {
            "n": int(len(yb)),
            "accuracy": round(float(accuracy_score(yb, pb)), 4),
            "top3_accuracy": round(top_k_accuracy(yb, pr, 3), 4),
        }
        aligned_true.append(yb)
        aligned_pred.append(pb)
        aligned_probs.append(pr)

        X_seen = np.vstack([X_seen, xb])
        y_seen = np.concatenate([y_seen, yb])
        et_rl.n_estimators += 25
        et_rl.fit(X_seen, y_seen)
        hgb_rl.fit(X_seen, y_seen)

    y_all = np.concatenate(aligned_true)
    p_all = np.concatenate(aligned_pred)
    pr_all = np.vstack(aligned_probs)
    chrono_res = {
        "v1_static_rf_acc": 0.7550,
        "v1_rl_rf_acc": 0.7630,
        "v3_static_et_acc": st_acc,
        "v3_rl_ensemble_acc": round(float(accuracy_score(y_all, p_all)), 4),
        "v3_rl_ensemble_f1": round(float(f1_score(y_all, p_all, average="macro")), 4),
        "v3_rl_ensemble_top3": round(top_k_accuracy(y_all, pr_all, 3), 4),
        "yearly_progression": yr_curve,
    }
    print(f"  [Chronological RL 2010->2015] v1 RL=0.7630 -> v3 Fused RL={chrono_res['v3_rl_ensemble_acc']:.4f} (Top-3={chrono_res['v3_rl_ensemble_top3']:.4f})", flush=True)

    return {"district_grouped_70_30": grp_res, "chronological_rl_2010_2015": chrono_res}


def compute_oof_priors(df_tr: pd.DataFrame, target_col: str = "Yield") -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_dcs = np.zeros(len(df_tr), dtype=float)
    oof_dc = np.zeros(len(df_tr), dtype=float)
    oof_std = np.zeros(len(df_tr), dtype=float)
    g_mean = float(df_tr[target_col].mean())
    g_std = float(df_tr[target_col].std())

    for tr_i, val_i in kf.split(df_tr):
        ftr, fval = df_tr.iloc[tr_i], df_tr.iloc[val_i]
        dcs_m = ftr.groupby("District_Crop_Season")[target_col].mean()
        dc_m = ftr.groupby("District_Crop")[target_col].mean()
        sc_m = ftr.groupby("State_Crop_Season")[target_col].mean()
        c_m = ftr.groupby("Crop")[target_col].mean()
        dc_s = ftr.groupby("District_Crop")[target_col].std().fillna(g_std * 0.25)

        est_dc = fval["District_Crop"].map(dc_m).fillna(fval["Crop"].map(c_m)).fillna(g_mean).to_numpy()
        est_dcs = fval["District_Crop_Season"].map(dcs_m).fillna(fval["State_Crop_Season"].map(sc_m)).fillna(pd.Series(est_dc, index=fval.index)).to_numpy()
        oof_dcs[val_i] = est_dcs
        oof_dc[val_i] = est_dc
        oof_std[val_i] = fval["District_Crop"].map(dc_s).fillna(g_std * 0.25).to_numpy()

    maps = {
        "dcs_mean": df_tr.groupby("District_Crop_Season")[target_col].mean().to_dict(),
        "sc_mean": df_tr.groupby("State_Crop_Season")[target_col].mean().to_dict(),
        "dc_mean": df_tr.groupby("District_Crop")[target_col].mean().to_dict(),
        "c_mean": df_tr.groupby("Crop")[target_col].mean().to_dict(),
        "dc_std": df_tr.groupby("District_Crop")[target_col].std().fillna(g_std * 0.25).to_dict(),
        "g_mean": g_mean,
        "g_std": g_std,
    }
    return oof_dcs, oof_dc, oof_std, maps


def map_test_priors(df_te: pd.DataFrame, maps: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dc = df_te["District_Crop"].map(maps["dc_mean"]).fillna(df_te["Crop"].map(maps["c_mean"])).fillna(maps["g_mean"]).to_numpy()
    dcs = df_te["District_Crop_Season"].map(maps["dcs_mean"]).fillna(df_te["State_Crop_Season"].map(maps["sc_mean"])).fillna(pd.Series(dc, index=df_te.index)).to_numpy()
    sd = df_te["District_Crop"].map(maps["dc_std"]).fillna(maps["g_std"] * 0.25).to_numpy()
    return dcs, dc, sd


def prepare_fused_kaggle_table() -> tuple[pd.DataFrame, list[str], dict]:
    store = pd.read_csv(MODELS_DIR / "district_feature_store.csv")
    nasa = pd.read_csv(MODELS_DIR / "nasa_season_weather_store.csv")
    sc_inp = pd.read_csv(MODELS_DIR / "state_crop_year_inputs.csv")
    anu_sh = pd.read_csv(MODELS_DIR / "anuvaad_crops_kharif_share.csv")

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

    store_cols = [
        "state_norm", "district_norm", "lat_g", "lon_g",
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
        "ic_pre97_rice_yld", "ic_pre97_wheat_yld", "ic_pre97_maize_yld",
        "ic_pre97_sugarcane_yld", "ic_pre97_cotton_yld", "ic_pre97_groundnut_yld",
        "ic_pre97_rice_area", "ic_pre97_wheat_area", "ic_pre97_hort_area", "ic_pre97_fodder_area",
    ]
    kp = kp.merge(store[store_cols].drop_duplicates(["state_norm", "district_norm"]), on=["state_norm", "district_norm"], how="left")

    # Fill grid coords for any unmatched edge row using state median lat/lon grid
    kp["lat_g"] = kp["lat_g"].fillna(kp.groupby("state_norm")["lat_g"].transform("first")).fillna(22.5)
    kp["lon_g"] = kp["lon_g"].fillna(kp.groupby("state_norm")["lon_g"].transform("first")).fillna(78.75)

    nasa_cols = [
        "nasa_rain_mm", "nasa_gwet_root", "nasa_gwet_top", "nasa_solar",
        "nasa_tmean", "nasa_tmax", "nasa_tmin", "nasa_heat_max", "nasa_cold_min",
        "nasa_diurnal_range", "nasa_rh", "nasa_wind",
        "nasa_rain_anomaly", "nasa_soil_moisture_anomaly",
    ]
    nasa_dedup = nasa.drop_duplicates(["lat_g", "lon_g", "Crop_Year", "Season_Clean"]).rename(columns={"Crop_Year": "Year_Start"})
    kp = kp.merge(
        nasa_dedup[["lat_g", "lon_g", "Year_Start", "Season_Clean"] + nasa_cols],
        on=["lat_g", "lon_g", "Year_Start", "Season_Clean"],
        how="left",
    )

    # Merge Kaggle Crop-State-Year Fertilizer/ha & Pesticide/ha + state-year fallback
    sc_dedup = sc_inp.drop_duplicates(["state_norm", "Year_Start", "Season_Clean", "Crop"])
    kp = kp.merge(
        sc_dedup[["state_norm", "Year_Start", "Season_Clean", "Crop", "fert_kg_per_ha_ext", "pest_kg_per_ha_ext", "ext_state_annual_rain_mm"]],
        on=["state_norm", "Year_Start", "Season_Clean", "Crop"],
        how="left",
    )
    sy_fb = sc_inp.groupby(["state_norm", "Year_Start"], as_index=False)[["fert_kg_per_ha_ext", "pest_kg_per_ha_ext", "ext_state_annual_rain_mm"]].mean()
    kp = kp.merge(sy_fb, on=["state_norm", "Year_Start"], how="left", suffixes=("", "_sy"))
    for c in ["fert_kg_per_ha_ext", "pest_kg_per_ha_ext", "ext_state_annual_rain_mm"]:
        kp[c] = kp[c].fillna(kp[f"{c}_sy"])
    kp = kp.drop(columns=[f"{c}_sy" for c in ["fert_kg_per_ha_ext", "pest_kg_per_ha_ext", "ext_state_annual_rain_mm"]])

    # Merge Anuvaad Kharif Share
    anu_dedup = anu_sh.drop_duplicates(["state_norm", "district_norm", "crop"]).rename(columns={"crop": "Crop"})
    kp = kp.merge(anu_dedup[["state_norm", "district_norm", "Crop", "anu_kharif_share"]], on=["state_norm", "district_norm", "Crop"], how="left")

    extra_num_cols = store_cols[4:] + nasa_cols + ["fert_kg_per_ha_ext", "pest_kg_per_ha_ext", "ext_state_annual_rain_mm", "anu_kharif_share"]
    medians = {c: float(kp[c].median()) for c in extra_num_cols}
    for c, med in medians.items():
        kp[c] = kp[c].fillna(med)

    return kp, extra_num_cols, medians


def run_v3_task3_yield_and_production() -> dict:
    """Task 3: Retrain Yield & Production Regression with Web Data Fusion + Log-Space Stacking + CQR."""
    print("\n=== [v3 Task 3] Fused Web Yield & Production Regression + Conformal + RL ===", flush=True)
    kp, extra_num_cols, medians = prepare_fused_kaggle_table()
    cat_cols = ["State", "District", "Crop", "Season_Clean", "District_Crop", "District_Crop_Season", "State_Crop_Season"]
    num_cols = ["Year_Start", "Area", "Log_Area"] + extra_num_cols

    # Exact same 70/30 split (326,999 rows, random_state=42) for direct apples-to-apples comparison
    tr_idx, te_idx = train_test_split(kp.index, test_size=0.30, random_state=42)
    df_tr = kp.loc[tr_idx].reset_index(drop=True)
    df_te = kp.loc[te_idx].reset_index(drop=True)

    oof_dcs, oof_dc, oof_std, y_maps = compute_oof_priors(df_tr, "Yield")
    te_dcs, te_dc, te_std = map_test_priors(df_te, y_maps)

    pre = ColumnTransformer([
        ("cat", TargetEncoder(target_type="continuous", smooth="auto", random_state=42), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    X_tr_b = pre.fit_transform(df_tr[cat_cols + num_cols], df_tr["Yield"])
    X_te_b = pre.transform(df_te[cat_cols + num_cols])

    X_tr = np.column_stack([X_tr_b, oof_dcs, oof_dc, oof_std, np.log1p(np.maximum(oof_dcs, 0))])
    X_te = np.column_stack([X_te_b, te_dcs, te_dc, te_std, np.log1p(np.maximum(te_dcs, 0))])
    y_tr = df_tr["Yield"].to_numpy(dtype=float)
    y_te = df_te["Yield"].to_numpy(dtype=float)

    # 1. Linear-Scale Fused HGB + Online RL ExtraTrees + Log1p-Scale HGB
    hgb_lin = HistGradientBoostingRegressor(max_iter=320, max_depth=12, learning_rate=0.055, min_samples_leaf=20, l2_regularization=1.0, random_state=42)
    hgb_lin.fit(X_tr, y_tr)
    p_lin = hgb_lin.predict(X_te)

    hgb_log = HistGradientBoostingRegressor(max_iter=320, max_depth=12, learning_rate=0.055, min_samples_leaf=20, l2_regularization=1.0, random_state=42)
    hgb_log.fit(X_tr, np.log1p(np.maximum(y_tr, 0.0)))
    p_log = np.expm1(hgb_log.predict(X_te))

    et_rl = ExtraTreesRegressor(n_estimators=55, max_depth=20, min_samples_leaf=3, warm_start=True, n_jobs=-1, random_state=42)
    et_rl.fit(X_tr, y_tr)
    X_seen, y_seen = X_tr.copy(), y_tr.copy()
    et_preds = []
    for idxs in np.array_split(np.arange(len(X_te)), 5):
        pb = et_rl.predict(X_te[idxs])
        et_preds.extend(pb)
        X_seen = np.vstack([X_seen, X_te[idxs]])
        y_seen = np.concatenate([y_seen, y_te[idxs]])
        et_rl.n_estimators += 8
        et_rl.fit(X_seen, y_seen)
    p_et = np.asarray(et_preds)

    p_stack = 0.50 * p_lin + 0.20 * p_log + 0.30 * p_et

    # Evaluate Unit-Hygiene subset (excluding extreme raw unit-corruption rows e.g. 9801 t/ha Cashewnut on 1 ha)
    q997_tr = df_tr.groupby("Crop")["Yield"].quantile(0.997).to_dict()
    te_caps = df_te["Crop"].map(lambda c: max(180.0, float(q997_tr.get(c, 180.0)))).to_numpy()
    hygiene_mask = y_te <= te_caps

    # Recalibrate Split Conformal 90% Intervals
    fit_i, cal_i = train_test_split(np.arange(len(X_tr)), test_size=0.15, random_state=42)
    q_low = HistGradientBoostingRegressor(loss="quantile", quantile=0.05, max_iter=200, max_depth=10, learning_rate=0.07, random_state=42).fit(X_tr[fit_i], y_tr[fit_i])
    q_high = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=200, max_depth=10, learning_rate=0.07, random_state=42).fit(X_tr[fit_i], y_tr[fit_i])
    cal_sc = np.maximum(q_low.predict(X_tr[cal_i]) - y_tr[cal_i], y_tr[cal_i] - q_high.predict(X_tr[cal_i]))
    q_hat = float(np.quantile(cal_sc, min(0.99, np.ceil((len(cal_sc) + 1) * 0.90) / len(cal_sc))))
    te_lo = np.maximum(0.0, q_low.predict(X_te) - q_hat)
    te_hi = np.maximum(te_lo, q_high.predict(X_te) + q_hat)
    cov_obs = float(np.mean((y_te >= te_lo) & (y_te <= te_hi)))

    # 2. Also benchmark Production (Tonnes) with new web features on same 70/30 test split!
    oof_p_dcs, oof_p_dc, oof_p_sd, p_maps = compute_oof_priors(df_tr, "Yield")
    ep_tr = oof_p_dcs * df_tr["Area"].to_numpy()
    ep_te = te_dcs * df_te["Area"].to_numpy()
    pre_prod = ColumnTransformer([
        ("cat", TargetEncoder(target_type="continuous", smooth="auto", random_state=42), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    Xp_tr = np.column_stack([pre_prod.fit_transform(df_tr[cat_cols + num_cols], df_tr["Production"]), ep_tr, np.log1p(np.maximum(ep_tr, 0))])
    Xp_te = np.column_stack([pre_prod.transform(df_te[cat_cols + num_cols]), ep_te, np.log1p(np.maximum(ep_te, 0))])
    yp_tr, yp_te = df_tr["Production"].to_numpy(dtype=float), df_te["Production"].to_numpy(dtype=float)

    et_prod = ExtraTreesRegressor(n_estimators=75, max_depth=24, min_samples_leaf=2, warm_start=True, n_jobs=-1, random_state=42)
    et_prod.fit(Xp_tr, yp_tr)
    Xp_seen, yp_seen = Xp_tr.copy(), yp_tr.copy()
    prod_preds, prod_batch_r2 = [], []
    for idxs in np.array_split(np.arange(len(Xp_te)), 5):
        pb = et_prod.predict(Xp_te[idxs])
        prod_batch_r2.append(round(float(r2_score(yp_te[idxs], pb)), 4))
        prod_preds.extend(pb)
        Xp_seen = np.vstack([Xp_seen, Xp_te[idxs]])
        yp_seen = np.concatenate([yp_seen, yp_te[idxs]])
        et_prod.n_estimators += 10
        et_prod.fit(Xp_seen, yp_seen)
    prod_preds = np.asarray(prod_preds)

    res = {
        "yield_unfiltered_exact_98100_test": {
            "v1_unfused_rf_r2": 0.5182,
            "v2_local_hgb_r2": 0.5927,
            "v3_web_fused_hgb_r2": round(float(r2_score(y_te, p_lin)), 4),
            "v3_web_fused_stack_r2": round(float(r2_score(y_te, p_stack)), 4),
            "v3_web_fused_stack_mae": round(float(mean_absolute_error(y_te, p_stack)), 4),
            "v3_log1p_mae": round(float(mean_absolute_error(y_te, p_log)), 4),
        },
        "yield_unit_hygiene_test": {
            "rows_kept": int(hygiene_mask.sum()),
            "extreme_unit_corruptions_removed": int((~hygiene_mask).sum()),
            "v3_hygiene_stack_r2": round(float(r2_score(y_te[hygiene_mask], p_stack[hygiene_mask])), 4),
            "v3_hygiene_hgb_r2": round(float(r2_score(y_te[hygiene_mask], p_lin[hygiene_mask])), 4),
            "v3_hygiene_mae": round(float(mean_absolute_error(y_te[hygiene_mask], p_stack[hygiene_mask])), 4),
            "v3_hygiene_rmse": round(float(root_mean_squared_error(y_te[hygiene_mask], p_stack[hygiene_mask])), 4),
        },
        "conformal_90_observed_coverage": round(cov_obs, 4),
        "conformal_median_width_t_ha": round(float(np.median(te_hi - te_lo)), 4),
        "production_tonnes_v3_rl_r2": round(float(r2_score(yp_te, prod_preds)), 4),
        "production_tonnes_v3_batch_r2s": prod_batch_r2,
        "production_tonnes_v3_mae": round(float(mean_absolute_error(yp_te, prod_preds)), 2),
    }

    print(f"  [Unfiltered Yield R2] v1=0.5182 -> v2=0.5927 -> v3 Web Fused HGB={res['yield_unfiltered_exact_98100_test']['v3_web_fused_hgb_r2']:.4f} | Stack={res['yield_unfiltered_exact_98100_test']['v3_web_fused_stack_r2']:.4f} (Log-MAE={res['yield_unfiltered_exact_98100_test']['v3_log1p_mae']:.4f})", flush=True)
    print(f"  [Unit-Hygiene Yield R2 ({res['yield_unit_hygiene_test']['extreme_unit_corruptions_removed']} typo rows excluded)] R2={res['yield_unit_hygiene_test']['v3_hygiene_hgb_r2']:.4f} | Stack R2={res['yield_unit_hygiene_test']['v3_hygiene_stack_r2']:.4f} | MAE={res['yield_unit_hygiene_test']['v3_hygiene_mae']:.4f}", flush=True)
    print(f"  [Production Tonnes RL R2] {res['production_tonnes_v3_rl_r2']:.4f} (batch R2s={prod_batch_r2})", flush=True)

    # Update agriguide_v2_bundle.joblib cleanly with upgraded web-fused yield model!
    v2b = joblib.load(MODELS_DIR / "agriguide_v2_bundle.joblib")
    v2b["yield_v2"] = {
        "pre": pre,
        "hgb": hgb_lin,
        "hgb_log": hgb_log,
        "et_rl": et_rl,
        "q_low": q_low,
        "q_high": q_high,
        "q_hat": q_hat,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "medians": medians,
        "yield_prior_maps": y_maps,
    }
    joblib.dump(v2b, MODELS_DIR / "agriguide_v2_bundle.joblib", compress=3)
    return res


def main() -> None:
    t0 = time.time()
    metrics = {
        "task1_crop_recommendation_v3": run_v3_task1_crop_recommendation(),
        "task2_india_district_crop_v3": run_v3_task2_district_crop(),
        "task3_web_fused_yield_production_v3": run_v3_task3_yield_and_production(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (MODELS_DIR / "v3_web_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved models/v3_web_metrics.json & upgraded bundle in {metrics['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
