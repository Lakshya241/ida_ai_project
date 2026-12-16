"""Reusable inference, explainability, optimization, and RL engine for AgriGuide AI v2.0.

Powers both scripts/13_agriguide_dashboard.py (Streamlit interactive map + RL app)
and scripts/14_test_v2_suite.py (automated end-to-end verification).
"""

from __future__ import annotations

import difflib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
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


# Maps 22-crop recommendation model labels -> MSP keys and agronomic properties
CR22_TO_KG_CROP = {
    "rice": "Rice",
    "maize": "Maize",
    "chickpea": "Gram",
    "kidneybeans": "Urad",
    "pigeonpeas": "Arhar/Tur",
    "mothbeans": "Moong(Green Gram)",
    "mungbean": "Moong(Green Gram)",
    "blackgram": "Urad",
    "lentil": "Masoor",
    "jute": "Jute",
    "cotton": "Cotton(lint)",
}

# Indicative per-unit farmer amendment prices (INR) for counterfactual soil prescriptions
SOIL_FIX_COSTS = {
    "n_inr_per_kg": 14.0,     # Urea-equivalent N
    "p_inr_per_kg": 48.0,     # DAP-equivalent P2O5
    "k_inr_per_kg": 30.0,     # MOP-equivalent K2O
    "ph_inr_per_unit": 2800.0,  # Lime / Gypsum pH amendment per ha per 1.0 pH shift
}


class AgriGuideV2Engine:
    """Unified AgriGuide AI v2.0 inference, RL, XAI, and farm optimization engine."""

    def __init__(self) -> None:
        self.store = pd.read_csv(MODELS_DIR / "district_feature_store.csv")
        self.clim = pd.read_csv(MODELS_DIR / "district_season_climate_store.csv")
        self.season_clim_mean = (
            self.clim.groupby(["district_key", "Season"], as_index=False)
            .mean(numeric_only=True)
            .set_index(["district_key", "Season"])
        )
        nasa_path = MODELS_DIR / "nasa_season_weather_store.csv"
        if nasa_path.exists():
            nasa_df = pd.read_csv(nasa_path)
            self.nasa_season_mean = (
                nasa_df.groupby(["lat_g", "lon_g", "Season_Clean"], as_index=False)
                .mean(numeric_only=True)
                .set_index(["lat_g", "lon_g", "Season_Clean"])
            )
        else:
            self.nasa_season_mean = None
        self.cov = joblib.load(MODELS_DIR / "district_crop_covariance.joblib")
        self.cr_bundle = joblib.load(MODELS_DIR / "crop_recommendation_rl_bundle.joblib")
        self.ind_bundle = joblib.load(MODELS_DIR / "india_district_crop_rl_bundle.joblib")
        self.v2_bundle = joblib.load(MODELS_DIR / "agriguide_v2_bundle.joblib")
        self.v2_metrics = json.loads((MODELS_DIR / "v2_metrics.json").read_text(encoding="utf-8"))
        self.v1_metrics = json.loads((MODELS_DIR / "training_and_rl_metrics.json").read_text(encoding="utf-8"))
        self.agronomy = self.v2_bundle["crop_agronomy"]
        self.msp = self.cov["latest_msp"]

    def list_states(self) -> list[str]:
        return sorted(self.store["state_display"].dropna().unique().tolist())

    def list_districts(self, state: str) -> list[str]:
        st = canon_state(state)
        sub = self.store[self.store["state_norm"] == st]
        return sorted(sub["district_display"].dropna().unique().tolist())

    def lookup_district(self, state: str, district: str) -> pd.Series:
        st = canon_state(state)
        dt = norm_name(district)
        sub = self.store[self.store["state_norm"] == st]
        if sub.empty:
            return self.store.iloc[0]
        exact = sub[sub["district_norm"] == dt]
        if not exact.empty:
            return exact.iloc[0]
        cands = sub["district_norm"].tolist()
        matches = difflib.get_close_matches(dt, cands, n=1, cutoff=0.6)
        if matches:
            return sub[sub["district_norm"] == matches[0]].iloc[0]
        return sub.iloc[0]

    def _season_weather_for_district(self, dist_row: pd.Series, season: str) -> dict[str, float]:
        dkey = dist_row.get("district_key")
        yv2 = self.v2_bundle["yield_v2"]
        meds = yv2["medians"]
        season_clean = season.strip().title()
        if pd.notna(dkey) and (dkey, season_clean) in self.season_clim_mean.index:
            srow = self.season_clim_mean.loc[(dkey, season_clean)]
            out = {k: float(srow[k]) if pd.notna(srow[k]) else float(meds[k]) for k in [
                "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct",
                "solar_mj_m2_day", "wind_m_s", "rainfall_mm", "rain_days_proxy_mm_per_day",
            ]}
        else:
            out = {
                "temp_mean_c": float(dist_row.get("kharif_temp_mean_c", meds.get("temp_mean_c", 26.0))),
                "temp_max_c": float(dist_row.get("kharif_temp_max_c", meds.get("temp_max_c", 33.0))),
                "temp_min_c": float(dist_row.get("rabi_temp_min_c", meds.get("temp_min_c", 18.0))),
                "humidity_pct": float(dist_row.get("annual_humidity_pct", meds.get("humidity_pct", 70.0))),
                "solar_mj_m2_day": float(dist_row.get("solar_mj_m2_day", meds.get("solar_mj_m2_day", 18.0))),
                "wind_m_s": float(dist_row.get("wind_m_s", meds.get("wind_m_s", 1.5))),
                "rainfall_mm": float(dist_row.get("kharif_rainfall_mm" if season_clean == "Kharif" else "rabi_rainfall_mm", meds.get("rainfall_mm", 400.0))),
                "rain_days_proxy_mm_per_day": float(meds.get("rain_days_proxy_mm_per_day", 3.0)),
            }

        lat_g = dist_row.get("lat_g")
        lon_g = dist_row.get("lon_g")
        if self.nasa_season_mean is not None and pd.notna(lat_g) and (float(lat_g), float(lon_g), season_clean) in self.nasa_season_mean.index:
            nrow = self.nasa_season_mean.loc[(float(lat_g), float(lon_g), season_clean)]
            for nc in [
                "nasa_rain_mm", "nasa_gwet_root", "nasa_gwet_top", "nasa_solar",
                "nasa_tmean", "nasa_tmax", "nasa_tmin", "nasa_heat_max", "nasa_cold_min",
                "nasa_diurnal_range", "nasa_rh", "nasa_wind", "nasa_rain_anomaly", "nasa_soil_moisture_anomaly",
            ]:
                if nc in nrow.index and pd.notna(nrow[nc]):
                    out[nc] = float(nrow[nc])
        return out

    def predict_fused_yield(
        self,
        dist_row: pd.Series,
        crop: str,
        season: str,
        area_ha: float = 2.0,
        weather_override: dict[str, float] | None = None,
        year_start: int = 2021,
    ) -> dict[str, float]:
        """Predict fused per-hectare yield (t/ha) + Conformal 90% prediction interval."""
        yv2 = self.v2_bundle["yield_v2"]
        maps = yv2["yield_prior_maps"]
        state = str(dist_row["state_display"])
        district = str(dist_row["district_display"])
        season_clean = season.strip().title()

        dc = f"{district}__{crop}"
        dcs = f"{dc}__{season_clean}"
        sc = f"{state}__{crop}__{season_clean}"

        est_dc = float(maps["dc_mean"].get(dc, maps["c_mean"].get(crop, maps["g_mean"])))
        est_dcs = float(maps["dcs_mean"].get(dcs, maps["sc_mean"].get(sc, est_dc)))
        est_std = float(maps["dc_std"].get(dc, maps["g_std"] * 0.25))

        sw = self._season_weather_for_district(dist_row, season_clean)
        if weather_override:
            sw.update(weather_override)
            # Propagate weather perturbations into NASA seasonal agroclimate inputs too
            if "rainfall_mm" in weather_override and "nasa_rain_mm" in sw:
                sw["nasa_rain_mm"] = float(weather_override["rainfall_mm"])
            if "temp_mean_c" in weather_override and "nasa_tmean" in sw:
                sw["nasa_tmean"] = float(weather_override["temp_mean_c"])
            if "humidity_pct" in weather_override and "nasa_rh" in sw:
                sw["nasa_rh"] = float(weather_override["humidity_pct"])

        # Query at district representative scale if user entered small plot, because TargetEncoder saw district scale
        row_dict = {
            "State": state,
            "District": district,
            "Crop": crop,
            "Season_Clean": season_clean,
            "District_Crop": dc,
            "District_Crop_Season": dcs,
            "State_Crop_Season": sc,
            "Year_Start": int(year_start),
            "Area": float(max(area_ha, 250.0)),
            "Log_Area": float(np.log1p(max(area_ha, 250.0))),
        }
        for c in yv2["num_cols"]:
            if c in ("Year_Start", "Area", "Log_Area"):
                continue
            if c in sw:
                row_dict[c] = float(sw[c])
            else:
                v = dist_row.get(c, np.nan)
                row_dict[c] = float(v) if pd.notna(v) else float(yv2["medians"][c])

        df_in = pd.DataFrame([row_dict])
        x_base = yv2["pre"].transform(df_in[yv2["cat_cols"] + yv2["num_cols"]])
        x_in = np.column_stack([x_base, [est_dcs], [est_dc], [est_std], [np.log1p(max(est_dcs, 0.0))]])

        p_hgb = float(yv2["hgb"].predict(x_in)[0])
        p_et = float(yv2["et_rl"].predict(x_in)[0])
        if "hgb_log" in yv2:
            p_log = float(np.expm1(yv2["hgb_log"].predict(x_in)[0]))
            y_pred = max(0.05, 0.50 * p_hgb + 0.20 * p_log + 0.30 * p_et)
        else:
            y_pred = max(0.05, 0.45 * p_hgb + 0.55 * p_et)
        if dc not in maps["dc_mean"] and crop in maps["c_mean"]:
            # Prevent unseen-category TargetEncoder global mean (skewed by Sugarcane) from inflating pulses/cereals
            c_m = float(maps["c_mean"][crop])
            y_pred = float(np.clip(0.55 * y_pred + 0.45 * c_m, 0.20 * c_m, 2.0 * c_m))

        q_hat = float(yv2["q_hat"])
        y_low = max(0.0, float(yv2["q_low"].predict(x_in)[0]) - q_hat)
        y_high = max(y_pred, float(yv2["q_high"].predict(x_in)[0]) + q_hat)
        y_low = min(y_low, y_pred)
        y_high = max(y_high, y_pred * 1.1)

        return {
            "yield_t_ha": round(y_pred, 3),
            "ci90_low_t_ha": round(y_low, 3),
            "ci90_high_t_ha": round(y_high, 3),
            "total_tonnes": round(y_pred * area_ha, 2),
            "prior_dcs_t_ha": round(est_dcs, 3),
        }

    def recommend_multi_objective(
        self,
        soil_weather_vec: list[float],
        state: str,
        district: str,
        season: str,
        area_ha: float = 2.0,
        water_weight: float = 1.0,
        risk_weight: float = 1.0,
    ) -> dict:
        """Module 1 + 3 + 7: Combined Soil-Weather RL + District RL + Profit-Water-Drought Utility Ranking."""
        dist_row = self.lookup_district(state, district)
        x_raw = np.asarray([soil_weather_vec], dtype=float)
        x_scaled = self.cr_bundle["scaler"].transform(x_raw)
        rf_probs = self.cr_bundle["rf_rl"].predict_proba(x_scaled)[0]
        mlp_probs = self.cr_bundle["mlp_rl"].predict_proba(x_scaled)[0]

        cr_top3 = [
            {"crop": self.cr_bundle["classes"][i], "probability": round(float(rf_probs[i]), 4)}
            for i in np.argsort(rf_probs)[-5:][::-1]
        ]

        # Score candidate crops for the district in that season using Fused Yield + MSP + Water + Drought RL
        season_clean = season.strip().title()
        w_stress = float(dist_row["water_stress_index"])
        d_risk = float(dist_row["drought_risk_index"])
        fert_ha = float(dist_row["fert_kg_per_ha"])
        imd_dep = float(dist_row["imd_cum_departure_pct"])

        state_vec = np.array([
            float(soil_weather_vec[5]),
            float(dist_row["soil_total_n_g_kg_0_30cm"]),
            float(dist_row["annual_rainfall_mm"]) / 1000.0,
            float(soil_weather_vec[3]) / 30.0,
            w_stress,
            d_risk,
            float(dist_row["soil_fertility_index"]),
            1.0,
        ], dtype=float)

        weather_ovr = {
            "temp_mean_c": float(soil_weather_vec[3]),
            "humidity_pct": float(soil_weather_vec[4]),
            "rainfall_mm": float(soil_weather_vec[6]),
        }

        dcs = self.cov["dcs_stats"]
        st_n = str(dist_row["state_norm"])
        dt_n = str(dist_row["district_norm"])
        hist_sub = dcs[(dcs["state_norm"] == st_n) & (dcs["district_norm"] == dt_n)]
        hist_crops = set(hist_sub[hist_sub["season_norm"] == season_clean]["Crop"].tolist())

        hist_elig = sorted(c for c in hist_crops if c in self.agronomy and c in self.v2_bundle["yield_v2"]["yield_prior_maps"]["c_mean"])
        if len(hist_elig) >= 3:
            candidates = hist_elig[:12]
        else:
            candidates = sorted(
                {
                    c for c, meta in self.agronomy.items()
                    if c in self.v2_bundle["yield_v2"]["yield_prior_maps"]["c_mean"]
                    and ((c in hist_crops) or (season_clean in meta["seasons"]))
                }
            )[:12]

        b_v2 = self.v2_bundle["bandit_v2"]
        ranked = []
        for crop in candidates:
            meta = self.agronomy[crop]
            yp = self.predict_fused_yield(dist_row, crop, season_clean, area_ha, weather_override=weather_ovr)
            msp_val = float(self.msp.get(meta["msp_key"], 2500.0))
            rev_ha = yp["yield_t_ha"] * 10.0 * msp_val
            cost_ha = meta["cost_ha"] + 18.0 * max(0.0, fert_ha - 100.0)
            w_pen = water_weight * 22000.0 * meta["water"] * w_stress
            r_pen = risk_weight * 0.25 * rev_ha * meta["drought_sens"] * d_risk
            net_util = rev_ha - cost_ha - w_pen - r_pen

            # Bandit theta score
            A_inv = np.linalg.inv(b_v2["A_mats"][crop])
            theta = A_inv @ b_v2["b_vecs"][crop]
            bandit_score_ha = float((theta @ state_vec) * 10000.0)

            ranked.append({
                "crop": crop,
                "grown_historically": crop in hist_crops,
                "pred_yield_t_ha": yp["yield_t_ha"],
                "ci90_low_t_ha": yp["ci90_low_t_ha"],
                "ci90_high_t_ha": yp["ci90_high_t_ha"],
                "msp_inr_qtl": msp_val,
                "gross_rev_inr_ha": round(rev_ha, 0),
                "input_cost_inr_ha": round(cost_ha, 0),
                "water_penalty_inr_ha": round(w_pen, 0),
                "drought_penalty_inr_ha": round(r_pen, 0),
                "net_rl_utility_inr_ha": round(net_util, 0),
                "total_farm_utility_inr": round(net_util * area_ha, 0),
                "bandit_expected_inr_ha": round(bandit_score_ha, 0),
                "water_intensity": meta["water"],
                "drought_sensitivity": meta["drought_sens"],
            })

        ranked.sort(key=lambda r: r["net_rl_utility_inr_ha"], reverse=True)
        drift_alert = imd_dep <= -20.0
        return {
            "district_profile": dist_row.to_dict(),
            "soil_weather_top5": cr_top3,
            "mlp_bandit_top1": self.cr_bundle["classes"][int(np.argmax(mlp_probs))],
            "mlp_bandit_conf": round(float(np.max(mlp_probs)), 4),
            "ranked_crops": ranked,
            "concept_drift_alert": drift_alert,
            "concept_drift_reason": (
                f"Active Monsoon Deficit ({imd_dep:+.0f}% vs Normal) -> Trigger RL Exploration Boost"
                if drift_alert
                else f"Normal Regime (IMD Rainfall Departure {imd_dep:+.0f}%)"
            ),
        }

    def exact_shapley_explain(self, soil_weather_vec: list[float], target_crop: str | None = None) -> dict:
        """Module 7a: 100% Exact Shapley Values across all 2^7 = 128 feature subsets."""
        feat_names = self.cr_bundle["features"]
        M = len(feat_names)
        x_raw = np.asarray([soil_weather_vec], dtype=float)
        x_scaled = self.cr_bundle["scaler"].transform(x_raw)[0]
        base_scaled = np.zeros(M, dtype=float)  # Train distribution mean in standardized space

        probs = self.cr_bundle["mlp_rl"].predict_proba(x_scaled.reshape(1, -1))[0]
        if target_crop and target_crop in self.cr_bundle["classes"]:
            cls_idx = self.cr_bundle["classes"].index(target_crop)
        else:
            cls_idx = int(np.argmax(probs))
        chosen_crop = self.cr_bundle["classes"][cls_idx]

        # Build all 128 subsets in one vectorized batch
        masks = np.array([[(m >> i) & 1 for i in range(M)] for m in range(1 << M)], dtype=float)
        X_batch = masks * x_scaled + (1.0 - masks) * base_scaled
        v = self.cr_bundle["mlp_rl"].predict_proba(X_batch)[:, cls_idx]

        shap_vals = np.zeros(M, dtype=float)
        fact = [math.factorial(k) for k in range(M + 1)]
        for i in range(M):
            bit = 1 << i
            for mask in range(1 << M):
                if mask & bit:
                    continue
                s_len = mask.bit_count()
                weight = (fact[s_len] * fact[M - s_len - 1]) / fact[M]
                shap_vals[i] += weight * (v[mask | bit] - v[mask])

        rows = [
            {
                "feature": feat_names[i],
                "input_value": round(float(soil_weather_vec[i]), 2),
                "shapley_contribution": round(float(shap_vals[i]), 5),
            }
            for i in range(M)
        ]
        rows.sort(key=lambda r: abs(r["shapley_contribution"]), reverse=True)
        return {
            "explained_crop": chosen_crop,
            "baseline_prob": round(float(v[0]), 4),
            "predicted_prob": round(float(v[-1]), 4),
            "shapley_sum_check": round(float(v[0] + shap_vals.sum() - v[-1]), 7),
            "attributions": rows,
        }

    def counterfactual_soil_doctor(
        self,
        soil_weather_vec: list[float],
        dist_row: pd.Series,
        area_ha: float = 2.0,
    ) -> dict:
        """Module 4: Minimal-cost (ΔN, ΔP, ΔK, ΔpH) fertilizer counterfactuals + micronutrient alerts."""
        x0 = np.asarray(soil_weather_vec, dtype=float)
        scaler = self.cr_bundle["scaler"]
        rf = self.cr_bundle["rf_rl"]
        mlp = self.cr_bundle["mlp_rl"]
        classes = self.cr_bundle["classes"]

        p0 = 0.65 * rf.predict_proba(scaler.transform([x0]))[0] + 0.35 * mlp.predict_proba(scaler.transform([x0]))[0]
        cur_idx = int(np.argmax(p0))
        cur_crop = classes[cur_idx]

        # Generate diverse realistic soil amendment candidates (fixing weather x0[3,4,6])
        rng = np.random.default_rng(7)
        deltas = np.column_stack([
            rng.uniform(-20.0, 95.0, size=1400),  # ΔN
            rng.uniform(-15.0, 65.0, size=1400),  # ΔP
            rng.uniform(-15.0, 65.0, size=1400),  # ΔK
            rng.uniform(-1.4, 1.4, size=1400),    # ΔpH
        ])
        X_cand = np.tile(x0, (len(deltas), 1))
        X_cand[:, 0] = np.clip(x0[0] + deltas[:, 0], 0.0, 145.0)
        X_cand[:, 1] = np.clip(x0[1] + deltas[:, 1], 5.0, 145.0)
        X_cand[:, 2] = np.clip(x0[2] + deltas[:, 2], 5.0, 205.0)
        X_cand[:, 5] = np.clip(x0[5] + deltas[:, 3], 3.8, 9.2)

        actual_d = np.column_stack([
            X_cand[:, 0] - x0[0],
            X_cand[:, 1] - x0[1],
            X_cand[:, 2] - x0[2],
            X_cand[:, 5] - x0[5],
        ])
        costs = (
            np.maximum(0.0, actual_d[:, 0]) * SOIL_FIX_COSTS["n_inr_per_kg"]
            + np.maximum(0.0, actual_d[:, 1]) * SOIL_FIX_COSTS["p_inr_per_kg"]
            + np.maximum(0.0, actual_d[:, 2]) * SOIL_FIX_COSTS["k_inr_per_kg"]
            + np.abs(actual_d[:, 3]) * SOIL_FIX_COSTS["ph_inr_per_unit"]
        )

        cand_probs = rf.predict_proba(scaler.transform(X_cand))
        prescriptions = []
        for idx, cname in enumerate(classes):
            if idx == cur_idx:
                continue
            valid = cand_probs[:, idx] >= 0.45
            if not np.any(valid):
                continue
            v_idx = np.where(valid)[0]
            # Pick lowest-cost counterfactual weighted softly against borderline confidence
            score = costs[v_idx] + (1.0 - cand_probs[v_idx, idx]) * 2500.0
            best_pos = int(v_idx[int(np.argmin(score))])
            best_prob = float(cand_probs[best_pos, idx])
            kg_crop = CR22_TO_KG_CROP.get(cname)
            msp_val = float(self.msp.get(self.agronomy[kg_crop]["msp_key"], 0.0)) if kg_crop in self.agronomy else 0.0

            prescriptions.append({
                "target_crop": cname,
                "current_prob": round(float(p0[idx]), 3),
                "unlocked_prob": round(best_prob, 3),
                "delta_N": round(float(actual_d[best_pos, 0]), 1),
                "delta_P": round(float(actual_d[best_pos, 1]), 1),
                "delta_K": round(float(actual_d[best_pos, 2]), 1),
                "delta_pH": round(float(actual_d[best_pos, 3]), 2),
                "fix_cost_inr_ha": round(float(costs[best_pos]), 0),
                "total_fix_cost_inr": round(float(costs[best_pos] * area_ha), 0),
                "msp_inr_qtl": msp_val if msp_val > 0 else None,
            })

        prescriptions.sort(key=lambda r: (-(r["msp_inr_qtl"] or 0), r["fix_cost_inr_ha"]))

        # District micronutrient & salinity alerts
        micro_alerts = []
        checks = [
            ("sh_zn_def_pct", "Zinc (Zn)", "Apply 25 kg/ha Zinc Sulphate"),
            ("sh_fe_def_pct", "Iron (Fe)", "Foliar spray 0.5% Ferrous Sulphate"),
            ("sh_b_def_pct", "Boron (B)", "Soil apply 10 kg/ha Borax"),
            ("sh_s_def_pct", "Sulphur (S)", "Supplement 20-30 kg/ha Gypsum/SSP"),
            ("sh_oc_def_pct", "Organic Carbon", "Incorporate FYM / green manure compost"),
        ]
        for col, label, action in checks:
            val = float(dist_row.get(col, 0.0))
            if val >= 30.0:
                micro_alerts.append({"nutrient": label, "district_deficiency_pct": round(val, 1), "remedy": action})

        sal = float(dist_row.get("saline_pct", 0.0))
        if sal >= 10.0:
            micro_alerts.append({"nutrient": "Soil Salinity (EC)", "district_deficiency_pct": round(sal, 1), "remedy": "Leach salts / choose salt-tolerant cultivar + gypsum"})

        return {
            "current_crop": cur_crop,
            "current_conf": round(float(p0[cur_idx]), 3),
            "prescriptions": prescriptions[:8],
            "micronutrient_alerts": micro_alerts,
        }

    def climate_shock_simulator(
        self,
        soil_weather_vec: list[float],
        state: str,
        district: str,
        season: str,
        target_crop: str,
        area_ha: float = 2.0,
    ) -> list[dict]:
        """Module 5: Climate stress-test scenarios across suitability + conformal yield intervals."""
        dist_row = self.lookup_district(state, district)
        sw_base = self._season_weather_for_district(dist_row, season)
        x0 = np.asarray(soil_weather_vec, dtype=float)
        scaler = self.cr_bundle["scaler"]
        rf = self.cr_bundle["rf_rl"]
        classes = self.cr_bundle["classes"]

        scenarios = [
            ("Baseline (Normal)", 1.00, 0.0, 0.0),
            ("Moderate Drought (-30% Rain, +1.5°C)", 0.70, 1.5, -8.0),
            ("Severe Drought (-50% Rain, +2.5°C)", 0.50, 2.5, -15.0),
            ("Heatwave (+3.5°C, Dry)", 0.85, 3.5, -12.0),
            ("Excess Monsoon (+40% Rain, Wet)", 1.40, -1.0, 8.0),
        ]

        results = []
        base_yield = None
        for label, r_mult, dt_c, dh_pct in scenarios:
            x_sc = x0.copy()
            x_sc[3] = x0[3] + dt_c
            x_sc[4] = np.clip(x0[4] + dh_pct, 12.0, 99.0)
            x_sc[6] = max(15.0, x0[6] * r_mult)
            probs = rf.predict_proba(scaler.transform([x_sc]))[0]
            top_i = int(np.argmax(probs))

            w_ovr = {
                "temp_mean_c": sw_base["temp_mean_c"] + dt_c,
                "temp_max_c": sw_base["temp_max_c"] + dt_c * 1.15,
                "temp_min_c": sw_base["temp_min_c"] + dt_c * 0.85,
                "humidity_pct": float(np.clip(sw_base["humidity_pct"] + dh_pct, 12.0, 99.0)),
                "rainfall_mm": max(10.0, sw_base["rainfall_mm"] * r_mult),
            }
            yp = self.predict_fused_yield(dist_row, target_crop, season, area_ha, weather_override=w_ovr)
            if base_yield is None:
                base_yield = max(yp["yield_t_ha"], 0.01)

            # Agronomic drought resilience adjustment for extreme shock scenarios beyond historical range
            sens = float(self.agronomy.get(target_crop, {}).get("drought_sens", 0.5))
            stress_factor = max(0.35, 1.0 - max(0.0, (1.0 - r_mult)) * sens * 0.75 - max(0.0, dt_c - 1.0) * 0.04)
            raw_adj = yp["yield_t_ha"] * stress_factor
            if r_mult < 1.0:
                raw_adj = min(raw_adj, base_yield * stress_factor)
            shock_yield = round(raw_adj, 3)

            results.append({
                "scenario": label,
                "soil_model_top_crop": classes[top_i],
                "soil_model_conf": round(float(probs[top_i]), 3),
                "model_yield_t_ha": yp["yield_t_ha"],
                "stress_adjusted_yield_t_ha": shock_yield,
                "ci90_low_t_ha": round(yp["ci90_low_t_ha"] * stress_factor, 3),
                "ci90_high_t_ha": round(yp["ci90_high_t_ha"] * stress_factor, 3),
                "yield_retention_pct": round((shock_yield / base_yield) * 100.0, 1),
            })
        return results

    def plan_crop_rotation_mdp(self, state: str, district: str, start_season: str = "Kharif") -> dict:
        """Module 2: Execute district-parameterized Bellman 3-Season MDP Policy (Kharif -> Rabi -> Summer)."""
        dist_row = self.lookup_district(state, district)
        mdp = self.v2_bundle["mdp_v2"]
        Q = mdp["Q"]
        actions = mdp["actions"]
        act_names = mdp["act_names"]
        n_mult = mdp["n_fert_mult"]
        w_mult = mdp["w_avail_mult"]

        # Map district soil N deficiency & water stress into initial discrete state
        n_def = float(dist_row.get("sh_n_def_pct", 50.0))
        n_lvl = 0 if n_def >= 60.0 else (1 if n_def >= 30.0 else 2)
        ws = float(dist_row.get("water_stress_index", 0.4))
        w_lvl = 0 if ws >= 0.55 else (1 if ws >= 0.25 else 2)
        season_idx = {"Kharif": 0, "Rabi": 1, "Summer": 2}.get(start_season.strip().title(), 0)
        season_labels = ["Kharif", "Rabi", "Summer"]
        n_labels = ["Low N", "Moderate N", "High N"]
        w_labels = ["Water-Stressed", "Moderate Water", "Water-Adequate"]

        archetype_examples = {
            "Paddy_WaterIntensive": "Rice / Paddy",
            "Cereal_Maize_Wheat": "Kharif Maize / Rabi Wheat",
            "Pulse_NitrogenFixer": "Gram (Chana) / Moong / Arhar-Tur",
            "Oilseed_Balanced": "Soyabean / Rapeseed & Mustard / Groundnut",
            "Millet_DroughtSafe": "Bajra / Jowar / Ragi",
            "GreenManure_Fallow": "Sunhemp Green Manure / Soil Rest",
        }

        schedule = []
        total_val = 0.0
        cur_n, cur_w, cur_s = n_lvl, w_lvl, season_idx
        for step in range(3):
            a_i = int(np.argmax(Q[cur_s, cur_n, cur_w]))
            act = act_names[a_i]
            m = actions[act]
            water_pen = 24000.0 * m["water_use"] if cur_w == 0 else (7000.0 * m["water_use"] if cur_w == 1 else 0.0)
            step_net = m["base_profit"] * n_mult[cur_n] * w_mult[cur_w] - water_pen
            total_val += step_net

            schedule.append({
                "step": step + 1,
                "season": season_labels[cur_s],
                "soil_n_state": n_labels[cur_n],
                "water_state": w_labels[cur_w],
                "recommended_action": act,
                "example_indian_crops": archetype_examples[act],
                "expected_net_inr_ha": round(step_net, 0),
                "q_value_horizon": round(float(Q[cur_s, cur_n, cur_w, a_i]), 0),
                "soil_n_effect": "+N Fixing" if m["n_delta"] > 0 else ("Neutral" if m["n_delta"] == 0 else "-N Consuming"),
            })
            monsoon_bonus = 1 if cur_s == 2 else 0
            cur_n = int(np.clip(cur_n + m["n_delta"], 0, 2))
            cur_w = int(np.clip(cur_w + m["w_delta"] + monsoon_bonus, 0, 2))
            cur_s = (cur_s + 1) % 3

        return {
            "initial_state": f"{season_labels[season_idx]} | {n_labels[n_lvl]} | {w_labels[w_lvl]}",
            "district_cropping_intensity": round(float(dist_row.get("cropping_intensity", 1.35)), 2),
            "total_3season_expected_net_inr_ha": round(total_val, 0),
            "schedule": schedule,
        }

    def optimize_crop_portfolio(
        self,
        state: str,
        district: str,
        season: str,
        area_ha: float = 4.0,
        risk_aversion: float = 0.6,
        water_weight: float = 1.0,
    ) -> dict:
        """Module 6: Markowitz Mean-Variance Crop Portfolio Optimization over historical district yield covariance."""
        dist_row = self.lookup_district(state, district)
        st_n = str(dist_row["state_norm"])
        dt_n = str(dist_row["district_norm"])
        ssn = season.strip().title()
        w_stress = float(dist_row["water_stress_index"])
        dcs = self.cov["dcs_stats"]

        elig = set(self.agronomy.keys())
        sub = dcs[(dcs["state_norm"] == st_n) & (dcs["district_norm"] == dt_n) & (dcs["season_norm"] == ssn) & (dcs["Crop"].isin(elig))]
        if len(sub) < 3:
            sub = dcs[(dcs["state_norm"] == st_n) & (dcs["district_norm"] == dt_n) & (dcs["Crop"].isin(elig))]
        if len(sub) < 3:
            sub = dcs[(dcs["state_norm"] == st_n) & (dcs["Crop"].isin(elig))].groupby("Crop", as_index=False)[["mean_yield", "std_yield"]].mean()

        sub = sub.drop_duplicates("Crop").copy()
        if not sub.empty:
            sub["_est_rev"] = sub.apply(
                lambda r: float(r["mean_yield"]) * 10.0 * float(self.msp.get(self.agronomy[r["Crop"]]["msp_key"], 2500.0)) - self.agronomy[r["Crop"]]["cost_ha"],
                axis=1,
            )
            sub = sub.sort_values("_est_rev", ascending=False).head(8)
        crops = sub["Crop"].tolist()
        if len(crops) < 2:
            crops = ["Rice", "Maize", "Moong(Green Gram)"]
            mu = np.array([28000.0, 25000.0, 24000.0])
            cov_mat = np.diag([14000.0**2, 9500.0**2, 7000.0**2])
        else:
            corr_df = self.cov["state_corr"].get(st_n, self.cov["nat_corr"])
            mu_list, sd_list = [], []
            for _, r in sub.iterrows():
                c = r["Crop"]
                meta = self.agronomy[c]
                msp_v = float(self.msp.get(meta["msp_key"], 2500.0))
                rev = float(r["mean_yield"]) * 10.0 * msp_v
                net = rev - meta["cost_ha"] - water_weight * 22000.0 * meta["water"] * w_stress
                sd = max(2500.0, float(r["std_yield"]) * 10.0 * msp_v)
                mu_list.append(net)
                sd_list.append(sd)

            mu = np.asarray(mu_list, dtype=float)
            sd_arr = np.asarray(sd_list, dtype=float)
            k = len(crops)
            corr = np.eye(k)
            for i in range(k):
                for j in range(i + 1, k):
                    if crops[i] in corr_df.index and crops[j] in corr_df.columns:
                        val = float(corr_df.loc[crops[i], crops[j]])
                        val = float(np.clip(val, -0.5, 0.85))
                    else:
                        val = 0.15
                    corr[i, j] = corr[j, i] = val
            cov_mat = np.outer(sd_arr, sd_arr) * corr + np.eye(k) * 1e5

        # Scale returns and covariance into Rs 10,000/ha units so SLSQP converges reliably
        mu_s = mu / 10000.0
        cov_s = cov_mat / (10000.0 ** 2)

        def solve_weights(lam: float, max_cap: float = 0.65) -> np.ndarray:
            k = len(crops)
            w0 = np.ones(k) / k
            bounds = [(0.0, min(1.0, max_cap)) if k >= 2 else (0.0, 1.0)] * k
            cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

            def obj(w: np.ndarray) -> float:
                ret = float(w @ mu_s)
                sd = float(np.sqrt(max(float(w @ cov_s @ w), 1e-8)))
                return -(ret - lam * sd)

            def jac(w: np.ndarray) -> np.ndarray:
                cw = cov_s @ w
                sd = float(np.sqrt(max(float(w @ cw), 1e-8)))
                return -(mu_s - lam * (cw / sd))

            res = minimize(obj, w0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-9, "maxiter": 250})
            w = np.clip(res.x if res.success else w0, 0.0, 1.0)
            return w / max(w.sum(), 1e-9)

        w_opt = solve_weights(risk_aversion, max_cap=0.65)
        port_ret = float(w_opt @ mu)
        port_sd = float(np.sqrt(w_opt @ cov_mat @ w_opt))

        allocations = []
        for i, c in enumerate(crops):
            if w_opt[i] >= 0.03:
                allocations.append({
                    "crop": c,
                    "weight_pct": round(float(w_opt[i] * 100.0), 1),
                    "allocated_ha": round(float(w_opt[i] * area_ha), 2),
                    "expected_net_inr_ha": round(float(mu[i]), 0),
                    "yield_risk_std_inr_ha": round(float(np.sqrt(cov_mat[i, i])), 0),
                })
        allocations.sort(key=lambda r: r["weight_pct"], reverse=True)

        frontier = []
        for lam in np.linspace(0.0, 2.5, 10):
            wf = solve_weights(float(lam), max_cap=0.85)
            frontier.append({
                "risk_aversion": round(float(lam), 2),
                "expected_return_inr_ha": round(float(wf @ mu), 0),
                "volatility_inr_ha": round(float(np.sqrt(wf @ cov_mat @ wf)), 0),
            })

        return {
            "allocations": allocations,
            "portfolio_expected_net_inr_ha": round(port_ret, 0),
            "portfolio_total_farm_inr": round(port_ret * area_ha, 0),
            "portfolio_volatility_inr_ha": round(port_sd, 0),
            "sharpe_ratio_proxy": round(port_ret / max(port_sd, 1.0), 2),
            "efficient_frontier": frontier,
        }

    def submit_rl_feedback(
        self,
        soil_weather_vec: list[float],
        confirmed_crop: str,
        persist: bool = True,
        state: str | None = None,
        district: str | None = None,
    ) -> dict:
        """Module 7b: Live Test-Then-Train RL Feedback across Soil-Weather MLP & Multi-Objective Bandit."""
        raw_clean = confirmed_crop.strip().lower()
        cr_aliases = {
            "paddy": "rice",
            "gram": "chickpea",
            "gram (chana)": "chickpea",
            "moong": "mungbean",
            "moong(green gram)": "mungbean",
            "urad": "blackgram",
            "arhar/tur": "pigeonpeas",
            "tur": "pigeonpeas",
            "masoor": "lentil",
            "cotton(lint)": "cotton",
        }
        crop_low = cr_aliases.get(raw_clean, raw_clean)
        classes = self.cr_bundle["classes"]

        ag_map = {k.lower(): k for k in self.v2_bundle["bandit_v2"]["crop_list"]}
        ag_aliases = {
            "chickpea": "Gram",
            "blackgram": "Urad",
            "mungbean": "Moong(Green Gram)",
            "pigeonpeas": "Arhar/Tur",
            "lentil": "Masoor",
            "cotton": "Cotton(lint)",
            "soybean": "Soyabean",
            "paddy": "Rice",
            "mustard": "Rapeseed & Mustard",
        }
        ag_key = ag_map.get(raw_clean) or ag_aliases.get(raw_clean)

        if crop_low not in classes and ag_key is None:
            raise ValueError(
                f"'{confirmed_crop}' not recognized. Soil-Weather RL classes={classes}; "
                f"Regional Bandit crops={sorted(ag_map.values())}"
            )

        event: dict = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "confirmed_crop": raw_clean,
            "inputs": [round(float(v), 3) for v in soil_weather_vec],
            "predicted_before": None,
            "reward": 1.0,
            "prob_before": 0.0,
            "prob_after": 0.0,
            "bandit_before_inr_ha": None,
            "bandit_after_inr_ha": None,
            "rl_engines_updated": [],
        }

        if crop_low in classes:
            x_raw = np.asarray([soil_weather_vec], dtype=float)
            x_scaled = self.cr_bundle["scaler"].transform(x_raw)
            mlp = self.cr_bundle["mlp_rl"]
            probs_before = mlp.predict_proba(x_scaled)[0]
            pred_before = classes[int(np.argmax(probs_before))]
            fb_idx = classes.index(crop_low)
            prob_before = float(probs_before[fb_idx])
            reward = 1.0 if pred_before == crop_low else -1.0
            for _ in range(1 if reward > 0 else 4):
                mlp.partial_fit(x_scaled, [fb_idx], classes=np.arange(len(classes)))
            prob_after = float(mlp.predict_proba(x_scaled)[0][fb_idx])

            event["confirmed_crop"] = crop_low
            event["predicted_before"] = pred_before
            event["reward"] = reward
            event["prob_before"] = round(prob_before, 4)
            event["prob_after"] = round(prob_after, 4)
            event["rl_engines_updated"].append("MLP_Contextual_Bandit")

        if ag_key is not None:
            dist_row = self.lookup_district(state or "Punjab", district or "Ludhiana")
            b_v2 = self.v2_bundle["bandit_v2"]
            sv = np.array([
                float(soil_weather_vec[5]),
                float(dist_row["soil_total_n_g_kg_0_30cm"]),
                float(dist_row["annual_rainfall_mm"]) / 1000.0,
                float(soil_weather_vec[3]) / 30.0,
                float(dist_row["water_stress_index"]),
                float(dist_row["drought_risk_index"]),
                float(dist_row["soil_fertility_index"]),
                1.0,
            ], dtype=float)
            A_m = b_v2["A_mats"][ag_key]
            b_v = b_v2["b_vecs"][ag_key]
            before_val = float((np.linalg.inv(A_m) @ b_v) @ sv) * 10000.0
            target_reward = max(before_val / 10000.0 + 1.5, 6.0)
            b_v2["A_mats"][ag_key] = A_m + np.outer(sv, sv)
            b_v2["b_vecs"][ag_key] = b_v + target_reward * sv
            after_val = float((np.linalg.inv(b_v2["A_mats"][ag_key]) @ b_v2["b_vecs"][ag_key]) @ sv) * 10000.0

            event["bandit_crop"] = ag_key
            event["bandit_before_inr_ha"] = round(before_val, 0)
            event["bandit_after_inr_ha"] = round(after_val, 0)
            event["rl_engines_updated"].append("Multi_Objective_District_Bandit")

        if persist:
            joblib.dump(self.cr_bundle, MODELS_DIR / "crop_recommendation_rl_bundle.joblib", compress=3)
            joblib.dump(self.v2_bundle, MODELS_DIR / "agriguide_v2_bundle.joblib", compress=3)
            log_path = MODELS_DIR / "live_rl_feedback_log.json"
            hist = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
            hist.append(event)
            log_path.write_text(json.dumps(hist, indent=2), encoding="utf-8")

        return event
