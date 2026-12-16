"""AgriGuide AI v3.0 — Pure Console Output & Live RL Decision CLI (No Frontend / Map).

Runs interactively (`python scripts/18_agriguide_console.py`) or via CLI flags:
    python scripts/18_agriguide_console.py --state Karnataka --district Mandya --season Kharif --area 2.5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agriguide_v2_engine import AgriGuideV2Engine, MODELS_DIR


def prompt_float(label: str, default: float) -> float:
    raw = input(f"  {label} [default={default}]: ").strip()
    return float(raw) if raw else default


def prompt_str(label: str, default: str) -> str:
    raw = input(f"  {label} [default={default}]: ").strip()
    return raw if raw else default


def print_header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def print_model_accuracy_summary() -> None:
    print_header("AGRIGUIDE AI v3.0 — VERIFIED MODEL ACCURACY BENCHMARKS")
    v3_path = MODELS_DIR / "v3_web_metrics.json"
    v2_path = MODELS_DIR / "v2_metrics.json"
    if v3_path.exists():
        v3 = json.loads(v3_path.read_text(encoding="utf-8"))
        t1 = v3["task1_crop_recommendation_v3"]
        t2 = v3["task2_india_district_crop_v3"]
        t3 = v3["task3_web_fused_yield_production_v3"]
        yu = t3["yield_unfiltered_exact_98100_test"]
        yh = t3["yield_unit_hygiene_test"]
        print(f"  [Task 1] Soil-Weather Crop Rec (22 crops) : Static Voting={t1['static_weighted_voting_acc']*100:.2f}% | ET RL={t1['et_rl_overall_acc']*100:.2f}% (Batches: {t1['et_rl_batch_accs']})")
        print(f"  [Task 2] India District Crop (32 crops)   : Unseen-Dist 70/30 v1={t2['district_grouped_70_30']['v1_unfused_rf_acc']*100:.2f}% -> v3={t2['district_grouped_70_30']['v3_fused_acc']*100:.2f}% (Top-3={t2['district_grouped_70_30']['v3_fused_top3_acc']*100:.2f}%)")
        print(f"                                              Chronological RL v1={t2['chronological_rl_2010_2015']['v1_rl_rf_acc']*100:.2f}% -> v3={t2['chronological_rl_2010_2015']['v3_rl_ensemble_acc']*100:.2f}% (Top-3={t2['chronological_rl_2010_2015']['v3_rl_ensemble_top3']*100:.2f}%)")
        print(f"  [Task 3] Yield (Tonnes/ha, 98,100 test)   : v1 Unfused R2={yu['v1_unfused_rf_r2']:.4f} -> v2 Local R2={yu['v2_local_hgb_r2']:.4f} -> v3 Web-Fused HGB R2={yu['v3_web_fused_hgb_r2']:.4f} (Stack R2={yu['v3_web_fused_stack_r2']:.4f})")
        print(f"           Yield Unit-Hygiene (Plausible)   : R2={yh['v3_hygiene_hgb_r2']:.4f} (Stack={yh['v3_hygiene_stack_r2']:.4f}, MAE={yh['v3_hygiene_mae']:.4f} t/ha, removed {yh['extreme_unit_corruptions_removed']} typo rows)")
        print(f"           Conformal 90% Interval Coverage  : {t3['conformal_90_observed_coverage']*100:.2f}% observed (Median width={t3['conformal_median_width_t_ha']:.3f} t/ha)")
        print(f"           Production (Tonnes) RL R2        : {t3['production_tonnes_v3_rl_r2']:.4f} (MAE={t3['production_tonnes_v3_mae']:,.2f} tonnes)")
    if v2_path.exists():
        v2 = json.loads(v2_path.read_text(encoding="utf-8"))
        b2 = v2["module2_multi_objective_rl_bandit"]
        print(f"  [RL-Obj] Profit-Water-Drought RL Bandit   : Rs {b2['rl_bandit_mean_net_utility_inr_ha']:,.0f}/ha vs Hist Rs {b2['historical_crop_mean_net_utility_inr_ha']:,.0f}/ha (+{b2['utility_gain_over_historical_pct']:.1f}%, Water -{b2['water_overdraft_reduction_pct']:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="AgriGuide AI v3.0 — Pure Console Multi-Objective ML + RL Runner")
    parser.add_argument("--state", type=str, default=None)
    parser.add_argument("--district", type=str, default=None)
    parser.add_argument("--season", type=str, default=None)
    parser.add_argument("--area", type=float, default=None)
    parser.add_argument("--n", type=float, default=None)
    parser.add_argument("--p", type=float, default=None)
    parser.add_argument("--k", type=float, default=None)
    parser.add_argument("--temp", type=float, default=None)
    parser.add_argument("--humidity", type=float, default=None)
    parser.add_argument("--ph", type=float, default=None)
    parser.add_argument("--rainfall", type=float, default=None)
    parser.add_argument("--water-weight", type=float, default=1.0)
    parser.add_argument("--risk-weight", type=float, default=1.0)
    parser.add_argument("--risk-aversion", type=float, default=0.7)
    parser.add_argument("--feedback", type=str, default=None)
    parser.add_argument("--save-rl", action="store_true")
    parser.add_argument("--skip-benchmarks", action="store_true")
    args = parser.parse_args()

    interactive = args.state is None and args.n is None
    if interactive:
        print("=== AgriGuide AI v3.0 Console Input ===")
        state = prompt_str("State", "Karnataka")
        district = prompt_str("District", "Mandya")
        season = prompt_str("Season (Kharif/Rabi/Summer/Whole Year)", "Kharif")
        area = prompt_float("Farm Area (hectares)", 2.5)
        n_v = prompt_float("Nitrogen N", 85.0)
        p_v = prompt_float("Phosphorus P", 42.0)
        k_v = prompt_float("Potassium K", 43.0)
        ph_v = prompt_float("Soil pH", 6.6)
        t_v = prompt_float("Temperature (°C)", 24.5)
        h_v = prompt_float("Relative Humidity (%)", 80.0)
        r_v = prompt_float("Rainfall (mm)", 210.0)
    else:
        state = args.state or "Karnataka"
        district = args.district or "Mandya"
        season = args.season or "Kharif"
        area = args.area if args.area is not None else 2.5
        n_v = args.n if args.n is not None else 85.0
        p_v = args.p if args.p is not None else 42.0
        k_v = args.k if args.k is not None else 43.0
        ph_v = args.ph if args.ph is not None else 6.6
        t_v = args.temp if args.temp is not None else 24.5
        h_v = args.humidity if args.humidity is not None else 80.0
        r_v = args.rainfall if args.rainfall is not None else 210.0

    if not args.skip_benchmarks:
        print_model_accuracy_summary()

    eng = AgriGuideV2Engine()
    soil_vec = [float(n_v), float(p_v), float(k_v), float(t_v), float(h_v), float(ph_v), float(r_v)]
    dist_row = eng.lookup_district(state, district)

    # District Web Telemetry Context
    print_header(f"DISTRICT TELEMETRY — {dist_row['district_display'].upper()}, {dist_row['state_display'].upper()} ({season.upper()}, {area} ha)")
    print(f"  Groundwater Depth  : {dist_row['gw_depth_m']:.2f} m (Water Stress Index: {dist_row['water_stress_index']:.2f})")
    print(f"  NASA POWER (Annual): Root Moisture GWETROOT={dist_row.get('nasa_annual_gwet_root', float('nan')):.3f} | Solar={dist_row.get('nasa_annual_solar', float('nan')):.2f} | Rain={dist_row.get('nasa_annual_rain_mm', float('nan')):.0f} mm")
    print(f"  Soil & Inputs      : pH={dist_row['soil_ph_h2o_0_30cm']:.2f} | Fertility Idx={dist_row['soil_fertility_index']:.2f} | Fert={dist_row['fert_kg_per_ha']:.1f} kg/ha | Crop Intensity={dist_row['cropping_intensity']:.2f}x")
    print(f"  IMD Monsoon Status : Departure={dist_row['imd_cum_departure_pct']:+.0f}% ({dist_row['imd_cum_category']})")

    # 1. Multi-Objective RL Ranking
    rec = eng.recommend_multi_objective(soil_vec, state, district, season, area, args.water_weight, args.risk_weight)
    print(f"  Concept-Drift Flag : {'ALERT -> ' if rec['concept_drift_alert'] else 'OK -> '}{rec['concept_drift_reason']}")

    print_header("[1] 22-CROP SOIL RL + MULTI-OBJECTIVE PROFIT-WATER-DROUGHT RANKING")
    top22 = ", ".join(f"{x['crop']} ({x['probability']*100:.1f}%)" for x in rec["soil_weather_top5"][:3])
    print(f"  Soil-Weather 22-Crop RL Top-3 : {top22}")
    print(f"\n  {'Crop':20s} {'Yield(t/ha)':>11s} {'CI90 Range':>15s} {'MSP':>7s} {'WaterPen':>9s} {'DroughtPen':>10s} {'NetRL(Rs/ha)':>13s}")
    print("  " + "-" * 90)
    for row in rec["ranked_crops"][:7]:
        ci_str = f"[{row['ci90_low_t_ha']:.2f}-{row['ci90_high_t_ha']:.2f}]"
        print(
            f"  {row['crop']:20s} {row['pred_yield_t_ha']:11.3f} {ci_str:>15s} "
            f"{row['msp_inr_qtl']:7.0f} {row['water_penalty_inr_ha']:9,.0f} "
            f"{row['drought_penalty_inr_ha']:10,.0f} {row['net_rl_utility_inr_ha']:13,.0f}"
        )

    best_crop = rec["ranked_crops"][0]["crop"]

    # 2. Exact Shapley XAI
    print_header("[2] 100% EXACT SHAPLEY EXPLANATION (2^7 = 128 COALITIONS)")
    sh = eng.exact_shapley_explain(soil_vec)
    print(f"  Explained Crop: '{sh['explained_crop']}' (Baseline={sh['baseline_prob']*100:.2f}% -> Predicted={sh['predicted_prob']*100:.2f}%, Exact Check={sh['shapley_sum_check']:.2e})")
    for attr in sh["attributions"]:
        val = attr["shapley_contribution"]
        bar = ("+" if val >= 0 else "-") * int(min(28, round(abs(val) * 35)))
        print(f"    {attr['feature']:12s} ({attr['input_value']:6.1f}): {val:+.4f}  {bar}")

    # 3. Counterfactual Soil Doctor
    print_header("[3] COUNTERFACTUAL SOIL DOCTOR & DISTRICT MICRONUTRIENT ALERTS")
    doc = eng.counterfactual_soil_doctor(soil_vec, dist_row, area)
    print(f"  Current Prediction: {doc['current_crop']} ({doc['current_conf']*100:.1f}%)")
    if doc["prescriptions"]:
        print(f"  {'Target Crop':16s} {'dN':>6s} {'dP':>6s} {'dK':>6s} {'dpH':>6s} {'FixCost(Rs/ha)':>15s} {'Unlocked%':>10s}")
        for pr in doc["prescriptions"][:5]:
            print(f"  {pr['target_crop']:16s} {pr['delta_N']:+6.1f} {pr['delta_P']:+6.1f} {pr['delta_K']:+6.1f} {pr['delta_pH']:+6.2f} {pr['fix_cost_inr_ha']:15,.0f} {pr['unlocked_prob']*100:9.1f}%")
    if doc["micronutrient_alerts"]:
        print("  Micronutrient / Salinity Alerts:")
        for al in doc["micronutrient_alerts"]:
            print(f"    * {al['nutrient']} ({al['district_deficiency_pct']:.1f}% deficient): {al['remedy']}")

    # 4. Climate Shock Simulator
    print_header(f"[4] CLIMATE SHOCK & CONFORMAL STRESS SIMULATOR ({best_crop})")
    shocks = eng.climate_shock_simulator(soil_vec, state, district, season, best_crop, area)
    print(f"  {'Scenario':38s} {'Yield(t/ha)':>11s} {'CI90 Range':>15s} {'Retention':>10s} {'Soil Top-1':>12s}")
    for sc in shocks:
        ci_s = f"[{sc['ci90_low_t_ha']:.2f}-{sc['ci90_high_t_ha']:.2f}]"
        print(f"  {sc['scenario']:38s} {sc['stress_adjusted_yield_t_ha']:11.3f} {ci_s:>15s} {sc['yield_retention_pct']:9.1f}% {sc['soil_model_top_crop']:>12s}")

    # 5. 3-Season Crop Rotation MDP
    print_header("[5] 3-SEASON CROP ROTATION BELLMAN MDP (KHARIF -> RABI -> SUMMER)")
    mdp = eng.plan_crop_rotation_mdp(state, district, season)
    print(f"  Initial State: {mdp['initial_state']} | Cumulative 3-Season Net: Rs {mdp['total_3season_expected_net_inr_ha']:,.0f}/ha")
    for stp in mdp["schedule"]:
        print(f"  Step {stp['step']} ({stp['season']:6s}): {stp['recommended_action']:22s} [{stp['example_indian_crops']}] | Net Rs {stp['expected_net_inr_ha']:,.0f}/ha | {stp['soil_n_effect']}")

    # 6. Markowitz Crop Portfolio Optimizer
    print_header(f"[6] MARKOWITZ RISK-HEDGED CROP PORTFOLIO ({area} ha, risk_aversion={args.risk_aversion})")
    port = eng.optimize_crop_portfolio(state, district, season, area, args.risk_aversion, args.water_weight)
    print(f"  Portfolio Expected Net: Rs {port['portfolio_expected_net_inr_ha']:,.0f}/ha (Total Rs {port['portfolio_total_farm_inr']:,.0f}) | Volatility SD: Rs {port['portfolio_volatility_inr_ha']:,.0f}/ha | Return/Risk Ratio: {port['sharpe_ratio_proxy']:.2f}")
    for al in port["allocations"]:
        print(f"    * {al['crop']:20s}: {al['weight_pct']:5.1f}% ({al['allocated_ha']:5.2f} ha) | Exp Net Rs {al['expected_net_inr_ha']:,.0f}/ha")

    # 7. Live RL Feedback
    fb = args.feedback
    if interactive and fb is None:
        fb_in = input("\n[7] Live Test-Then-Train RL Feedback — enter confirmed crop name (or press Enter to skip): ").strip()
        fb = fb_in if fb_in else None
    if fb:
        print_header("[7] LIVE TEST-THEN-TRAIN RL POLICY UPDATE")
        try:
            ev = eng.submit_rl_feedback(soil_vec, fb, persist=args.save_rl, state=state, district=district)
            print(f"  Engines Updated: {', '.join(ev['rl_engines_updated'])} (Persisted={args.save_rl})")
            if "MLP_Contextual_Bandit" in ev["rl_engines_updated"]:
                print(f"  [Soil-Weather MLP] Predicted Before={ev['predicted_before']} | Confirmed={ev['confirmed_crop']} | Reward={ev['reward']:+.1f} | Prob: {ev['prob_before']*100:.2f}% -> {ev['prob_after']*100:.2f}%")
            if "Multi_Objective_District_Bandit" in ev["rl_engines_updated"]:
                print(f"  [Regional Bandit] Crop={ev['bandit_crop']} | Expected Policy Utility: Rs {ev['bandit_before_inr_ha']:,.0f}/ha -> Rs {ev['bandit_after_inr_ha']:,.0f}/ha")
        except ValueError as exc:
            print(f"  Skipped RL Feedback: {exc}")


if __name__ == "__main__":
    main()
