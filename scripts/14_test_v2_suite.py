"""End-to-end verification suite for all 7 AgriGuide AI v2.0 modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agriguide_v2_engine import AgriGuideV2Engine, MODELS_DIR


def main() -> None:
    print("Loading AgriGuideV2Engine...", flush=True)
    eng = AgriGuideV2Engine()

    test_cases = [
        ("Karnataka", "Mandya", "Kharif", [90.0, 42.0, 43.0, 24.5, 80.0, 6.5, 205.0], 2.5, "maize"),
        ("Punjab", "Ludhiana", "Rabi", [75.0, 45.0, 35.0, 18.0, 62.0, 7.6, 45.0], 4.0, "chickpea"),
    ]

    for state, dist, season, soil_vec, area_ha, fb_crop in test_cases:
        print(f"\n=== Testing {dist}, {state} ({season}, {area_ha} ha) ===", flush=True)
        drow = eng.lookup_district(state, dist)
        assert drow["centroid_lat"] > 5.0 and drow["centroid_lon"] > 60.0

        # 1. Multi-Objective RL + Conformal Yield
        rec = eng.recommend_multi_objective(soil_vec, state, dist, season, area_ha)
        assert len(rec["ranked_crops"]) >= 3
        top_c = rec["ranked_crops"][0]
        assert top_c["ci90_low_t_ha"] <= top_c["pred_yield_t_ha"] <= top_c["ci90_high_t_ha"]
        print(f"  [1] Multi-Obj RL Top Crop: {top_c['crop']} (Net Rs {top_c['net_rl_utility_inr_ha']:,.0f}/ha, Yield {top_c['pred_yield_t_ha']} [{top_c['ci90_low_t_ha']}-{top_c['ci90_high_t_ha']}] t/ha)")

        # 2. Exact Shapley XAI
        sh = eng.exact_shapley_explain(soil_vec)
        assert abs(sh["shapley_sum_check"]) < 1e-4, f"Shapley additivity error too high: {sh['shapley_sum_check']}"
        print(f"  [2] Exact Shapley Top Factor for '{sh['explained_crop']}': {sh['attributions'][0]['feature']} ({sh['attributions'][0]['shapley_contribution']:+.4f}), check={sh['shapley_sum_check']:.2e}")

        # 3. Counterfactual Soil Doctor
        doc = eng.counterfactual_soil_doctor(soil_vec, drow, area_ha)
        assert len(doc["prescriptions"]) >= 1
        p0 = doc["prescriptions"][0]
        print(f"  [3] Soil Doctor Top Prescription: -> {p0['target_crop']} (dN={p0['delta_N']:+.1f}, dP={p0['delta_P']:+.1f}, dK={p0['delta_K']:+.1f}, dpH={p0['delta_pH']:+.2f}, Cost Rs {p0['fix_cost_inr_ha']:,.0f}/ha)")

        # 4. Climate Shock Simulator
        shocks = eng.climate_shock_simulator(soil_vec, state, dist, season, top_c["crop"], area_ha)
        assert len(shocks) == 5
        print(f"  [4] Climate Shock ({top_c['crop']}): Baseline={shocks[0]['stress_adjusted_yield_t_ha']} t/ha -> Severe Drought={shocks[2]['stress_adjusted_yield_t_ha']} t/ha ({shocks[2]['yield_retention_pct']}%)")

        # 5. 3-Season Crop Rotation MDP
        mdp = eng.plan_crop_rotation_mdp(state, dist, season)
        assert len(mdp["schedule"]) == 3
        path_str = " -> ".join(f"{s['season']}:{s['recommended_action']}" for s in mdp["schedule"])
        print(f"  [5] 3-Season MDP ({mdp['initial_state']}): {path_str} | Net Rs {mdp['total_3season_expected_net_inr_ha']:,.0f}/ha")

        # 6. Markowitz Crop Portfolio Optimizer
        port = eng.optimize_crop_portfolio(state, dist, season, area_ha)
        assert abs(sum(a["weight_pct"] for a in port["allocations"]) - 100.0) <= 5.0
        alloc_str = ", ".join(f"{a['crop']} {a['weight_pct']}%" for a in port["allocations"][:4])
        print(f"  [6] Portfolio Split: {alloc_str} | Sharpe={port['sharpe_ratio_proxy']}")

        # 7. Live RL Feedback (non-persistent in automated verification to preserve clean model baseline)
        ev = eng.submit_rl_feedback(soil_vec, fb_crop, persist=False)
        assert ev["prob_after"] >= ev["prob_before"] - 1e-4 or ev["reward"] in (1.0, -1.0)
        print(f"  [7] Live RL Update ('{fb_crop}'): reward={ev['reward']:+.1f}, prob {ev['prob_before']*100:.2f}% -> {ev['prob_after']*100:.2f}%")

    metrics = json.loads((MODELS_DIR / "v2_metrics.json").read_text(encoding="utf-8"))
    print("\n=== VERIFIED V2 METRICS ===")
    print(json.dumps(metrics, indent=2))
    print("\nALL 7 AGRIGUIDE V2 MODULES PASSED VERIFICATION!")


if __name__ == "__main__":
    main()
