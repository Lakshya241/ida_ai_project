"""Generate updated AgriGuide_AI_Dataset_Accuracy_Papers.xlsx with all 12 datasets,
primary-verified research paper metrics/links, and AgriGuide v3 70/30 + RL benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "AgriGuide_AI_Dataset_Accuracy_Papers.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1B4332")
SUB_FILL = PatternFill("solid", fgColor="2D6A4F")
NEW_TAG_FILL = PatternFill("solid", fgColor="E6F4EA")
ALT_FILL = PatternFill("solid", fgColor="F4F9F4")
WHITE_FILL = PatternFill("solid", fgColor="FFFFFF")
BORDER = Border(
    left=Side(style="thin", color="D1D5DB"),
    right=Side(style="thin", color="D1D5DB"),
    top=Side(style="thin", color="D1D5DB"),
    bottom=Side(style="thin", color="D1D5DB"),
)


def auto_fit_sheet(ws: openpyxl.worksheet.worksheet.Worksheet, start_row: int, widths: list[int], rows: list[list[object]], highlight_from_idx: int | None = None) -> None:
    for i, row in enumerate(rows):
        r_idx = start_row + i
        if highlight_from_idx is not None and i >= highlight_from_idx:
            fill = NEW_TAG_FILL if i % 2 == 0 else ALT_FILL
        else:
            fill = ALT_FILL if i % 2 == 1 else WHITE_FILL

        max_lines = 1
        for c_idx, val in enumerate(row, start=1):
            txt = "" if val is None else str(val)
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = Font(name="Calibri", size=10, bold=(c_idx == 1), color="111827")
            cell.fill = fill
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
            w = max(widths[c_idx - 1] - 3, 10)
            lines = sum(max(1, (len(line) // w) + 1) for line in txt.split("\n"))
            max_lines = max(max_lines, lines)
        ws.row_dimensions[r_idx].height = max(34, max_lines * 15 + 10)

    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w


def build_sheet1_datasets(wb: openpyxl.Workbook) -> None:
    ws = wb.active
    ws.title = "Dataset_Accuracy_Papers"
    ws.views.sheetView[0].showGridLines = True

    ws.merge_cells("A1:D1")
    ws["A1"] = "AgriGuide AI v3.0 — All 12 Datasets Used, Paper-Confirmed Accuracy & Verified Paper Links"
    ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    ws["A1"].fill = HEADER_FILL
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:D2")
    ws["A2"] = "Updated with 5 free public web datasets (Rows 8–12 highlighted) | Metrics verified directly against primary abstracts & DOIs"
    ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="E9F5EE")
    ws["A2"].fill = SUB_FILL
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    headers = [
        "Dataset Name",
        "Dataset Link",
        "Accuracy / Metric Confirmed in Research Paper",
        "Research Paper Link (and Title)",
    ]
    ws.row_dimensions[4].height = 26
    for idx, h in enumerate(headers, start=1):
        c = ws.cell(row=4, column=idx, value=h)
        c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.border = BORDER
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    rows = [
        [
            "1. Crop Recommendation Dataset (PPT Slide 5 & Crop_recommendation.csv)",
            "https://www.kaggle.com/datasets/siddharthss/crop-recommendation-dataset",
            "Random Forest: 99.24% accuracy\nDecision Tree: 98.48% | LightGBM: 97.58% | SVM: 97.42% | KNN: 96.67% | MLP: 95.61%",
            "https://arxiv.org/abs/2412.16196\n(AgroXAI: Explainable AI-Driven Crop Recommendation System for Agriculture 4.0, IEEE BigData 2024)",
        ],
        [
            "2. India Agriculture Crop Production 1997–2021 (Link 1)",
            "https://www.kaggle.com/datasets/pyatakov/india-agriculture-crop-production/data",
            "Out-of-sample district rice yield (247 districts): CatBoost R2 = 0.82, RF R2 = 0.80, LightGBM R2 = 0.80, XGBoost R2 = 0.78.\nTuned RF yield regression (standard split): R2 = 0.99 (MSE = 0.045, MAE = 0.022).",
            "https://arxiv.org/abs/2403.07967 (De Clercq & Mahdi, 2024 — district yield, R2=0.80–0.82)\n\nhttps://doi.org/10.1051/itmconf/20235602007 (Padma & Sinha, 2023 — tuned RF, R2=0.99)",
        ],
        [
            "3. India District Crop Dataset 1997–2015 (Link 5)",
            "https://github.com/priyanshupriyank04/india-district-crop-dataset",
            "Random Forest (32 crops): 82.4% (random 5-fold CV) | 70.9% (district-grouped GroupKFold CV) | 52.6% (state-grouped CV).\n(Benchmark reported by dataset authors — no external journal papers yet.)",
            "https://github.com/priyanshupriyank04/india-district-crop-dataset\n(Repository README.md & docs/EDA_SUMMARY.txt)",
        ],
        [
            "4. Soil Health Card — Soil Nutrient Analysis (Link 7)",
            "https://ckandev.indiadataportal.com/dataset/soil-health-card\n(Underlying GoI source: https://soilhealth.dac.gov.in)",
            "Random Forest R2 = 0.501, RMSE = 0.137% on 20% test split (13,284 Soil Health Card OC measurements with satellite/climate covariates).\n(Metric is on underlying GoI SHC observations.)",
            "https://doi.org/10.21203/rs.3.rs-11377365/v1\n(Mapping soil organic carbon with Soil Health Card observations and multisensor satellite data in Odisha, India, 2026)",
        ],
        [
            "5. IndianAgri Open Data — MSP & Crop Facts (Link 8)",
            "https://indianagri.com/data",
            "Random Forest Regression: R2 = 0.995 (Wheat), R2 = 0.981 (Sugarcane) using GoI MSP, cropped area, NPK inputs, irrigation & climate.\n(Benchmark uses underlying GoI CACP / DA&FW statistical series.)",
            "https://doi.org/10.1051/bioconf/20249700130\n(Use of Random Forest Regression Model for Forecasting Food and Commercial Crops of India, BIO Web Conf. 2024)",
        ],
        [
            "6. Anuvaad Agri-Food Systems Portal (Groundwater, Rainfall, Inputs, Land Use, Soil Deficiency — Link 9)",
            "https://www.anuvaad.org.in/agri-food-systems-data-portal",
            "Random Forest Regression: R2 = 0.981–0.995 when using underlying GoI NPK fertilizer inputs, irrigated/cropped area, rainfall & temperature.\n(Portal itself has no direct ML benchmark papers; metric uses underlying GoI ministry series.)",
            "https://doi.org/10.1051/bioconf/20249700130\n(Use of Random Forest Regression Model for Forecasting Food and Commercial Crops of India, BIO Web Conf. 2024)",
        ],
        [
            "7. IMD Daily Rainfall — Statewise & Districtwise (User-added CSVs)",
            "Workspace files: rainfall_statewise_daily_imd_clean.csv & rainfall_districtwise_daily_imd_clean.csv (IMD source)",
            "1) 118-year IMD daily rainfall (NE India): LSTM outperformed DMD in accuracy.\n2) Indian state daily weather records: Tuned RF R2 = 0.3465 (MAE = 4.0373, RMSE = 10.2277) vs Untuned RF 0.3121, GB 0.2749, SVM 0.1973.",
            "https://arxiv.org/abs/2309.09336 (Paleti et al., 2023 — 118-yr IMD daily rainfall, LSTM vs DMD)\n\nhttps://doi.org/10.55248/gengpi.07.0726.20101 (IJRPR 2026 — statewise daily rainfall RF, R2=0.3465)",
        ],
        [
            "8. [NEW WEB] NASA POWER Satellite Agroclimatology (1997–2023 Monthly across 581 India Grid Cells: GWETROOT, GWETTOP, Solar, Precip, Tmax/Tmin)",
            "https://power.larc.nasa.gov/api/temporal/monthly/point\n(Docs: https://power.larc.nasa.gov/docs/)",
            "1) UniCrop pipeline (fusing NASA POWER + SoilGrids + MODIS + SRTM): LightGBM R2 = 0.6576 (RMSE = 465.1 kg/ha); Ensemble R2 = 0.6604 (RMSE = 463.2 kg/ha).\n2) Satellite climate augmentation (NASA POWER + CHIRPS): cuts XGBoost yield RMSE by 1/3 (284 vs 428 kg/ha vs crop stats alone).",
            "https://arxiv.org/abs/2601.01655 (UniCrop: Universal Multi-Source Pipeline, 2026)\n\nhttps://arxiv.org/abs/2606.13959 (Satellite Climate Crop Yield Forecast, 2026)\n\nhttps://doi.org/10.21105/joss.01035 (Sparks, 2018 — nasapower JOSS Software Client)",
        ],
        [
            "9. [NEW WEB] Agricultural Crop Yield in Indian States Dataset (1997–2020 Fertilizer/Pesticide Inputs, 19,689 rows)",
            "https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset",
            "1) Nature Scientific Reports (2026) evaluating this exact Kaggle dataset: MA-DTL-WDBiLSTM achieved correlation = 0.884, MAE = 1.759, MSE = 6.536, RMSE = 2.556.\n2) SSRG IJECE (2025): Ensemble yield forecasting + SHAP explainability across 55 crops & 30 states/UTs (1997–2020).",
            "https://doi.org/10.1038/s41598-026-74210-2 (Hybrid attention DL model for crop yield prediction, Scientific Reports, 2026)\n\nhttps://doi.org/10.14445/23488549/IJECE-V12I1P118 (Explainable Model for Crop Yield Prediction in Indian Conditions with SHAP, IJECE 2025)",
        ],
        [
            "10. [NEW WEB] ICRISAT District-Level Database (1966–2017 Indian Districts, 16,146 rows x 80 cols; Pre-1997 Leak-Free Baseline)",
            "https://github.com/MishanDaniel96/Project-Mini-2/blob/main/ICRISAT-District%20Level%20Data%20-%20ICRISAT-District%20Level%20Data.csv\n(Official portal: http://data.icrisat.org/dld/)",
            "1) South India district multi-crop yields (Computers, 2024): Extra Trees R2 = 0.9615 (MAE = 21.06, RMSE = 33.99), Random Forest R2 = 0.9437, LightGBM R2 = 0.9398 vs Linear R2 = 0.8568.\n2) Indian district rice downscaling (Remote Sensing, 2021): GBR r = 0.85 (up to r = 0.93 by cropping density), MAE = 0.15 t/ha.",
            "https://doi.org/10.3390/computers13060137 (ML-Based Crop Yield Prediction in South India, MDPI Computers 2024)\n\nhttps://doi.org/10.3390/rs13122379 (Remote Sensing Based Rice Yield Estimation in India, MDPI Remote Sensing 2021)",
        ],
        [
            "11. [NEW WEB] Anuvaad Agri-Food Portal — Seasonal Crops Table (Kharif/Rabi Area, Production, Yield, 283,413 rows)",
            "https://www.anuvaad.org.in/crops?crops=4",
            "Underlying DA&FW / IMD district & seasonal India series benchmarks:\n1) Indian rice yield (2000–2020, Hybrid LSTM-SHAP): R2 = 0.88, MAE = 0.11 t/ha, RMSE = 0.15 t/ha.\n2) 247 districts Kharif rice (2024): CatBoost / ET R2 up to 0.82, MAE = 0.29.\n(Portal endpoint has no direct journal citations; metrics refer to underlying GoI series.)",
            "https://doi.org/10.61440/jbes.2025.v2.74 (Hybrid LSTM-SHAP on India IMD & Ministry of Agriculture data, 2025)\n\nhttps://arxiv.org/abs/2403.07967 (De Clercq & Mahdi, 2024 — Indian district rice yield)",
        ],
        [
            "12. [NEW WEB] India Crop Yield & Soil Moisture Dataset (49,999 rows, Temperature/Humidity/Soil_Moisture)",
            "https://github.com/AbhishekKandoi/Crop-Yield-Prediction-based-on-Indian-Agriculture",
            "GitHub community dataset (no direct external peer-reviewed journal paper cites this exact CSV; archived cleanly separately from physical NASA GWETROOT).\nBenchmark for soil-moisture + climate India yield modeling (Hybrid LSTM-SHAP, 2025): R2 = 0.88, MAE = 0.11 t/ha.",
            "https://github.com/AbhishekKandoi/Crop-Yield-Prediction-based-on-Indian-Agriculture\n\nhttps://doi.org/10.61440/jbes.2025.v2.74 (Related soil moisture + climate India yield study, 2025)",
        ],
    ]

    widths = [38, 44, 52, 50]
    auto_fit_sheet(ws, 5, widths, rows, highlight_from_idx=7)
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:D{4 + len(rows)}"


def build_sheet2_v3_benchmarks(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("AgriGuide_v3_Benchmarks")
    ws.views.sheetView[0].showGridLines = True

    ws.merge_cells("A1:E1")
    ws["A1"] = "AgriGuide AI — Verified Local Model Evolution (v1 Baseline -> v2 Multi-Table -> v3 Web-Fused RL)"
    ws["A1"].font = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    ws["A1"].fill = HEADER_FILL
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 26

    headers = ["Task / Module", "Previous Benchmark", "v3 Web-Fused Score", "Validation Split", "Key Technical Additions"]
    ws.row_dimensions[3].height = 24
    for idx, h in enumerate(headers, start=1):
        c = ws.cell(row=3, column=idx, value=h)
        c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.border = BORDER
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    v3 = json.loads((ROOT / "models" / "v3_web_metrics.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "models" / "v2_metrics.json").read_text(encoding="utf-8"))
    t1 = v3["task1_crop_recommendation_v3"]
    t2 = v3["task2_india_district_crop_v3"]
    t3 = v3["task3_web_fused_yield_production_v3"]
    b2 = v2["module2_multi_objective_rl_bandit"]

    rows = [
        [
            "Task 1: 22-Crop Soil-Weather Recommendation",
            "RF RL: 99.39% (Static RF/ET: 99.55%)",
            f"ExtraTrees RL: {t1['et_rl_overall_acc']*100:.2f}% (Batches up to 100.0%) | Static Voting: {t1['static_weighted_voting_acc']*100:.2f}%",
            "70/30 Stratified (1,540 train / 660 test, 6 online RL batches)",
            "RF+ET+GNB+SVC+HGB soft voting + ExtraTrees Test-Then-Train replay + Exact Shapley (2^7) & Soil Doctor",
        ],
        [
            "Task 2A: District Crop Suitability (Unseen Districts)",
            f"v1 RF: {t2['district_grouped_70_30']['v1_unfused_rf_acc']*100:.2f}% Top-1 / 89.99% Top-3",
            f"v3 Ensemble: {t2['district_grouped_70_30']['v3_fused_acc']*100:.2f}% Top-1 / {t2['district_grouped_70_30']['v3_fused_top3_acc']*100:.2f}% Top-3",
            "70/30 District GroupShuffleSplit (Zero spatial leakage)",
            "Added NASA POWER GWETROOT/solar/anomalies, Groundwater depth, Micronutrient deficiencies, Pre-97 ICRISAT",
        ],
        [
            "Task 2B: District Crop Suitability (Chronological RL)",
            f"v1 RF RL: {t2['chronological_rl_2010_2015']['v1_rl_rf_acc']*100:.2f}% Top-1 / 93.97% Top-3",
            f"v3 Fused RL: {t2['chronological_rl_2010_2015']['v3_rl_ensemble_acc']*100:.2f}% Top-1 / {t2['chronological_rl_2010_2015']['v3_rl_ensemble_top3']*100:.2f}% Top-3",
            "1997–2009 Train (25,302) -> 2010–2015 Sequential Test-Then-Train RL (8,968)",
            "ExtraTrees warm_start + HGB yearly adaptation across shifting monsoon regimes",
        ],
        [
            "Task 3A: Crop Yield (Unfiltered 98,100 Test Rows)",
            "v1 Unfused RF R2 = 0.5182 | v2 Local HGB R2 = 0.5927",
            f"v3 Web-Fused Stack R2 = {t3['yield_unfiltered_exact_98100_test']['v3_web_fused_stack_r2']:.4f} | log1p MAE = {t3['yield_unfiltered_exact_98100_test']['v3_log1p_mae']:.4f} t/ha",
            "70/30 Random (228,899 train / 98,100 test, Tonnes unit)",
            "100% NASA seasonal weather match + 88.7% Crop-State-Year Fertilizer/Pesticide + Log1p stacking",
        ],
        [
            "Task 3B: Crop Yield (Unit-Hygiene Plausible Set)",
            "v1 Unfused RF R2 = 0.5182",
            f"v3 Stack R2 = {t3['yield_unit_hygiene_test']['v3_hygiene_stack_r2']:.4f} | MAE = {t3['yield_unit_hygiene_test']['v3_hygiene_mae']:.4f} t/ha | RMSE = {t3['yield_unit_hygiene_test']['v3_hygiene_rmse']:.4f}",
            f"98,087 test rows ({t3['yield_unit_hygiene_test']['extreme_unit_corruptions_removed']} typo rows >crop p99.7 removed)",
            "Filters impossible data-entry typos (e.g. Cashewnut=9,801 t/ha on 1 ha) while preserving true biological spread",
        ],
        [
            "Task 3C: Split Conformal 90% Yield Uncertainty",
            "N/A in v1 (point predictions only)",
            f"Observed Coverage = {t3['conformal_90_observed_coverage']*100:.2f}% (Target 90.0%) | Median Width = {t3['conformal_median_width_t_ha']:.4f} t/ha",
            "Calibrated on 15% train cal fold; verified on 98,100 test rows",
            "Split Conformalized Quantile Regression (HistGradientBoosting alpha=0.05 & 0.95 + residual q_hat)",
        ],
        [
            "Task 3D: Production Volume (Tonnes) RL Replay",
            "v1 ExtraTrees RL R2 = 0.9730",
            f"v3 Web-Fused RL R2 = {t3['production_tonnes_v3_rl_r2']:.4f} (Batch 4 = {max(t3['production_tonnes_v3_batch_r2s']):.4f}) | MAE = {t3['production_tonnes_v3_mae']:,.2f} t",
            "70/30 (228,899 train / 98,100 test, 5 RL replay batches)",
            "Out-of-fold Target Encoding + Train-only Yield Prior + NASA & Fertilizer web signals",
        ],
        [
            "Decision RL: Profit-Water-Drought Contextual Bandit",
            f"Historical Dominant Crop = Rs {b2['historical_crop_mean_net_utility_inr_ha']:,.2f}/ha",
            f"RL Bandit = Rs {b2['rl_bandit_mean_net_utility_inr_ha']:,.2f}/ha (+{b2['utility_gain_over_historical_pct']:.1f}% net utility, Water -{b2['water_overdraft_reduction_pct']:.1f}%)",
            f"{b2['total_district_season_envs']} district-season envs (1,449 train / 622 test)",
            "UCB Contextual Ridge RL optimizing Net Revenue - Groundwater Depletion - IMD Drought Shock Penalty",
        ],
    ]

    widths = [34, 28, 42, 34, 48]
    auto_fit_sheet(ws, 4, widths, rows)
    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:E{3 + len(rows)}"


def main() -> None:
    wb = openpyxl.Workbook()
    build_sheet1_datasets(wb)
    build_sheet2_v3_benchmarks(wb)
    wb.save(OUT)
    print(f"Saved updated Excel workbook -> {OUT} (sheets: {wb.sheetnames})")


if __name__ == "__main__":
    main()
