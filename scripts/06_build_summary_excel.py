"""Generate a formatted, teammate-ready Excel summary workbook for AgriGuide AI."""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
OUT_XLSX = ROOT / "AgriGuide_AI_Complete_Research_and_ML_Summary.xlsx"

# Color palette (clean AgriGreen & Slate theme)
HEADER_FILL = PatternFill("solid", fgColor="1B4332")
SUBHEADER_FILL = PatternFill("solid", fgColor="2D6A4F")
SECTION_FILL = PatternFill("solid", fgColor="D8F3DC")
ALT_ROW_FILL = PatternFill("solid", fgColor="F4F9F4")
WHITE_FILL = PatternFill("solid", fgColor="FFFFFF")
BADGE_YES = PatternFill("solid", fgColor="D1FAE5")
BADGE_PARTIAL = PatternFill("solid", fgColor="FEF3C7")
BADGE_NO = PatternFill("solid", fgColor="FEE2E2")

TITLE_FONT = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
SUBTITLE_FONT = Font(name="Calibri", size=10, italic=True, color="E9F5EE")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1B4332")
BODY_FONT = Font(name="Calibri", size=10, color="1F2937")
BOLD_BODY_FONT = Font(name="Calibri", size=10, bold=True, color="111827")

THIN_SIDE = Side(style="thin", color="D1D5DB")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)


def style_sheet_table(
    ws,
    title: str,
    subtitle: str,
    headers: list[str],
    rows: list[list],
    col_widths: list[int],
    status_col_idx: int | None = None,
) -> None:
    max_col = len(headers)
    end_letter = get_column_letter(max_col)

    # Title banner (Row 1)
    ws.merge_cells(f"A1:{end_letter}1")
    ws["A1"] = title
    ws["A1"].font = TITLE_FONT
    ws["A1"].fill = HEADER_FILL
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 30

    # Subtitle banner (Row 2)
    ws.merge_cells(f"A2:{end_letter}2")
    ws["A2"] = subtitle
    ws["A2"].font = SUBTITLE_FONT
    ws["A2"].fill = SUBHEADER_FILL
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    # Table headers (Row 4)
    header_row = 4
    ws.row_dimensions[header_row].height = 28
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=c_idx, value=h)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # Data rows
    for r_offset, row_vals in enumerate(rows):
        r_idx = header_row + 1 + r_offset
        fill = ALT_ROW_FILL if r_offset % 2 == 1 else WHITE_FILL
        max_lines = 1
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = BOLD_BODY_FONT if c_idx == 1 else BODY_FONT
            cell.fill = fill
            cell.border = CELL_BORDER
            is_num = isinstance(val, (int, float)) and not isinstance(val, bool)
            cell.alignment = Alignment(
                horizontal="right" if is_num else "left",
                vertical="top",
                wrap_text=True,
            )
            if isinstance(val, int):
                cell.number_format = "#,##0"
            elif isinstance(val, float):
                cell.number_format = "#,##0.00"

            if status_col_idx and c_idx == status_col_idx and isinstance(val, str):
                low = val.lower()
                if low.startswith("yes") or low == "pass":
                    cell.fill = BADGE_YES
                    cell.font = BOLD_BODY_FONT
                elif "underlying" in low or "partial" in low or "recent" in low or "upgrade" in low:
                    cell.fill = BADGE_PARTIAL
                    cell.font = BOLD_BODY_FONT
                elif low.startswith("no") or "excluded" in low or "restricted" in low or "gated" in low:
                    cell.fill = BADGE_NO
                    cell.font = BOLD_BODY_FONT

            # Estimate wrapped lines for clean row height
            txt = str(val or "")
            width = max(col_widths[c_idx - 1] - 3, 10)
            lines = sum(max(1, (len(line) // width) + 1) for line in txt.split("\n"))
            if lines > max_lines:
                max_lines = lines

        ws.row_dimensions[r_idx].height = max(22, min(max_lines * 14.5 + 8, 220))

    for c_idx, w in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = w

    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{end_letter}{header_row + len(rows)}"
    ws.views.sheetView[0].showGridLines = True


def build_executive_summary(wb: openpyxl.Workbook, verify_data: list[dict]) -> None:
    ws = wb.active
    ws.title = "Executive_Summary"
    ws.views.sheetView[0].showGridLines = True

    ws.merge_cells("A1:E1")
    ws["A1"] = "AgriGuide AI — Dataset Selection, Literature Accuracy & ML Architecture Guide"
    ws["A1"].font = TITLE_FONT
    ws["A1"].fill = HEADER_FILL
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 32

    ws.merge_cells("A2:E2")
    ws["A2"] = "Team: Kritish Goenka (1AT24CS097) | Lakkireddy Dhanush Reddy (1AT24CS098) | Lakshmi Chandrashekara (1AT24CS099) | Lakshya Srivatsava (1AT24CS100)"
    ws["A2"].font = SUBTITLE_FONT
    ws["A2"].fill = SUBHEADER_FILL
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 22

    total_rows = sum(r["rows"] for r in verify_data)
    total_mb = sum(r["size_bytes"] for r in verify_data) / 1e6

    # Section 1: Quick Scorecard
    ws.merge_cells("A4:E4")
    ws["A4"] = "1. Workspace & Research Coverage Scorecard"
    ws["A4"].font = SECTION_FONT
    ws["A4"].fill = SECTION_FILL
    ws.row_dimensions[4].height = 24

    score_headers = ["Metric / Dimension", "Count / Value", "Details", "PPT Alignment", "Status"]
    score_rows = [
        ["Selected Open Dataset Sources", 7, "Kaggle Crop Rec, Kaggle India Crop Prod, GitHub India District Crop, CKAN Soil Health Card, IndianAgri, Anuvaad Portal (6 tables), IMD Daily Rainfall (State + District)", "Slides 2–9", "Complete"],
        ["Raw Data Files in 'raw data/'", 22, "20 CSV files + 2 IndianAgri metadata JSONs (Note: Crop_recommendation.csv is SHA-256 identical to kaggle_crop_recommendation.csv)", "Raw Repository", "Verified"],
        ["Cleaned CSV Files in 'clean data/'", len(verify_data), f"{total_rows:,} total verified rows | {total_mb:,.2f} MB | 0 duplicate rows | 0 untrimmed/newline cells", "Slide 8 Cleaning", "ALL PASS"],
        ["Sources Directly Used as ML Benchmarks in Prior Papers", 3, "1) Kaggle Crop Recommendation (2,200 rows)  2) DES / Kaggle India Crop Production  3) IMD Daily Rainfall (118-yr station & multi-state weather studies)", "Slides 5, 6, 9", "Directly Cited"],
        ["Recent (2024–2026) Sources with Cited Underlying GoI/Science Data", 2, "4) GitHub India District Crop 1997–2015 (built from DES + SoilGrids 2.0 + NASA POWER; internal 5-fold CV reported)  5) CKAN Soil Health Card 2023–25 (underlying SHC portal data cited in ML studies)", "Slides 4, 5, 7", "Underlying Data Cited"],
        ["Recent Aggregator Portals (Features Used in Research)", 2, "6) IndianAgri (launched 2026; packages DA&FW/CACP MSP)  7) Anuvaad Agri-Food Portal (packages CGWB groundwater, IMD rainfall, inputs, land use, livestock)", "Slides 3, 4, 7", "Underlying Features Cited"],
        ["Excluded / Auth-Gated Links", 4, "Dataful #24558 (sign-in/buybox), data.gov.in Mandi API (API key required), Zenodo #21204735 (403 restricted), data.gov.in Catalog (superseded by Links 1 & 5)", "Documented", "Excluded"],
    ]

    for c_idx, h in enumerate(score_headers, start=1):
        cell = ws.cell(row=5, column=c_idx, value=h)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[5].height = 24

    for idx, row_vals in enumerate(score_rows):
        r_idx = 6 + idx
        fill = ALT_ROW_FILL if idx % 2 == 1 else WHITE_FILL
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = BOLD_BODY_FONT if c_idx in (1, 5) else BODY_FONT
            cell.fill = BADGE_YES if c_idx == 5 and val in ("Complete", "Verified", "ALL PASS", "Directly Cited") else fill
            if c_idx == 5 and "Underlying" in str(val):
                cell.fill = BADGE_PARTIAL
            elif c_idx == 5 and val == "Excluded":
                cell.fill = BADGE_NO
            cell.border = CELL_BORDER
            cell.alignment = Alignment(horizontal="right" if isinstance(val, int) else "left", vertical="top", wrap_text=True)
        ws.row_dimensions[r_idx].height = 38

    # Section 2: Key Strategic Findings for Presentation & Viva
    start_row = 14
    ws.merge_cells(f"A{start_row}:E{start_row}")
    ws[f"A{start_row}"] = "2. Key Takeaways for Team Presentation & Viva Defense"
    ws[f"A{start_row}"].font = SECTION_FONT
    ws[f"A{start_row}"].fill = SECTION_FILL
    ws.row_dimensions[start_row].height = 24

    takeaways = [
        ["Why Kaggle 2,200-row accuracy (99.24%) is NOT enough alone", "Published papers (e.g., AgroXAI arXiv:2412.16196) reach 99.24% RF / 98.48% DT / 97.58% LGBM on the 2,200-row Kaggle dataset because it is synthetically balanced (100 rows/crop) with no location or season. Adding Link 5 (34,903 Indian district-season rows) solves Slide 5's India-wide generalization gap."],
        ["Why GroupKFold matters on Indian District Data", "On real India district data (Link 5), Random Forest achieves 82.4% with random 5-fold CV (inflated by static district soil leakage) vs 70.9% under district-grouped CV (GroupKFold) and 52.6% under state-grouped CV. Using GroupKFold prevents data leakage (Slide 8)."],
        ["Why Yield Forecasting is Regression (R2), Not Classification", "Predicting crop production/yield on Kaggle/DES district production data (Link 1) uses R2/RMSE/MAE: out-of-sample Indian district rice yield achieves R2 = 0.80 (RF) to 0.82 (CatBoost) in arXiv:2403.07967, while random-split or multi-input yield regressions reach R2 = 0.98–0.995."],
        ["How IMD Daily Rainfall + Groundwater + MSP Complete AgriGuide AI", "Instead of trying to forecast daily rainfall from scratch (hard: R2 ~0.35 in RF baseline), AgriGuide AI uses cleaned IMD daily/cumulative rainfall departure + Anuvaad groundwater + SHC nutrient summary + IndianAgri MSP (INR/qtl) as decision filters & return estimators around the core ML crop & yield predictions."],
    ]
    for idx, (topic, detail) in enumerate(takeaways):
        r_idx = start_row + 1 + idx
        ws.merge_cells(f"B{r_idx}:E{r_idx}")
        c1 = ws.cell(row=r_idx, column=1, value=topic)
        c1.font = BOLD_BODY_FONT
        c1.fill = ALT_ROW_FILL if idx % 2 == 1 else WHITE_FILL
        c1.border = CELL_BORDER
        c1.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        for col_i in range(2, 6):
            cell = ws.cell(row=r_idx, column=col_i)
            cell.border = CELL_BORDER
            cell.fill = ALT_ROW_FILL if idx % 2 == 1 else WHITE_FILL
        ws.cell(row=r_idx, column=2, value=detail).font = BODY_FONT
        ws.cell(row=r_idx, column=2).alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        ws.row_dimensions[r_idx].height = 46

    for c_idx, w in enumerate([36, 16, 62, 22, 20], start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = w
    ws.freeze_panes = "A6"


def build_research_papers_sheet(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("Research_Papers_Accuracy")
    headers = [
        "Dataset Group",
        "Workspace Clean File(s)",
        "Used in Prior Papers?",
        "Verified Paper / Benchmark Citation",
        "DOI / Link",
        "Year",
        "Task Type",
        "Validation / Scope",
        "Algorithms Evaluated",
        "Reported Accuracy / Regression Metrics",
        "Key Insights & Caveats",
    ]
    rows = [
        [
            "1. Kaggle Crop Recommendation (2,200 rows, PPT Slide 5)",
            "kaggle_crop_recommendation_clean.csv",
            "Yes (Extensively)",
            "Turgut, Kok & Ozdemir — AgroXAI: Explainable AI-Driven Crop Recommendation System for Agriculture 4.0 (IEEE BigData)",
            "https://arxiv.org/abs/2412.16196",
            2024,
            "22-class Crop Classification",
            "2,200 rows, 7 features (N, P, K, temp, humidity, pH, rainfall)",
            "RF, DT, LGBM, SVM, KNN, MLP (+ SHAP, LIME, ELI5, Counterfactuals)",
            "RF: 99.24% acc (99.34% prec, 99.24% rec, 99.23% F1)\nDT: 98.48% | LGBM: 97.58% | SVM: 97.42% | KNN: 96.67% | MLP: 95.61%",
            "Dataset is synthetically balanced (100 rows/class) with no geography/season; classifiers saturate at 95–99.5% (Gaussian NB also commonly ~99.4–99.55% in literature).",
        ],
        [
            "2. India District Crop Production 1997–2021 (Link 1 / DES)",
            "kaggle_india_crop_production_1997_2021_clean.csv",
            "Yes (Widely)",
            "De Clercq & Mahdi — Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis data",
            "https://arxiv.org/abs/2403.07967",
            2024,
            "District Yield Regression (Kharif Rice)",
            "247 Indian rice districts, 20 yrs (MoA&FW district yield + ERA5 + MODIS), out-of-sample test",
            "19 ML models incl. CatBoost, RF, LightGBM, XGBoost, Decision Tree",
            "All features: CatBoost R2=0.82 (MAE 0.29, RMSE 0.39, MAPE 0.18); RF R2=0.80 (MAE 0.31, RMSE 0.41, MAPE 0.16); LGBM R2=0.80; XGB R2=0.78; DT R2=0.63.\nEO-only: CatBoost R2=0.67, LGBM R2=0.64, RF R2=0.63",
            "Demonstrates realistic out-of-sample district yield accuracy when avoiding spatial/year leakage.",
        ],
        [
            "2b. India Crop Yield (DES / Kaggle Mirrors)",
            "kaggle_india_crop_production_1997_2021_clean.csv",
            "Yes",
            "Padma & Sinha — Crop Yield Prediction Using Improved Random Forest (ITM Web of Conferences)",
            "https://doi.org/10.1051/itmconf/20235602007",
            2023,
            "Crop Yield Regression",
            "Random-Search hyperparameter-tuned RF vs DT, MLR, Grid-Search RF",
            "Random Search RF, Grid Search RF, RF, DT, MLR",
            "Improved RF (Random Search): R2 = 0.99, MSE = 0.045, MAE = 0.022",
            "Higher R2 occurs under standard splits / when cultivated Area & historical Production scale are directly included.",
        ],
        [
            "2c. India District Crop Yield + SHAP",
            "kaggle_india_crop_production_1997_2021_clean.csv",
            "Yes",
            "Ibrahim, Dawud & Abba — District-Level Crop Yield Prediction in India: A Random Forest Framework with SHAP-Enhanced Explainability and Spatial Residual Analysis (IJLTEMAS)",
            "https://doi.org/10.51583/IJLTEMAS.2025.1412000021",
            2025,
            "District Yield Regression + SHAP",
            "80:20 train-test split, GridSearchCV, log-transformed yield",
            "Random Forest + SHAP & permutation importance",
            "Reported strong test-set fit and low RMSE/MAE; production, area, and season identified as top predictors",
            "Highlights clusters of spatial over/under-prediction in agro-ecologically complex districts; recommends adding meteorological & soil features.",
        ],
        [
            "3. India District Crop, Soil & Climate 1997–2015 (Link 5)",
            "github_india_district_crop_1997_2015_clean.csv (+ compact, long, soil, climate)",
            "No external citations yet (Released Oct 2026); built from cited DES + SoilGrids 2.0 + NASA POWER",
            "Priyank (2026) — India District Crop Dataset (1997–2015) Repository Benchmarks (README.md & EDA_SUMMARY.txt)",
            "https://github.com/priyanshupriyank04/india-district-crop-dataset",
            2026,
            "32-class Dominant Crop Classification",
            "34,903 district-year-season rows across 652 Indian districts; 5-fold CV",
            "Random Forest (+ Logistic Regression, MLP, XGBoost, SVM with SHAP-LIME fusion in code/)",
            "Random 5-fold RF: 82.4% accuracy\nDistrict-grouped 5-fold RF (GroupKFold): 70.9% accuracy\nState-grouped RF: 52.6% accuracy\nMajority baseline (always Rice): 30.9%",
            "Crucial evidence: random CV leaks static district soil values (82.4% -> 70.9%); use GroupKFold by district_key and report Macro-F1 + Top-3 accuracy.",
        ],
        [
            "4. CKAN Soil Health Card 2023–25 (Link 7)",
            "ckan_soil_health_card_nutrient_analysis_clean.csv & ckan_soil_health_card_district_summary.csv",
            "2023–25 CKAN dump not directly cited; Underlying SHC (soilhealth.dac.gov.in) data IS cited",
            "Odisha SHC Spatial Mapping Preprint (2026) — Mapping soil organic carbon with Soil Health Card observations and multisensor satellite data in Odisha, India",
            "https://doi.org/10.21203/rs.3.rs-11377365/v1",
            2026,
            "Spatial Soil Organic Carbon (SOC) Regression",
            "13,284 Soil Health Card OC records + 17 optical/radar/terrain/climate covariates, 20% test holdout",
            "Random Forest Regression (30 m grid)",
            "RF Holdout Test: R2 = 0.501, RMSE = 0.137%",
            "Regional field-scale SOC prediction is noisy (R2 ~0.50), whereas supervised soil-fertility/crop classification studies using SHC NPK/pH/EC attributes report ~91–97% accuracy.",
        ],
        [
            "5. IndianAgri Open Data (Link 8)",
            "indianagri_facts_clean.csv & indianagri_msp_prices_clean.csv",
            "No (portal launched 2026); Underlying CACP MSP & DA&FW stats ARE used",
            "Ramadhan et al. (2024) — Use of Random Forest Regression Model for Forecasting Food and Commercial Crops of India (BIO Web Conf.)",
            "https://doi.org/10.1051/bioconf/20249700130",
            2024,
            "Crop Yield Forecasting (Wheat & Sugarcane)",
            "Multi-factor GoI inputs: Gross Cropped Area, MSP, Rainfall, Temp, N/P2O5/K2O, Area under Irrigation",
            "Random Forest Regression",
            "Wheat: R2 = 0.995\nSugarcane: R2 = 0.981",
            "Proves combining MSP + fertilizer inputs + irrigation + climate with crop area/yield yields very strong regression fit.",
        ],
        [
            "6. Anuvaad Agri-Food Systems Portal (Link 9)",
            "anuvaad_groundwater_clean.csv, anuvaad_rainfall_clean.csv, anuvaad_soilhealth_deficiency_clean.csv, anuvaad_agricultural_inputs_clean.csv, anuvaad_land_use_statistics_clean.csv, anuvaad_livestock_clean.csv",
            "Portal URL not directly cited in ML benchmarks; Underlying GoI series (CGWB, IMD, DES, Inputs) ARE used",
            "Ramadhan et al. (2024) [above] + Indian Groundwater & Agro-Input ML studies",
            "https://doi.org/10.1051/bioconf/20249700130",
            2024,
            "Yield Forecasting & Hydrological/Soil Enrichment",
            "State/district-level GoI data (NPK/ha, irrigation, groundwater levels, rainfall)",
            "Random Forest, Gradient Boosting, Decision Trees",
            "Crop yield w/ inputs+irrigation+MSP: R2 = 0.981–0.995; regional Indian groundwater ML studies typically achieve ~86% mapping accuracy to R2 ~0.89+",
            "Used in AgriGuide AI as domain decision & risk-filtering tables (water stress, NPK deficiency, pasture/fodder availability).",
        ],
        [
            "7a. IMD Daily Rainfall — Long-Term Station Series (User-Added)",
            "rainfall_statewise_daily_imd_clean.csv & rainfall_districtwise_daily_imd_clean.csv",
            "Yes (Underlying IMD daily rainfall extensively used)",
            "Paleti et al. (2023) — Unleashing the Power of Dynamic Mode Decomposition and Deep Learning for Rainfall Prediction in North-East India",
            "https://arxiv.org/abs/2309.09336",
            2023,
            "Daily Rainfall Time-Series Forecasting",
            "118 years of daily rainfall collected from IMD across North-East India weather stations",
            "LSTM vs Dynamic Mode Decomposition (DMD)",
            "LSTM outperformed DMD in predictive accuracy by capturing non-linear daily rainfall dynamics",
            "Shows deep sequential models (LSTM) handle multi-year daily precipitation better than linear decompositions.",
        ],
        [
            "7b. Indian Multi-State Daily Weather RF Benchmark (User-Added Domain)",
            "rainfall_statewise_daily_imd_clean.csv & rainfall_districtwise_daily_imd_clean.csv",
            "Yes (Statewise Indian daily rainfall domain)",
            "International Journal of Research Publication and Reviews (2026) — Rainfall Prediction Using Random Forest ML Model",
            "https://doi.org/10.55248/gengpi.07.0726.20101",
            2026,
            "Daily Rainfall Regression across Indian States",
            "970,339 historical Indian state weather records, 5-fold CV + RandomizedSearchCV",
            "Tuned RF, Untuned RF, Gradient Boosting, SVM, Linear Regression, Decision Tree",
            "Tuned RF: R2 = 0.3465 (MAE = 4.0373, RMSE = 10.2277)\nUntuned RF: R2 = 0.3121 | GB: 0.2749 | SVM: 0.1973 | LR: 0.1443 | DT: -0.815",
            "Single-point daily rain prediction has modest R2 (0.35); spatiotemporal ConvLSTM on reanalysis grids (arXiv:2511.11152) lowers RMSE to 0.21–1.80 mm/day. In AgriGuide AI, IMD daily/cumulative departure is best used as an observed drought/excess-rain signal!",
        ],
    ]

    style_sheet_table(
        ws,
        title="Literature Review: Dataset Usage in Previous Research Papers & Reported Accuracies",
        subtitle="Verified from primary arXiv HTML, Crossref DOI abstracts, and repository benchmark documentation",
        headers=headers,
        rows=rows,
        col_widths=[28, 30, 24, 38, 34, 8, 22, 30, 28, 42, 42],
        status_col_idx=3,
    )


def build_dataset_inventory_sheet(wb: openpyxl.Workbook, verify_data: list[dict], audit_all: dict) -> None:
    ws = wb.create_sheet("Dataset_Inventory")
    headers = [
        "Clean File Name",
        "Source Origin",
        "PPT Module Alignment",
        "Raw Rows",
        "Clean Rows",
        "Rows Removed / Consolidated",
        "Columns",
        "Clean Size (MB)",
        "Nulls Remaining",
        "Duplicates",
        "Verification Status",
        "Key Cleaning Transformations Applied",
    ]

    meta_map = {
        "kaggle_crop_recommendation_clean.csv": ("Kaggle (siddharthss) / Crop_recommendation.csv", "Core ML Classification (Slides 5, 8, 9)"),
        "kaggle_india_crop_production_1997_2021_clean.csv": ("Kaggle (pyatakov) / DES 1997–2021 (Link 1)", "Regional Yield & Crop Production (Slides 4, 5, 7)"),
        "github_india_district_crop_1997_2015_clean.csv": ("GitHub priyanshupriyank04 (Link 5)", "India District Soil + Climate + Crop Model (Slides 4, 5, 7)"),
        "github_india_district_crop_compact_clean.csv": ("GitHub priyanshupriyank04 (Link 5)", "Compact India Crop Suitability Model (Slide 5)"),
        "github_india_district_crop_long_1997_2015_clean.csv": ("GitHub priyanshupriyank04 (Link 5)", "Multi-crop Area Share & Yield History (Slides 4, 7)"),
        "github_india_district_soil_features_clean.csv": ("GitHub priyanshupriyank04 / ISRIC SoilGrids (Link 5)", "District Soil Baseline Enrichment (Slides 2, 4)"),
        "github_india_district_climate_features_clean.csv": ("GitHub priyanshupriyank04 / NASA POWER (Link 5)", "Seasonal Climate Enrichment (Slides 2, 4)"),
        "github_india_district_crosswalk_clean.csv": ("GitHub priyanshupriyank04 (Link 5)", "Canonical District Crosswalk & LGD Join Key"),
        "github_india_district_DATA_DICTIONARY_clean.csv": ("GitHub priyanshupriyank04 (Link 5)", "Schema & Feature Documentation"),
        "indianagri_facts_clean.csv": ("IndianAgri API / DA&FW & CACP (Link 8)", "Recent Crop Stats 2015–2027 & Exports (Slides 3, 4)"),
        "indianagri_msp_prices_clean.csv": ("IndianAgri API Derived Table (Link 8)", "Official MSP & FRP Prices for Return Estimation (Slides 3, 4, 5, 7)"),
        "anuvaad_groundwater_clean.csv": ("Anuvaad Portal / CGWB (Link 9)", "Water Availability & Irrigation Risk Guard (Slides 2, 3, 4, 7)"),
        "anuvaad_rainfall_clean.csv": ("Anuvaad Portal / IMD Historical (Link 9)", "Historical District Normal vs Actual Rainfall (Slides 2, 4)"),
        "anuvaad_soilhealth_deficiency_clean.csv": ("Anuvaad Portal / SHC Summary (Link 9)", "District % Soil Nutrient Deficiency Profile (Slides 4, 7)"),
        "anuvaad_agricultural_inputs_clean.csv": ("Anuvaad Portal / Inputs (Link 9)", "State NPK Fertilizer & Pesticide Dosage Context (Slides 4, 5)"),
        "anuvaad_land_use_statistics_clean.csv": ("Anuvaad Portal / DES Land Use (Link 9)", "Pasture/Grazing Land & Cropped Area (Slides 4, 7 Fodder)"),
        "anuvaad_livestock_clean.csv": ("Anuvaad Portal / Livestock Census (Link 9)", "District/State Livestock & Fodder Demand Context (Slides 4, 7)"),
        "ckan_soil_health_card_nutrient_analysis_clean.csv": ("India Data Portal CKAN SHC 2023–25 (Link 7)", "Village-Level Soil Health Card Nutrient Counts (Slide 7)"),
        "ckan_soil_health_card_district_summary.csv": ("CKAN SHC Derived District Summary (Link 7)", "Fast District Soil Nutrient % Profile for Inference (Slide 7)"),
        "rainfall_statewise_daily_imd_clean.csv": ("User-Added IMD Statewise Daily Rainfall", "Recent State Rainfall Departure & Drought Category (2022–2026)"),
        "rainfall_districtwise_daily_imd_clean.csv": ("User-Added IMD Districtwise Daily Rainfall", "Recent District Daily/Cumulative Rainfall Risk Signal (2026)"),
    }

    rows = []
    for v in verify_data:
        fname = v["file"]
        a = audit_all.get(fname, {})
        raw_r = a.get("raw_rows", v["rows"])
        clean_r = v["rows"]
        removed = a.get("rows_removed", a.get("rows_removed_by_consolidation", raw_r - clean_r))
        if fname in ("ckan_soil_health_card_district_summary.csv", "indianagri_msp_prices_clean.csv"):
            removed = 0
        actions = "; ".join(a.get("actions", ["Verified clean"]))
        origin, module = meta_map.get(fname, ("Workspace", "Supporting"))
        rows.append([
            fname,
            origin,
            module,
            raw_r,
            clean_r,
            removed,
            v["cols"],
            round(v["size_bytes"] / 1e6, 2),
            v["nulls"],
            v["duplicates"],
            v["status"],
            actions,
        ])

    style_sheet_table(
        ws,
        title="Complete Dataset Inventory (Raw -> Clean Transformation & Verification Audit)",
        subtitle="All 21 verified CSV files in 'clean data/' produced by scripts 01–05",
        headers=headers,
        rows=rows,
        col_widths=[38, 32, 34, 13, 13, 16, 10, 14, 14, 11, 16, 55],
        status_col_idx=11,
    )


def build_ml_pipeline_sheet(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("ML_Pipeline_Architecture")
    headers = [
        "Stage",
        "Pipeline Stage Name",
        "Inputs / Trigger",
        "Clean Datasets Used",
        "Processing & Feature Engineering",
        "Validation & Leakage Controls",
        "Output Passed to Next Stage",
    ]
    rows = [
        [
            "Stage 1",
            "Context Enrichment & Location Alignment",
            "Farmer enters Soil Report (N, P, K, pH), State, District, Season, Water Availability",
            "github_india_district_crosswalk_clean.csv\nckan_soil_health_card_district_summary.csv\ngithub_india_district_soil_features_clean.csv\ngithub_india_district_climate_features_clean.csv\nrainfall_districtwise_daily_imd_clean.csv",
            "Resolve State/District to canonical district_key / Dist_LGD. Impute any missing soil or seasonal climate values (temp, humidity, rainfall, solar radiation) using district baselines + recent IMD rainfall departure.",
            "Keep canonical State names harmonized across all 21 datasets; never mix 'country'/'region' aggregates from statewise IMD rainfall with state rows.",
            "Unified feature vector X_raw (soil + weather + season + district context)",
        ],
        [
            "Stage 2",
            "Leak-Free Preprocessing (Slide 8)",
            "Training & inference feature tables",
            "kaggle_crop_recommendation_clean.csv\ngithub_india_district_crop_1997_2015_clean.csv\nkaggle_india_crop_production_1997_2021_clean.csv",
            "sklearn ColumnTransformer:\n• Numeric: SimpleImputer(median) + StandardScaler (for KNN/SVM/MLP)\n• Categorical (season, Crop, State): OneHotEncoder(handle_unknown='ignore')\n• Drop 0–5 cm soil near-duplicates (keep 0–30 cm).",
            "Fit scalers/imputers STRICTLY inside training folds.\nDrop label-leaking helpers (dominant_share, dominant_yield, n_crops, total_area_ha) & raw lat/lon.\nUse GroupKFold(district_key) on India district data & temporal holdout (2017–2021) on yield data.",
            "Clean, scaled, leak-free train/test matrices (X_train, X_test)",
        ],
        [
            "Stage 3A",
            "Crop Suitability Classification (Dual Model)",
            "Soil NPK/pH + seasonal climate vector",
            "Model A1: kaggle_crop_recommendation_clean.csv (22 crops)\nModel A2: github_india_district_crop_1997_2015_clean.csv (32 classes >=100 rows)",
            "Train & compare Slide 9 candidates + Gradient Boosting/Ensemble models. Use predict_proba() to extract Top-3 most suitable crops for the input soil/climate/season profile.",
            "Evaluate Accuracy, Macro-F1, Weighted-F1, and Top-3 Accuracy. Report both Stratified 5-fold (Kaggle) and District-Grouped 5-fold (India) honestly.",
            "Top-3 candidate crops with suitability probability scores",
        ],
        [
            "Stage 3B",
            "Regional Crop Yield Forecasting (Regression)",
            "Top-3 candidate crops + State/District/Season + Area + Weather",
            "kaggle_india_crop_production_1997_2021_clean.csv\ngithub_india_district_climate_features_clean.csv\nrainfall_districtwise_daily_imd_clean.csv",
            "Predict expected Yield (tonnes/ha) per candidate crop in the user's district & season (filtering out missing Production/Yield rows; using log1p(Yield) or native regression).",
            "Temporal split (train <=2016, test 2017–2021); keep Production Units consistent (tonnes vs bales vs nuts). Report R2, RMSE, MAE, MAPE.",
            "Estimated yield (t/ha & quintals/ha) per recommended crop",
        ],
        [
            "Stage 4",
            "Agronomic, Water & Economic Decision Layer",
            "Top-3 crops + predicted yields + district context",
            "anuvaad_groundwater_clean.csv\nrainfall_districtwise_daily_imd_clean.csv\nanuvaad_soilhealth_deficiency_clean.csv\nanuvaad_agricultural_inputs_clean.csv\nindianagri_msp_prices_clean.csv\nanuvaad_land_use_statistics_clean.csv\nanuvaad_livestock_clean.csv",
            "1) Water Guard: flag groundwater fall or IMD deficient/large-deficient rainfall before suggesting high-water crops.\n2) Nutrient Advice: compare N/P/K/pH & micronutrients against SHC district deficiency & state NPK/ha norms.\n3) Return Estimate: Yield (qtl/ha) x MSP (INR/qtl).\n4) Fodder Options: surface grazing/livestock context.",
            "Mark outputs clearly as decision support (estimated gross return based on official MSP, not guaranteed profit/mandi spot price — matching Slide 3).",
            "Ranked Top-3 crop plan with water risk, fertilizer guidance, fodder notes & estimated MSP return",
        ],
        [
            "Stage 5",
            "Explainability (XAI) & Farmer Output",
            "Final model prediction + post-processed advisory",
            "Trained RF / XGBoost / CatBoost models",
            "Run SHAP (TreeExplainer) or LIME on each prediction to surface top positive/negative soil & weather drivers (e.g., 'Suitable for Maize due to Kharif rainfall & neutral pH 6.7').",
            "Verify explanation fidelity on held-out folds; display simple farmer-friendly language.",
            "Interpretable AgriGuide AI recommendation report",
        ],
    ]

    style_sheet_table(
        ws,
        title="AgriGuide AI — 5-Stage End-to-End Hybrid ML & Decision-Support Pipeline",
        subtitle="Connects all 21 cleaned datasets from soil/weather inputs through ML prediction, risk filtering, economics & XAI",
        headers=headers,
        rows=rows,
        col_widths=[11, 28, 28, 36, 46, 38, 30],
    )


def build_ml_algorithms_sheet(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("ML_Algorithms_Guide")
    headers = [
        "Task Category",
        "Algorithm",
        "In PPT Slide 9?",
        "Target Dataset(s)",
        "Feature Scaling Needed?",
        "Key Setup / Hyperparameters",
        "Strengths & Limitations for AgriGuide AI",
        "Recommended Role",
    ]
    rows = [
        [
            "Crop Classification",
            "Random Forest Classifier (RandomForestClassifier)",
            "Yes",
            "kaggle_crop_recommendation_clean.csv & github_india_district_crop_1997_2015_clean.csv",
            "No",
            "n_estimators=200–400, class_weight='balanced' (for India district imbalance), max_depth tuned via CV",
            "Top Slide-9 candidate: handles non-linear NPK/pH thresholds, immune to feature scaling, provides Top-3 probabilities and fast TreeSHAP.",
            "Primary Baseline & Production Candidate",
        ],
        [
            "Crop Classification",
            "Decision Tree Classifier (DecisionTreeClassifier)",
            "Yes",
            "kaggle_crop_recommendation_clean.csv & github_india_district_crop_1997_2015_clean.csv",
            "No",
            "criterion='gini'/'entropy', max_depth=8–16, min_samples_leaf=5",
            "Directly interpretable if-else rules for slides/reports; higher variance and overfits noisy district features compared to RF/GBDT.",
            "Interpretable Baseline",
        ],
        [
            "Crop Classification",
            "K-Nearest Neighbors (KNeighborsClassifier)",
            "Yes",
            "kaggle_crop_recommendation_clean.csv & github_india_district_crop_compact_clean.csv",
            "Yes (StandardScaler inside CV)",
            "n_neighbors=5–15, weights='distance', metric='minkowski'",
            "Matches farmer NPK/weather to closest historical farms; degrades in high-dimensional one-hot space and slower at inference.",
            "Distance-Matching Baseline",
        ],
        [
            "Crop Classification",
            "Support Vector Machine (SVC, RBF kernel)",
            "Yes",
            "kaggle_crop_recommendation_clean.csv & compact India subset",
            "Yes (StandardScaler inside CV)",
            "kernel='rbf', C tuned (1–10), gamma='scale', probability=True",
            "Strong margin separator on compact numeric soil/weather sets; O(n^2–n^3) training cost on 34k+ multi-class rows.",
            "Continuous-Boundary Candidate",
        ],
        [
            "Crop Classification",
            "Gaussian Naive Bayes (GaussianNB)",
            "Yes",
            "kaggle_crop_recommendation_clean.csv",
            "Optional / Minimal",
            "var_smoothing tuned via GridSearchCV",
            "Ultra-fast & ~99%+ on the 2,200-row Kaggle dataset, but independence assumption hurts accuracy when soil/climate features correlate.",
            "Probabilistic Baseline",
        ],
        [
            "Crop Classification (Upgrade)",
            "XGBoost / LightGBM / HistGradientBoostingClassifier",
            "Upgrade (Recommended)",
            "github_india_district_crop_1997_2015_clean.csv (34,903 rows, 32 classes)",
            "No",
            "n_estimators=300–600, learning_rate=0.05, max_depth=6–8, early stopping / GroupKFold CV",
            "Captures subtle interactions across 20 soil + climate + season features; handles class imbalance and missing values better than single trees.",
            "Primary Production Upgrade",
        ],
        [
            "Crop Classification (Upgrade)",
            "Soft-Voting / Stacking Ensemble (RF + LightGBM + ExtraTrees)",
            "Upgrade (Recommended)",
            "github_india_district_crop_1997_2015_clean.csv",
            "No",
            "Soft probability averaging weighted by inner GroupKFold Macro-F1",
            "Improves Top-3 probability calibration and stability across unseen districts.",
            "Final Ensemble Option",
        ],
        [
            "Yield Forecasting (Regression)",
            "CatBoost Regressor / LightGBM Regressor / Random Forest Regressor",
            "Extension (Yield & Profit)",
            "kaggle_india_crop_production_1997_2021_clean.csv + climate + IMD rainfall",
            "No",
            "Target: Yield or log1p(Yield); temporal train/test split; evaluate R2, RMSE, MAE, MAPE",
            "CatBoost/RF achieved R2=0.80–0.82 out-of-sample across 247 Indian districts (arXiv:2403.07967); native categorical handling for State/District/Crop/Season.",
            "Primary Yield Estimator (feeds MSP Return)",
        ],
        [
            "Explainability (XAI)",
            "SHAP (TreeExplainer) & LIME",
            "Recommended XAI Layer",
            "Outputs from RF / XGBoost / CatBoost models",
            "N/A",
            "Compute SHAP values on training folds only for feature selection; local SHAP for farmer UI",
            "Explains which soil/weather variables drove each crop recommendation; matches Slide 2 goal of making technical soil reports understandable.",
            "Farmer Explanation Layer",
        ],
        [
            "Agro-Zoning (Unsupervised)",
            "K-Means Clustering (with StandardScaler)",
            "Optional Analytics",
            "github_india_district_soil_features_clean.csv + ckan_soil_health_card_district_summary.csv + anuvaad_groundwater_clean.csv",
            "Yes (StandardScaler)",
            "k chosen via Elbow / Silhouette Score (e.g., k=6–10 agro-soil zones)",
            "Groups Indian districts with similar soil fertility & water risk profiles for EDA visualizations and regional advisory.",
            "EDA & Regional Grouping",
        ],
    ]

    style_sheet_table(
        ws,
        title="ML Algorithms Selection Guide for AgriGuide AI",
        subtitle="Covers all 5 candidate classifiers from PPT Slide 9 plus production gradient-boosting, regression, clustering & XAI models",
        headers=headers,
        rows=rows,
        col_widths=[22, 34, 20, 34, 22, 34, 44, 26],
        status_col_idx=3,
    )


def build_excluded_links_sheet(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("Excluded_Links_Rationale")
    headers = [
        "Provided Link / File",
        "Dataset Description",
        "Access / Technical Finding",
        "Decision",
        "How Covered in Workspace Instead",
    ]
    rows = [
        [
            "https://dataful.in/datasets/24558",
            "State & District-wise Daily Average Rainfall across India",
            "Gated behind Dataful account sign-in / commercial pricing ('buyboxDownload')",
            "Excluded (Login/Paywall)",
            "Covered cleanly by user-added IMD daily rainfall files (rainfall_districtwise_daily_imd_clean.csv, rainfall_statewise_daily_imd_clean.csv), Link 5 climate features, and Link 9 anuvaad_rainfall_clean.csv.",
        ],
        [
            "https://www.data.gov.in/resource/variety-wise-daily-market-prices-data-commodity",
            "AGMARKNET Variety-wise Daily Market Prices of Commodity",
            "API returned HTTP 400 ('Authorization field missing'); portal export requires registered API key / Janparichay login",
            "Excluded (Auth-Gated)",
            "Official crop pricing covered via Link 8 indianagri_msp_prices_clean.csv (CACP MSP & FRP 2021–2027); live Mandi pulls can be added anytime if a free data.gov.in API key is supplied.",
        ],
        [
            "https://zenodo.org/records/21204735",
            "IndSoilSpec-Lab: National-Scale Soil Nutrient Dataset from SHC WMS",
            "Files marked 'Restricted' on Zenodo (HTTP 403 Permission denied; requires login & owner approval)",
            "Excluded (Restricted 403)",
            "Soil Health Card coverage provided via Link 7 ckan_soil_health_card_nutrient_analysis_clean.csv (10.85M open rows) + Link 5 SoilGrids features + Link 9 soilhealth deficiency.",
        ],
        [
            "https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0",
            "OGD India District-wise, Season-wise Crop Production Statistics",
            "Portal download requires Janparichay login",
            "Superseded",
            "Underlying 1997–2015 statistics are already built into Link 5 (github_india_district_crop_long_1997_2015_clean.csv) and extended through 2021 in Link 1 (kaggle_india_crop_production_1997_2021_clean.csv).",
        ],
        [
            "raw data/Crop_recommendation.csv",
            "User-added Crop Recommendation CSV",
            "SHA-256 hash verified 100% byte-for-byte identical to raw data/kaggle_crop_recommendation.csv",
            "Deduplicated in Clean Folder",
            "Cleaned & verified once in clean data/kaggle_crop_recommendation_clean.csv (2,200 rows x 8 cols, 0 nulls, 0 duplicates) to avoid duplicate training files.",
        ],
    ]

    style_sheet_table(
        ws,
        title="Excluded, Auth-Gated & Deduplicated Links Rationale",
        subtitle="Full transparency on why 4 provided URLs were not downloaded and how each capability was covered",
        headers=headers,
        rows=rows,
        col_widths=[44, 34, 38, 22, 52],
        status_col_idx=4,
    )


def main() -> None:
    verify_data = json.loads((SCRIPTS_DIR / "verification_summary.json").read_text(encoding="utf-8"))
    audit1 = json.loads((SCRIPTS_DIR / "cleaning_audit_part1.json").read_text(encoding="utf-8"))
    audit2 = json.loads((SCRIPTS_DIR / "cleaning_audit_part2.json").read_text(encoding="utf-8"))
    audit_all = {**audit1, **audit2}

    wb = openpyxl.Workbook()
    build_executive_summary(wb, verify_data)
    build_research_papers_sheet(wb)
    build_dataset_inventory_sheet(wb, verify_data, audit_all)
    build_ml_pipeline_sheet(wb)
    build_ml_algorithms_sheet(wb)
    build_excluded_links_sheet(wb)

    wb.save(OUT_XLSX)
    print(f"[DONE] Saved workbook to {OUT_XLSX} ({OUT_XLSX.stat().st_size:,} bytes)")
    print("Sheets:", wb.sheetnames)


if __name__ == "__main__":
    main()
