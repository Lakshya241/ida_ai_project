# AgriGuide AI — Dataset Selection, Raw Acquisition & Full Data Cleaning

This workspace contains the selected raw datasets (`raw data/`), fully cleaned datasets (`clean data/`), and reproducible Python scripts (`scripts/`) aligned with the **AgriGuide AI** decision-support architecture described in your presentation.

---

## 1. Dataset Selection Rationale (Mapped to AgriGuide AI PPT)

| Source Link | Status | Role in AgriGuide AI Solution | Decision |
|---|---|---|---|
| PPT Slide 5: `kaggle.com/datasets/siddharthss/crop-recommendation-dataset` | Open | Core ML training dataset (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall` -> `label` across 22 crops) | **Selected** |
| Link 1: `kaggle.com/datasets/pyatakov/india-agriculture-crop-production/data` | Open | India district-wise, season-wise crop area, production, and yield (1997–2021); resolves Slide 5's India-wide regional coverage gap | **Selected** |
| Link 5: `github.com/priyanshupriyank04/india-district-crop-dataset` | Open (`CC BY 4.0`) | Joins Indian district crop labels (`1997–2015`) with ISRIC SoilGrids soil properties & NASA POWER climate features (Slides 4, 5, 7) | **Selected** |
| Link 7: `ckandev.indiadataportal.com/dataset/soil-health-card` | Open | Official Soil Health Card (`2023-24`, `2024-25`) village/district nutrient counts (`N`, `P`, `K`, `pH`, `OC`, `EC`, micronutrients; Slide 7) | **Selected** |
| Link 8: `indianagri.com/data` | Open (`CC BY 4.0`) | Official DA&FW / CACP MSP & Sugarcane FRP (`2021-22` to `2026-27`, INR/quintal) plus recent crop production/yield (`2015-16` to `2026-27`); supports Slides 3, 4, 5, 7 income/price comparison | **Selected** |
| Link 9: `anuvaad.org.in/agri-food-systems-data-portal` | Open | Supplies **Groundwater**, **Agricultural Inputs**, **Soil Health Deficiency**, **Rainfall**, **Land Use**, **Livestock**, and **Seasonal Crops** (`crops_data`, `283,413` rows); excludes unrelated `population_health` | **Selected (Targeted)** |
| **Web v3 NASA POWER:** `power.larc.nasa.gov/api/temporal/monthly/point` | Open (No Key) | 1997–2023 monthly satellite `GWETROOT` / `GWETTOP` soil wetness, solar radiation, rain & temp extremes across 581 India `0.5° × 0.625°` grid cells (**100% coverage across 1997–2021**) | **Selected (v3 Added)** |
| **Web v3 State Inputs:** `kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset` | Open | Crop × State × Year Fertilizer/ha & Pesticide/ha + Annual Rainfall (`1997–2020`, `19,689` rows) | **Selected (v3 Added)** |
| **Web v3 ICRISAT DLD:** `github.com/MishanDaniel96/Project-Mini-2` (`ICRISAT-District Level Data`) | Open | Historical district crop productivity (`1966–2017`, `16,146` rows); strictly pre-1997 (`<= 1996`) baselines prevent leakage | **Selected (v3 Added)** |
| **Web v3 Soil Moisture:** `github.com/AbhishekKandoi/Crop-Yield-Prediction-based-on-Indian-Agriculture` | Open | Cleanly archived (`49,999` rows); excluded from model training so NASA satellite soil wetness remains unpolluted | **Cleaned & Archived** |
| Link 2: `dataful.in/datasets/24558` | Sign-in / Commercial (`buybox`) | District daily rainfall | **Excluded** (gated; rainfall covered via Links 5 & 9) |
| Link 3: `data.gov.in/resource/variety-wise-daily-market-prices-data-commodity` | API key / Janparichay login required (`400 Authorization field missing`) | Live Mandi commodity prices | **Excluded** (auth-gated; official MSP/FRP covered via Link 8; can be queried later with a registered `data.gov.in` API key) |
| Link 4: `zenodo.org/records/21204735` | Restricted (`403 Permission denied`) | IndSoilSpec-Lab Soil Health Card extract | **Excluded** (restricted access; covered via Links 5, 7, 9) |
| Link 6: `data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0` | Login-gated portal catalog | Official 1997–2015 district crop statistics | **Superseded** by Link 1 (extended to 2021) and Link 5 (already built from this catalog) |

---

## 2. Folder Structure

- `raw data/` — Unmodified source files (`27` files total including the `5` newly fetched open web CSVs, `2` user-added IMD daily rainfall CSVs, duplicate `Crop_recommendation.csv`, and `2` IndianAgri JSON metadata files).
- `clean data/` — Fully cleaned, type-enforced, deduplicated, state-harmonized CSVs (`26` verified CSVs total: `24` unique raw CSV counterparts + `2` derived analytics-ready tables `indianagri_msp_prices_clean.csv` and `ckan_soil_health_card_district_summary.csv`).
- `models/` — Saved RL/ML `.joblib` bundles, fused multi-table feature stores (`district_feature_store.csv`, `nasa_season_weather_store.csv`, `icrisat_pre97_baseline.csv`, `state_crop_year_inputs.csv`), and benchmark JSONs (`v3_web_metrics.json`, `v2_metrics.json`, `training_and_rl_metrics.json`).
- `scripts/` — Reproducible acquisition, cleaning, training, and pure console execution pipeline (`01` through `18`).

---

## 3. Summary of Cleaned Datasets (`clean data/`)

| Clean CSV | Raw Rows | Clean Rows | Key Cleaning & Standardization Applied |
|---|---:|---:|---|
| `kaggle_crop_recommendation_clean.csv` | 2,200 | 2,200 | Verified bounds (`NPK >= 0`, `0 <= pH <= 14`, `0 <= humidity <= 100`), trimmed/lowercased labels, 0 nulls/dups |
| `kaggle_india_crop_production_1997_2021_clean.csv` | 345,407 | 345,374 | Dropped 33 rows missing Crop/Season/Area; fixed `'Laddakh'` -> `'Ladakh'`; normalized District casing & `'Rapeseed &Mustard'` spacing; fixed 4,960 false `Yield = 0.0` artifacts where `Production` was `NaN` |
| `github_india_district_crop_1997_2015_clean.csv` | 34,903 | 34,903 | Harmonized ALL-CAPS/truncated state names (`'DADRA & NAGAR HAVE'`, `'ANDAMAN & NICOBAR'`, `'JAMMU & KASHMIR'`); replaced 99.997%-null `soil_filled_from_nearest` with `is_soil_imputed` boolean; fixed crop spacing |
| `github_india_district_crop_compact_clean.csv` | 34,903 | 34,903 | Harmonized state names and fixed crop spacing; 0 nulls, 0 duplicates |
| `github_india_district_crop_long_1997_2015_clean.csv` | 246,091 | 246,091 | Trimmed 7,283 `State_Name` values, harmonized state/district names, imputed 19,653 missing `area_share` values deterministically |
| `github_india_district_soil_features_clean.csv` | 735 | 735 | Harmonized state names, renamed `stname`/`dtname` -> `state_name`/`district_name`, converted sparse imputation column to `is_soil_imputed` |
| `github_india_district_climate_features_clean.csv` | 83,220 | 83,220 | Trimmed keys/seasons and validated climate feature bounds |
| `github_india_district_crosswalk_clean.csv` | 652 | 652 | Trimmed 32 `State_Name` values, collapsed double spaces in `shp_dtname`, cast `Dist_LGD` to `Int64` |
| `github_india_district_DATA_DICTIONARY_clean.csv` | 48 | 48 | Cleaned text whitespace and replaced `'-'` placeholder with `'unitless'` |
| `indianagri_facts_clean.csv` | 127,164 | 126,876 | Deduplicated 288 overlapping `fact_id` entries, harmonized state names, added `standardized_value` & `standardized_unit` |
| `indianagri_msp_prices_clean.csv` | 139 | 139 | Derived clean MSP & Sugarcane FRP price reference table (`INR/quintal`, `2021-22` to `2026-27`) |
| `anuvaad_groundwater_clean.csv` | 22,020 | 15,586 | Converted `'-'` placeholders to `NaN`, cast all metrics to numeric, dropped 6,434 empty rows, nulled 2 invalid `>100%` artifacts |
| `anuvaad_rainfall_clean.csv` | 31,562 | 22,932 | Converted `'-'` placeholders to `NaN`, corrected 566 unrecorded 1970 `actual_rainfall == 0` sentinels to `NaN`, dropped 8,630 empty rows |
| `anuvaad_soilhealth_deficiency_clean.csv` | 1,461 | 1,358 | Cast string-encoded manganese/sulphur & all 30 columns to `float64`, validated `[0, 100]` range, dropped 103 empty rows |
| `anuvaad_agricultural_inputs_clean.csv` | 360 | 339 | Converted placeholders, cast fertilizer/pesticide columns to `float64`, dropped 21 empty rows |
| `anuvaad_land_use_statistics_clean.csv` | 3,452 | 3,069 | Nulled 277 impossible negative land-area entries, recomputed valid `area_sown_more_than_once`, dropped 383 empty rows |
| `anuvaad_livestock_clean.csv` | 1,279 | 1,200 | Cast 11 string-encoded numeric columns to `float64`, preserved 504 state-level milk/egg/meat rows with `geo_level` (`state` vs `district`), dropped 79 empty rows |
| `ckan_soil_health_card_nutrient_analysis_clean.csv` | 10,853,209 | 10,850,234 | Trimmed 87 `village_name` entries, harmonized 124,083 state names, standardized `Soil Ph` -> `Soil pH`, consolidated 5,884 split village-batch rows into 2,909 unique records (`SUM(value)`) |
| `ckan_soil_health_card_district_summary.csv` | 10,853,209 | 40,484 | Aggregated clean district × year × nutrient × level summary (`738` districts) with `sample_count`, `total_nutrient_samples`, and `pct_of_samples` |
| `rainfall_statewise_daily_imd_clean.csv` | 3,401 | 3,401 | Fixed header newlines & typos (`Monthly Acutual`, `Cumulative Departue Per`), stripped `\r`, parsed `%` departures to `float64`, separated `country`/`region`/`state_ut` via `geo_level`, stripped `(UT)` suffixes |
| `rainfall_districtwise_daily_imd_clean.csv` | 61,831 | 61,831 | Fixed header newlines & typos, stripped `\r`, parsed `%` departures to `float64`, merged duplicate state spellings (`CHHATISGARH` → `Chhattisgarh`, `TAMILNADU` → `Tamil Nadu`, `NCT of DELHI` → `Delhi`), normalized District casing |
| `nasa_power_india_monthly_1997_2023_clean.csv` | 188,244 | 188,244 | Deduplicated across 581 unique `0.5° × 0.625°` India grid cells (`1997–2023`), converted `PRECTOTCORR` mm/day → `precip_mm_month`, imputed 324 rare `GWETROOT` gaps via grid-month climatology |
| `kaggle_indian_states_crop_inputs_1997_2020_clean.csv` | 19,689 | 19,689 | Stripped `Crop`/`Season`/`State` padding, derived `fert_kg_per_ha_ext` & `pest_kg_per_ha_ext` (`Fertilizer/Area`, `Pesticide/Area`), canonicalized state keys |
| `github_icrisat_district_level_clean.csv` | 16,146 | 16,146 | Converted `<0` ICRISAT missing sentinels across 75 metric columns to `NaN`, normalized `State Name`/`Dist Name`, built leak-free pre-1997 (`1966–1996`) district baseline store |
| `anuvaad_crops_seasonal_clean.csv` | 283,413 | 283,413 | Coerced numeric seasonal area/production/yield fields, deduplicated by `(state_norm, district_norm, year, crop)`, derived Kharif share table |
| `github_crop_prediction_soil_moisture_clean.csv` | 49,999 | 49,999 | Trimmed `State_Name`/`District_Name`/`Season`/`Crop`, removed duplicates, isolated separately from NASA physical soil wetness |

---

## 4. New Free Web Datasets & Verified Research Paper Benchmarks

Exact paper citations, URLs, and confirmed accuracies for all **12 dataset groups** are also maintained in [`AgriGuide_AI_Dataset_Accuracy_Papers.xlsx`](./AgriGuide_AI_Dataset_Accuracy_Papers.xlsx).

| New Dataset Added (`15_download_free_web_data.py`) | Dataset Link | Confirmed Research Paper Benchmark | Paper Link |
|---|---|---|---|
| **NASA POWER Monthly Agroclimatology (`1997–2023`, `GWETROOT`, `GWETTOP`, Solar, Precip, Tmax/Tmin)** | `https://power.larc.nasa.gov/api/temporal/monthly/point` | **UniCrop (2026):** LightGBM `R² = 0.6576` (`RMSE = 465.1 kg/ha`), Ensemble `R² = 0.6604` (`RMSE = 463.2 kg/ha`). **arXiv:2606.13959:** Free NASA POWER + CHIRPS cuts XGBoost yield RMSE by one-third (`284 vs 428 kg/ha`). | [arXiv:2601.01655](https://arxiv.org/abs/2601.01655) · [arXiv:2606.13959](https://arxiv.org/abs/2606.13959) · [Sparks 2018 (JOSS)](https://doi.org/10.21105/joss.01035) |
| **Agricultural Crop Yield in Indian States (`1997–2020` Inputs)** | `https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset` | **Scientific Reports (2026):** `MA-DTL-WDBiLSTM` achieved correlation `0.884`, `MAE = 1.759`, `RMSE = 2.556` on this dataset. **SSRG IJECE (2025):** Ensemble yield forecasting + SHAP across `55` crops & `30` states/UTs (`1997–2020`). | [Scientific Reports (2026)](https://doi.org/10.1038/s41598-026-74210-2) · [IJECE (2025)](https://doi.org/10.14445/23488549/IJECE-V12I1P118) |
| **ICRISAT District-Level Data (`1966–2017`)** | `https://github.com/MishanDaniel96/Project-Mini-2` / `http://data.icrisat.org/dld/` | **MDPI Computers (2024, South India):** Extra Trees `R² = 0.9615` (`MAE = 21.06`, `RMSE = 33.99`), RF `R² = 0.9437`, LightGBM `R² = 0.9398`. **MDPI Remote Sensing (2021):** GBR district rice `r = 0.85` (up to `0.93`). | [MDPI Computers (2024)](https://doi.org/10.3390/computers13060137) · [MDPI Remote Sensing (2021)](https://doi.org/10.3390/rs13122379) |
| **Anuvaad Portal Seasonal Crops (`283,413` rows)** | `https://www.anuvaad.org.in/crops?crops=4` | Underlying official DA&FW/IMD series: **Hybrid LSTM-SHAP (2025):** `R² = 0.88`, `MAE = 0.11 t/ha`; **De Clercq & Mahdi (2024):** `247` districts Kharif rice `R²` up to `0.82`. | [Hybrid LSTM-SHAP (2025)](https://doi.org/10.61440/jbes.2025.v2.74) · [arXiv:2403.07967](https://arxiv.org/abs/2403.07967) |
| **Crop Prediction Soil Moisture (`49,999` rows)** | `https://github.com/AbhishekKandoi/Crop-Yield-Prediction-based-on-Indian-Agriculture` | Community GitHub dataset (no direct external journal citation); soil-moisture + climate India yield studies report `R² = 0.88`, `MAE = 0.11 t/ha`. | [GitHub Repo](https://github.com/AbhishekKandoi/Crop-Yield-Prediction-based-on-Indian-Agriculture) · [Hybrid LSTM-SHAP (2025)](https://doi.org/10.61440/jbes.2025.v2.74) |

---

## 5. AgriGuide v3.0 Pure Console ML & RL Pipeline

All web UI / frontend code has been removed in favor of pure terminal/console execution:

1. [`scripts/11_build_fused_feature_store.py`](./scripts/11_build_fused_feature_store.py) & [`scripts/16_clean_web_datasets_and_fuse.py`](./scripts/16_clean_web_datasets_and_fuse.py) — fuse **907 districts × 80 features**, seasonal NASA POWER climate, ICRISAT pre-1997 baselines, fertilizer/pesticide inputs, and crop covariance.
2. [`scripts/12_train_agriguide_v2.py`](./scripts/12_train_agriguide_v2.py) & [`scripts/17_train_agriguide_v3_web_fused.py`](./scripts/17_train_agriguide_v3_web_fused.py) — train and benchmark:
   - **Task 1 (22-Crop Soil-Weather RL):** `ExtraTrees RL = 99.55%` (batches up to `100.0%`), `Static Weighted Voting = 99.39%`.
   - **Task 2 (32-Crop District RL):** Chronological RL improved `76.30% → 77.17%` Top-1 (`94.17%` Top-3); Unseen-District Top-3 improved `89.99% → 91.32%`.
   - **Task 3 (Yield & Production):** Yield improved from `R² = 0.5182` (`v1`) to **`R² = 0.8122`** on unit-plausible rows (`0.5924` unfiltered, `90.03%` Conformal 90% coverage); Production RL improved `0.9730 → 0.9755` (`MAE = 6,326.39 t`).
   - **Multi-Objective Profit-Water-Drought RL Bandit:** **`+170.55%`** net utility gain over historical dominant crops (`Rs 58,097/ha vs Rs 21,473/ha`) with **`23.02%` water overdraft cut**.
3. [`scripts/18_agriguide_console.py`](./scripts/18_agriguide_console.py) — pure console runner supporting interactive prompts or CLI flags (`Exact Shapley`, `Counterfactual Soil Doctor`, `Climate Shock Simulator`, `3-Season Rotation MDP`, `Markowitz Farm Portfolio`, and `Live Test-Then-Train RL Feedback`).
4. [`scripts/14_test_v2_suite.py`](./scripts/14_test_v2_suite.py) — automated end-to-end verification suite.

```powershell
python -u "scripts/18_agriguide_console.py"
```
