"""Download additional FREE open public web datasets into 'raw data/' for AgriGuide AI v3.

Sources (all public, zero-auth, zero-bypass):
1. NASA POWER Satellite Agroclimatology API (1997-2023 monthly across India's 581 unique 0.5x0.625 deg grid cells)
2. Kaggle Indian States Crop Yield & Fertilizer/Pesticide Inputs (1997-2020, 19,689 rows)
3. GitHub ICRISAT District-Level Data (5.64 MB, 1966-2017 district crop + horticulture history)
4. GitHub Crop Prediction Soil Moisture Dataset (4.12 MB)
5. Anuvaad Agri-Food Systems Portal Seasonal Crops Data (283,413 rows)
"""

from __future__ import annotations

import csv
import io
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw data"
MODELS_DIR = ROOT / "models"
RAW_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AgriGuideAI/3.0"}


def download_direct(url: str, dest: Path, timeout: int = 120) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} exists ({dest.stat().st_size:,} bytes)", flush=True)
        return
    print(f"[GET]  {dest.name} <- {url}", flush=True)
    with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    print(f"[DONE] {dest.name} ({dest.stat().st_size:,} bytes)", flush=True)


def download_kaggle_zip(url: str, inner_csv: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} exists ({dest.stat().st_size:,} bytes)", flush=True)
        return
    print(f"[GET]  {dest.name} <- {url}", flush=True)
    r = requests.get(url, headers=HEADERS, timeout=180)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        with zf.open(inner_csv) as src, open(dest, "wb") as dst:
            dst.write(src.read())
    print(f"[DONE] {dest.name} ({dest.stat().st_size:,} bytes)", flush=True)


def download_anuvaad_crops(dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[SKIP] {dest.name} exists ({dest.stat().st_size:,} bytes)", flush=True)
        return
    print(f"[GET]  {dest.name} <- Anuvaad crops_data", flush=True)
    sess = requests.Session()
    pg = sess.get("https://www.anuvaad.org.in/crops?crops=4", headers=HEADERS, timeout=30)
    nonces = re.findall(r'"valid_source":"([^"]+)"', pg.text)
    if not nonces:
        raise RuntimeError("No valid_source nonce on Anuvaad /crops page")
    nonce = nonces[-1]

    # Fetch in chunks of 100,000 rows so single AJAX payload stays light & fast
    all_rows = []
    start = 0
    page_size = 100000
    total_expected = None
    while True:
        resp = sess.post(
            f"https://www.anuvaad.org.in/wp-admin/admin-ajax.php?action=crops_data&nonce={nonce}",
            headers=HEADERS,
            data={"draw": 1, "start": start, "length": page_size},
            timeout=180,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("data", [])
        if total_expected is None:
            total_expected = int(payload.get("recordsTotal", len(rows)))
            print(f"  Anuvaad crops_data total records: {total_expected:,}", flush=True)
        if not rows:
            break
        all_rows.extend(rows)
        print(f"  fetched {len(all_rows):,} / {total_expected:,}", flush=True)
        if len(all_rows) >= total_expected or len(rows) < page_size:
            break
        start += page_size

    tmp = dest.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({len(all_rows):,} rows, {dest.stat().st_size:,} bytes)", flush=True)


def fetch_nasa_power_grid(dest: Path) -> None:
    """Download 1997-2023 monthly agroclimatology across all unique 0.5x0.625 deg India grid cells."""
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[SKIP] {dest.name} exists ({dest.stat().st_size:,} bytes)", flush=True)
        return

    store = pd.read_csv(MODELS_DIR / "district_feature_store.csv").dropna(subset=["centroid_lat", "centroid_lon"])
    store["lat_g"] = ((store["centroid_lat"] * 2.0).round() / 2.0).round(3)
    store["lon_g"] = ((store["centroid_lon"] / 0.625).round() * 0.625).round(4)
    grid_pts = sorted(set(zip(store["lat_g"], store["lon_g"])))
    print(f"[GET]  {dest.name} <- NASA POWER AG Monthly API for {len(grid_pts)} unique grid cells (1997-2023)...", flush=True)

    params_str = "ALLSKY_SFC_SW_DWN,PRECTOTCORR,GWETROOT,GWETTOP,T2M,T2M_MAX,T2M_MIN,RH2M,WS2M"

    def pull_cell(pt: tuple[float, float]) -> list[dict]:
        lat, lon = pt
        for attempt in range(1, 5):
            try:
                r = requests.get(
                    "https://power.larc.nasa.gov/api/temporal/monthly/point",
                    params={
                        "parameters": params_str,
                        "community": "AG",
                        "latitude": lat,
                        "longitude": lon,
                        "start": 1997,
                        "end": 2023,
                        "format": "JSON",
                    },
                    headers=HEADERS,
                    timeout=35,
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * attempt)
                    continue
                r.raise_for_status()
                pdata = r.json()["properties"]["parameter"]
                keys = list(pdata["T2M"].keys())
                out = []
                for ym in keys:
                    if ym.endswith("13"):
                        continue  # skip NASA annual slot 'YYYY13', compute exact Indian seasons from 1..12
                    yr = int(ym[:4])
                    mo = int(ym[4:6])
                    row = {"lat_g": lat, "lon_g": lon, "year": yr, "month": mo}
                    for p_code, m_dict in pdata.items():
                        val = m_dict.get(ym, -999.0)
                        row[p_code] = np.nan if (val is None or val <= -900) else float(val)
                    out.append(row)
                return out
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * attempt)
        return []

    records: list[dict] = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(pull_cell, pt) for pt in grid_pts]
        for fut in as_completed(futs):
            records.extend(fut.result())
            done += 1
            if done % 100 == 0 or done == len(grid_pts):
                print(f"  NASA POWER cells: {done}/{len(grid_pts)} ({len(records):,} cell-months, {time.time() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(records)
    tmp = dest.with_suffix(".part")
    df.to_csv(tmp, index=False)
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({len(df):,} rows, {dest.stat().st_size:,} bytes)", flush=True)


def main() -> None:
    download_kaggle_zip(
        "https://www.kaggle.com/api/v1/datasets/download/akshatgupta7/crop-yield-in-indian-states-dataset",
        "crop_yield.csv",
        RAW_DIR / "kaggle_indian_states_crop_inputs_1997_2020.csv",
    )
    download_direct(
        "https://raw.githubusercontent.com/MishanDaniel96/Project-Mini-2/main/ICRISAT-District%20Level%20Data%20-%20ICRISAT-District%20Level%20Data.csv",
        RAW_DIR / "github_icrisat_district_level.csv",
    )
    download_direct(
        "https://raw.githubusercontent.com/AbhishekKandoi/Crop-Yield-Prediction-based-on-Indian-Agriculture/main/Crop%20Prediction%20dataset.csv",
        RAW_DIR / "github_crop_prediction_soil_moisture.csv",
    )
    download_anuvaad_crops(RAW_DIR / "anuvaad_crops_seasonal.csv")
    fetch_nasa_power_grid(RAW_DIR / "nasa_power_india_monthly_1997_2023.csv")
    print("\nAll free web datasets downloaded successfully!")


if __name__ == "__main__":
    main()
