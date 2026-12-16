"""Download selected raw agricultural datasets for AgriGuide AI into 'raw data/'."""

from __future__ import annotations

import csv
import io
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw data"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return
    print(f"[GET]  {dest.name} <- {url}")
    with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    print(f"[DONE] {dest.name} ({dest.stat().st_size:,} bytes)")


def download_kaggle_zip_csv(url: str, inner_csv: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return
    print(f"[GET]  {dest.name} <- {url}")
    r = requests.get(url, headers=HEADERS, timeout=180)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        with zf.open(inner_csv) as src, open(dest, "wb") as dst:
            while True:
                buf = src.read(1024 * 1024)
                if not buf:
                    break
                dst.write(buf)
    print(f"[DONE] {dest.name} ({dest.stat().st_size:,} bytes)")


def get_anuvaad_nonce(session: requests.Session, page_url: str) -> str:
    for url in [page_url, "https://www.anuvaad.org.in/agri-food-systems-data-portal/"]:
        pg = session.get(url, headers=HEADERS, timeout=30)
        nonces = re.findall(r'"valid_source":"([^"]+)"', pg.text)
        if nonces:
            return nonces[-1]
    raise RuntimeError(f"Could not find valid_source nonce on {page_url} or portal root")


def download_anuvaad_table(page_url: str, action: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return
    print(f"[GET]  {dest.name} <- Anuvaad ({action})")
    session = requests.Session()
    nonce = get_anuvaad_nonce(session, page_url)

    resp = session.post(
        f"https://www.anuvaad.org.in/wp-admin/admin-ajax.php?action={action}&nonce={nonce}",
        headers=HEADERS,
        data={"draw": 1, "start": 0, "length": 500000},
        timeout=180,
    )
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("data", [])
    total = payload.get("recordsTotal")
    if not rows:
        raise RuntimeError(f"No rows returned for {action}")
    if total is not None and len(rows) < int(total):
        raise RuntimeError(f"Incomplete export for {action}: got {len(rows)} of {total}")

    fieldnames = list(rows[0].keys())
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({len(rows):,} rows, {dest.stat().st_size:,} bytes)")


def download_parallel_s3(initial_url: str, dest: Path, chunk_size: int = 8 * 1024 * 1024, workers: int = 8) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return

    print(f"[GET]  {dest.name} <- resolving redirect from {initial_url}")
    r0 = requests.get(initial_url, headers=HEADERS, timeout=30, allow_redirects=False)
    signed_url = r0.headers.get("Location") or initial_url
    with requests.get(signed_url, headers=HEADERS, timeout=30, stream=True) as probe:
        probe.raise_for_status()
        total_size = int(probe.headers["Content-Length"])
    print(f"[INFO] {dest.name} size: {total_size:,} bytes ({total_size / 1e9:.3f} GB)")

    if dest.exists() and dest.stat().st_size == total_size:
        print(f"[SKIP] {dest.name} already complete")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        f.truncate(total_size)

    ranges = []
    start = 0
    while start < total_size:
        end = min(start + chunk_size - 1, total_size - 1)
        ranges.append((start, end))
        start = end + 1

    def fetch_part(part_idx: int, s: int, e: int) -> int:
        expected = e - s + 1
        for attempt in range(1, 6):
            try:
                resp = requests.get(
                    signed_url,
                    headers={"Range": f"bytes={s}-{e}", **HEADERS},
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.content
                if len(data) != expected:
                    raise IOError(f"Chunk {part_idx} length {len(data)} != {expected}")
                return part_idx, s, data
            except Exception as exc:
                if attempt == 5:
                    raise
                time.sleep(2 * attempt)
        raise RuntimeError("Unreachable")

    t0 = time.time()
    completed_bytes = 0
    with open(tmp, "r+b") as out_f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(fetch_part, i, s, e): i for i, (s, e) in enumerate(ranges)}
            done_cnt = 0
            for fut in as_completed(futures):
                part_idx, offset, data = fut.result()
                out_f.seek(offset)
                out_f.write(data)
                completed_bytes += len(data)
                done_cnt += 1
                if done_cnt % 20 == 0 or done_cnt == len(ranges):
                    elapsed = time.time() - t0
                    mbps = (completed_bytes / 1e6) / max(elapsed, 0.1)
                    pct = 100.0 * completed_bytes / total_size
                    print(f"       part {done_cnt}/{len(ranges)} ({pct:.1f}%, {mbps:.2f} MB/s)", flush=True)

    if tmp.stat().st_size != total_size:
        raise IOError(f"Final size mismatch: {tmp.stat().st_size} != {total_size}")
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({dest.stat().st_size:,} bytes in {time.time() - t0:.1f}s)")


def main() -> None:
    # 1. Core PPT Main Dataset (Kaggle siddharthss)
    download_kaggle_zip_csv(
        "https://www.kaggle.com/api/v1/datasets/download/siddharthss/crop-recommendation-dataset",
        "Crop_recommendation.csv",
        RAW_DIR / "kaggle_crop_recommendation.csv",
    )

    # 2. Link 1: India Agriculture Crop Production 1997-2021 (Kaggle pyatakov)
    download_kaggle_zip_csv(
        "https://www.kaggle.com/api/v1/datasets/download/pyatakov/india-agriculture-crop-production",
        "India Agriculture Crop Production.csv",
        RAW_DIR / "kaggle_india_crop_production_1997_2021.csv",
    )

    # 3. Link 5: India District Crop, Soil & Climate Dataset 1997-2015 (GitHub)
    gh_base = "https://raw.githubusercontent.com/priyanshupriyank04/india-district-crop-dataset/main"
    gh_files = [
        ("data/final/india_district_crop_dataset_1997_2015.csv", "github_india_district_crop_1997_2015.csv"),
        ("data/final/india_district_crop_dataset_compact.csv", "github_india_district_crop_compact.csv"),
        ("data/processed/crop_long_1997_2015.csv", "github_india_district_crop_long_1997_2015.csv"),
        ("data/processed/soil_features_district.csv", "github_india_district_soil_features.csv"),
        ("data/processed/climate_features_district_year_season.csv", "github_india_district_climate_features.csv"),
        ("data/processed/district_crosswalk.csv", "github_india_district_crosswalk.csv"),
        ("data/DATA_DICTIONARY.csv", "github_india_district_DATA_DICTIONARY.csv"),
    ]
    for src_rel, dst_name in gh_files:
        download_file(f"{gh_base}/{src_rel}", RAW_DIR / dst_name)

    # 4. Link 8: IndianAgri Open Data (MSP, Production, Yield, Exports)
    download_file("https://indianagri.com/api/v1/facts.csv", RAW_DIR / "indianagri_facts.csv")
    download_file("https://indianagri.com/api/v1/catalog.json", RAW_DIR / "indianagri_catalog.json")
    download_file("https://indianagri.com/api/v1/sources.json", RAW_DIR / "indianagri_sources.json")

    # 5. Link 9: Anuvaad Agri-Food Systems Data Portal (Groundwater, Rainfall, Soil Health, Inputs, Land Use, Livestock)
    anuvaad_tables = [
        ("https://www.anuvaad.org.in/groundwater?groundwater=4", "my_ajax_handler", "anuvaad_groundwater.csv"),
        ("https://www.anuvaad.org.in/rainfall?rainfall=4", "rainfall_data", "anuvaad_rainfall.csv"),
        ("https://www.anuvaad.org.in/soilhealth?soilhealth=4", "soilhealth_data", "anuvaad_soilhealth_deficiency.csv"),
        ("https://www.anuvaad.org.in/agricultural-inputs?ai=5", "agricultural_inputs_data", "anuvaad_agricultural_inputs.csv"),
        ("https://www.anuvaad.org.in/land-use-statistics?lus=4", "land_use_statistics_data", "anuvaad_land_use_statistics.csv"),
        ("https://www.anuvaad.org.in/livestock?livestock=4", "livestock_data", "anuvaad_livestock.csv"),
    ]
    for pg_url, action, dst_name in anuvaad_tables:
        download_anuvaad_table(pg_url, action, RAW_DIR / dst_name)

    # 6. Link 7: CKAN India Data Portal Soil Health Card (1.09 GB)
    download_parallel_s3(
        "https://ckandev.indiadataportal.com/dataset/9f3010cc-1d5b-48ec-83f0-62d78238523c/resource/024cf507-4281-4c89-a40e-37b5add3a4df/download/soil-nutrient-analysis.csv",
        RAW_DIR / "ckan_soil_health_card_nutrient_analysis.csv",
    )

    print("\nAll raw downloads completed!")


if __name__ == "__main__":
    main()
