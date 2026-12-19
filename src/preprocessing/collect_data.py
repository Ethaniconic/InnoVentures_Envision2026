import os
from pandas.core.frame import DataFrame
import tempfile
from pathlib import Path

import cdflib
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(BASE_DIR / "data/processed")

os.makedirs(DATA_DIR, exist_ok=True)

def fetch_nasa_dataset(start_year=2000, end_year=2026):
    cols = {
        "ABS_B": "bt_nt",
        "BX_GSE": "bx_gsm_nt",
        "BY_GSM": "by_gsm_nt",
        "BZ_GSM": "bz_gsm_nt",
        "T": "proton_temp_k",
        "N": "proton_density_cm3",
        "V": "solar_wind_speed_kms",
        "Pressure": "flow_pressure_npa",
        "KP": "kp_index",
        "DST": "dst_nt",
    }

    base = "https://gov-nasa-hdrl-data1.s3.amazonaws.com/spdf/cdaweb/data/omni/omni_cdaweb/hourly"
    frames = []
    for year in range(start_year, end_year + 1):
        print(f"Pulling NASA OMNI2 dataset ({year})")
        for half in ("0101", "0701"):
            url = f"{base}/{year}/omni2_h0_mrg1hr_{year}{half}_v01.cdf"
            r = requests.get(url, timeout=30)

            if r.status_code != 200:
                print(f"Skipping {year}-{half} (HTTP {r.status_code})")
                continue

            with tempfile.NamedTemporaryFile(suffix=".cdf", delete=False) as tmp:
                tmp.write(r.content)
                tmp_path = tmp.name

            try:
                cdf = cdflib.CDF(tmp_path)
                data = {name: cdf.varget(cdf_var) for cdf_var, name in cols.items()}
                data["timestamp"] = pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")), utc=True)
                del cdf
            finally:
                os.remove(tmp_path)

            df = pd.DataFrame(data)
            fills = {
                "bt_nt": 999.9, "bx_gsm_nt": 999.9, "by_gsm_nt": 999.9, "bz_gsm_nt": 999.9,
                "proton_density_cm3": 999.9, "proton_temp_k": 9999999.0,
                "solar_wind_speed_kms": 9999.0, "flow_pressure_npa": 99.99,
            }
            for col, fill in fills.items():
                df[col] = df[col].where(df[col] < fill - 0.1)
            df["source"] = "NASA_OMNI2"
            frames.append(df)

    return pd.concat(frames, ignore_index=True)

def _read_noaa(url):
    data = requests.get(url, timeout=30).json()
    return pd.DataFrame(data) if isinstance(data[0], dict) else pd.DataFrame(data[1:], columns=data[0])

def fetch_noaa_swpc():
    print("Downloading live NOAA SWPC feeds...")
    mag = _read_noaa("https://services.swpc.noaa.gov/products/solar-wind/mag-7-day.json")
    pls = _read_noaa("https://services.swpc.noaa.gov/products/solar-wind/plasma-7-day.json")
    kp = _read_noaa("https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json")

    mag = mag.rename(columns={
        "time_tag": "timestamp", "bt": "bt_nt",
        "bx_gsm": "bx_gsm_nt", "by_gsm": "by_gsm_nt", "bz_gsm": "bz_gsm_nt"
    })[["timestamp", "bt_nt", "bx_gsm_nt", "by_gsm_nt", "bz_gsm_nt"]]

    pls = pls.rename(columns={
        "time_tag": "timestamp", "density": "proton_density_cm3",
        "speed": "solar_wind_speed_kms", "temperature": "proton_temp_k"
    })[["timestamp", "proton_density_cm3", "solar_wind_speed_kms", "proton_temp_k"]]

    kp_col = "Kp" if "Kp" in kp.columns else "kp"
    kp = kp.rename(columns={"time_tag": "timestamp", kp_col: "kp_index"})[["timestamp", "kp_index"]]

    for d in (mag, pls, kp):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
        for c in d.columns[1:]:
            d[c] = pd.to_numeric(d[c], errors="coerce")

    # Resample 1-min solar wind & 3-hr Kp onto a shared 1-hour UTC grid
    noaa = (
        mag.set_index("timestamp").resample("1h").mean()
        .join(pls.set_index("timestamp").resample("1h").mean(), how="outer")
        .join(kp.set_index("timestamp").resample("1h").ffill(), how="outer")
        .reset_index()
    )
    # Match NASA's Kp*10 raw scale temporarily so Script 2 cleans units in one place
    noaa["kp_index"] = noaa["kp_index"] * 10.0
    noaa["source"] = "NOAA_SWPC_LIVE"
    return noaa

if __name__ == "__main__":
    nasa_df: DataFrame = fetch_nasa_dataset(2000, 2026)
    noaa_df = fetch_noaa_swpc()

    nasa_df.to_csv(f"{DATA_DIR}/raw_nasa_omni2.csv", index=False)
    noaa_df.to_csv(f"{DATA_DIR}/raw_noaa_swpc.csv", index=False)

    combined = (
        pd.concat([nasa_df, noaa_df], ignore_index=True)
        .sort_values(["timestamp", "source"])
        .drop_duplicates(subset=["timestamp"], keep="first")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    combined.to_csv(f"{DATA_DIR}/geomagnetic_combined_raw.csv", index=False)

    print(f"\n✅ Saved {DATA_DIR}/raw_nasa_omni2.csv, {DATA_DIR}/raw_noaa_swpc.csv, and {DATA_DIR}/geomagnetic_combined_raw.csv")
    print(f"Total combined rows: {len(combined):,}")
    print(f"Time span: {combined['timestamp'].min()} -> {combined['timestamp'].max()}")