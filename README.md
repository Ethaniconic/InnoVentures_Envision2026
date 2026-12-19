# PS06 | Geomagnetic Storm Intelligence: Predicting Risks Associated with Geomagnetic Activity

An end-to-end data pipeline and risk-estimation prototype for monitoring solar-wind conditions and predicting geomagnetic storm risk categories (NOAA Kp / Dst-based activity levels) to support early awareness for space-weather analysts, power utilities, and satellite operators.

---

## Problem Statement

Solar activity disturbs Earth's magnetic field and can impact critical infrastructure such as power grids, satellites, and communication systems. Predicting geomagnetic risk is challenging because:
- Solar-wind and geomagnetic measurements originate from multiple sources with different timestamps, units, and sentinel/missing values.
- Severe geomagnetic storms are rare, creating heavy class imbalance.
- Time-series patterns drift over solar cycles, requiring time-aware train/test splits rather than random shuffling.
- Risk estimates carry uncertainty and must surface the driving physical features rather than just a black-box score.

---

## Round 1 Status — Data Scraping & EDA (Completed)

### 1. Data Collection (`src/preprocessing/collect_data.py`)
- **Historical Archive (NASA OMNI2, 2000–2025):** Pulled hourly solar-wind plasma, IMF, Kp, and Dst measurements from NASA's public HelioCloud S3 mirror (`gov-nasa-hdrl-data1`) using `cdflib`.
- **Live Telemetry (NOAA SWPC):** Integrated real-time solar-wind magnetic field, plasma, and planetary Kp feeds aligned to a 1-hour UTC grid.
- **Raw Datasets (gitignored locally):**
  - `data/processed/raw_nasa_omni2.csv`
  - `data/processed/raw_noaa_swpc.csv`
  - `data/processed/geomagnetic_combined_raw.csv`

### 2. Data Cleaning & Exploratory Analysis (`src/notebooks/EDA.ipynb`)
- Inspected schema, timestamps, units, sentinel/fill values (`999.9`, `9999.0`, `9999999.0`, `99.99`), and class imbalance.
- Aligned multi-source measurements and engineered target labels (`risk_class`, `risk_label`).
- Produced the cleaned, modeling-ready time-series dataset:
  - **`data/processed/geomagnetic_cleaned.csv`** — **224,764 rows × 14 columns**

#### Cleaned Dataset Schema
| Column | Description |
| :--- | :--- |
| `timestamp` | UTC hourly timestamp |
| `bt_nt` | Total interplanetary magnetic field magnitude (nT) |
| `bx_gsm_nt`, `by_gsm_nt`, `bz_gsm_nt` | IMF vector components in GSM coordinates (nT) |
| `proton_temp_k` | Solar-wind proton temperature (K) |
| `proton_density_cm3` | Solar-wind proton density (cm⁻³) |
| `solar_wind_speed_kms` | Bulk solar-wind speed (km/s) |
| `flow_pressure_npa` | Solar-wind dynamic flow pressure (nPa) |
| `kp_index` | Planetary geomagnetic Kp index |
| `dst_nt` | Disturbance storm-time (Dst) index (nT) |
| `source` | Data origin (`NASA_OMNI2` / `NOAA_SWPC_LIVE`) |
| `risk_class`, `risk_label` | Geomagnetic storm risk target |

---

## Repository Structure

```text
Envision/
├── data/
│   └── processed/
│       └── geomagnetic_cleaned.csv      # Cleaned time-series dataset (224,764 × 14)
├── src/
│   ├── notebooks/
│   │   └── EDA.ipynb                    # Round 1 EDA, cleaning & feature/imbalance analysis
│   └── preprocessing/
│       └── collect_data.py              # NASA OMNI2 + NOAA SWPC ingestion pipeline
├── main.py
├── requirements.txt
├── .gitignore                           # Excludes raw CSVs & cache artifacts
└── README.md
```

---

## Setup & Usage

```bash
pip install -r requirements.txt
python -m src.preprocessing.collect_data
```

---

## Roadmap (Next Rounds)

- **Round 2 — Data Visualization:** Interactive timeline of solar-wind & IMF parameters (`Bz`, `Bt`, speed, pressure), historical geomagnetic storm periods, class-wise comparisons, and a risk-monitoring dashboard (Plotly / Streamlit).
- **Round 3 — Deep Learning & AI Solutions:** Time-aware train/validation/test splits, baseline classifiers (Random Forest / XGBoost) + sequence model (LSTM), held-out evaluation handling class imbalance, feature-importance explainability, and uncertainty communication integrated into the dashboard.
