# PS06 | Space Weather Mission Control — Geomagnetic Storm Intelligence

An end-to-end data pipeline, hybrid machine-learning/deep-learning risk-estimation engine, and interactive Mission Control dashboard for monitoring solar-wind conditions and predicting geomagnetic storm risk categories (**Quiet**, **Elevated**, **Storm G1–G5**) to support early awareness for space-weather analysts, power utilities, and satellite/GNSS operators.

---

## Problem Statement

Solar-wind disturbances can trigger geomagnetic storms that induce currents in high-latitude power grids and disrupt satellite/GNSS operations. Reliable risk estimation is challenging because:
- Solar-wind and geomagnetic measurements originate from multiple space/ground sources with different timestamps, resolutions, and sentinel fill values.
- Severe storms (`Kp ≥ 5`) are rare, creating strong class imbalance.
- Solar-cycle patterns drift over time, so random train/test splits leak future regimes; strictly **chronological splits** are required.
- Operational alerts must quantify **uncertainty** and surface the **driving physical features** rather than claiming guaranteed infrastructure failure.

---

## Architecture & Pipeline

### 1. Data Ingestion & Cleaning (`src/preprocessing/collect_data.py`, `src/notebooks/EDA.ipynb`)
- **Historical Archive (NASA SPDF OMNI2, 2000–2025):** Pulled hourly L1 solar-wind plasma, IMF, Kp, and Dst measurements from NASA's HelioCloud S3 mirror (`gov-nasa-hdrl-data1`) using `cdflib`, replacing OMNI2 fill values (`999.9`, `9999.0`, `9999999.0`, `99.99`) with `NaN`.
- **Live Telemetry (NOAA SWPC):** Streams real-time L1 solar-wind magnetometer (`rtsw_mag_1m.json` + `ace_mag_1h.json`), plasma (`rtsw_wind_1m.json` + `ace_swepam_1h.json`), planetary Kp, and global OVATION auroral energy (`ovation_aurora_latest.json`).
- **Cleaned Dataset:** `data/processed/geomagnetic_cleaned.csv` (**224,764 hourly rows × 14 columns**), with targets `risk_class` (`0`: Quiet `Kp < 4`, `1`: Elevated `Kp 4–5`, `2`: Storm `Kp ≥ 5`) and `risk_label`. *(Raw CSVs are excluded via `.gitignore`.)*

### 2. Feature Engineering & Chronological Splits (`src/training/data_prep.py`, `src/training/config.py`)
- **Strict Chronological Split (Zero Temporal Leakage):**
  - **Train:** `2000–2021`
  - **Validation:** `2022–2023` (used for early stopping, ensemble weight selection, and threshold tuning)
  - **Holdout Test:** `2024–2025` (unseen evaluation period, including the May 2024 G5 and Oct 2024 G4 storms)
- **Physics & Temporal Features:** Engineered Newell solar-wind–magnetosphere coupling (`newell_coupling`), dynamic flow pressure (`p_dyn_calc`), southward IMF (`bz_south`), and multi-horizon rolling statistics (`3h`, `6h`, `12h`, `24h`).

### 3. Hybrid Ensemble & Explainability (`src/training/models.py`, `evaluate_ensemble.py`)
- **XGBoost Classifier (`train_xgb.py`):** Multi-class classifier trained on Newell physics + 24h rolling features, paired with **SHAP (`TreeExplainer`)** for per-alert physical driver attribution.
- **Conv1D-BiGRU + Attention (`train_bigru.py`):** 1D-Conv shock-front extractor + 2-layer Bidirectional GRU + temporal attention over 24-hour (`SEQ_LEN = 24`) sequences, trained with **Focal Loss** (`γ = 1.5`) and evaluated with **20-pass Monte Carlo Dropout** for uncertainty bounds.
- **Validation-Tuned Ensemble (`src/visualizations/ensemble_config.json`):** `0.50` Conv1D-BiGRU + `0.50` XGBoost with validation-tuned thresholds (`t_storm = 0.55`, `t_elev = 0.65`).

#### Holdout Benchmark (Unseen 2024–2025)
| Model | Macro F1 | Storm F1 | Storm PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| v1 — XGBoost (Balanced) | 0.6400 | 0.6600 | — | — |
| v2 — Ensemble (Core 7 Features) | 0.7177 | 0.7067 | 0.8095 | 0.0197 |
| v3 — XGBoost (Newell + 24h) | 0.7177 | 0.7018 | 0.8016 | 0.0205 |
| v3 — Conv1D-BiGRU + Attention (Focal Loss) | 0.7270 | 0.7214 | 0.7970 | 0.0216 |
| **v3 — Tuned Hybrid Ensemble (50/50)** | **0.7464** | **0.7324** | **0.8124** | **0.0201** |

### 4. Interactive Mission Control Dashboard (`src/training/app.py`)
- **Live NOAA Feed & Historical Storm Replay:** Real-time 5-min RTSW + 1h ACE inference alongside interactive hour-by-hour replay of historic superstorms (`May 2024 G5`, `Oct 2024 G4`, `Nov 2003`, `Bastille Day 2000`, `Nov 2001`).
- **Global Geomagnetic Risk Map:** Live NOAA OVATION global energy heatmap (or IGRF dipole + Magnetic Local Time oval model during historical replay) with dynamic risk-latitude boundaries and grid/GNSS hub status indicators.
- **Explainability & Audit Tabs:** Live Storm Probability Gauge (`± MC Uncertainty`), XGBoost vs. BiGRU agreement bars, per-alert SHAP drivers, 24-hour BiGRU attention weights, 26-year solar-cycle storm density heatmap, IMF Bz vs. speed risk surface, and Round 3 benchmark audit.

---

## Repository Structure

```text
Envision/
├── data/
│   └── processed/
│       └── geomagnetic_cleaned.csv        # Cleaned hourly dataset (224,764 × 14)
├── src/
│   ├── models/                            # Saved XGBoost, BiGRU weights, scaler & metadata
│   ├── notebooks/
│   │   └── EDA.ipynb                      # Round 1 EDA, cleaning & imbalance analysis
│   ├── preprocessing/
│   │   └── collect_data.py                # NASA OMNI2 (HelioCloud S3) + NOAA SWPC pipeline
│   ├── training/
│   │   ├── app.py                         # Space Weather Mission Control Streamlit app
│   │   ├── config.py                      # Features, splits & hyperparameters
│   │   ├── data_prep.py                   # Physics & 24h rolling feature engineering
│   │   ├── dataset.py                     # PyTorch sequence dataloaders
│   │   ├── models.py                      # XGBoost, FocalLoss & BiGRUAttention
│   │   ├── train_xgb.py                   # XGBoost training script
│   │   ├── train_bigru.py                 # Conv1D-BiGRU-Attention training script
│   │   └── evaluate_ensemble.py           # Chronological holdout evaluation & plots
│   ├── UI/
│   │   ├── app.py
│   │   └── dashboard.py                   # Round 2 exploratory dashboard
│   └── visualizations/
│       ├── ensemble_config.json           # Tuned ensemble weights & thresholds
│       ├── ensemble_cm.png                # Holdout confusion matrix
│       └── shap_storm_drivers.png         # Global SHAP feature importance
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Collect raw data (optional — cleaned dataset is already included):**
   ```bash
   python -m src.preprocessing.collect_data
   ```
3. **Train & evaluate models (optional — trained artifacts are in `src/models/`):**
   ```bash
   cd src/training
   python train_xgb.py
   python train_bigru.py
   python evaluate_ensemble.py
   ```
4. **Launch the Mission Control Dashboard:**
   ```bash
   cd src/training
   streamlit run app.py
   ```

---

> **Operational Caveat:** Storm probabilities represent calibrated magnetospheric hazard (`Brier Score = 0.0201`) with Monte Carlo Dropout uncertainty intervals. Elevated alerts indicate heightened geomagnetic disturbance likelihood and do not guarantee failure of any individual power grid, satellite, or communication asset.
