from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_PATH = f"{BASE_DIR}/data/processed/geomagnetic_cleaned.csv"

# 7 core features present in BOTH NASA_OMNI2 and NOAA_SWPC_LIVE
CORE_COLS = [
    "bt_nt",
    "bx_gsm_nt",
    "by_gsm_nt",
    "bz_gsm_nt",
    "proton_density_cm3",
    "solar_wind_speed_kms",
    "proton_temp_k",
]

TARGET_COL = "risk_class"
CLASS_NAMES = ["Quiet (Kp < 4)", "Elevated (Kp 4-5)", "Storm G1-G5 (Kp >= 5)"]

# Chronological split boundaries (zero temporal leakage)
TRAIN_END_YEAR = 2021
VAL_END_YEAR = 2023   # Test = 2024-2025 (includes May 2024 G5 Superstorm)

# Bi-GRU hyperparameters
SEQ_LEN = 24          # 24-hour lookback window
BATCH_SIZE = 128
HIDDEN_DIM = 64
EPOCHS = 12
LR = 1e-3