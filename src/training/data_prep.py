import numpy as np
import pandas as pd
from config import CORE_COLS, DATA_PATH, TRAIN_END_YEAR, VAL_END_YEAR

# 10 physics-enriched channels shared by BOTH Bi-GRU and XGBoost (works on live NOAA too)
GRU_COLS = CORE_COLS + ["bz_south", "newell_coupling", "p_dyn_calc"]


def load_continuous_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df = df[df["source"] == "NASA_OMNI2"].sort_values("timestamp").reset_index(drop=True)
    df[CORE_COLS] = df[CORE_COLS].ffill().bfill()
    return add_physics_features(df)


def add_physics_features(df):
    df = df.copy()
    # 1. Southward Bz only (northward Bz rarely drives storms)
    df["bz_south"] = np.minimum(df["bz_gsm_nt"], 0.0)

    # 2. Newell Magnetospheric Coupling Function: v^(4/3) * Bt_yz^(2/3) * sin^(8/3)(theta/2)
    bt_yz = np.sqrt(df["by_gsm_nt"] ** 2 + df["bz_gsm_nt"] ** 2)
    theta_c = np.arctan2(np.abs(df["by_gsm_nt"]), df["bz_gsm_nt"])
    df["newell_coupling"] = (
        (df["solar_wind_speed_kms"] ** (4 / 3))
        * (bt_yz ** (2 / 3))
        * (np.sin(theta_c / 2) ** (8 / 3))
    ) / 1e4  # scaled for numerical stability

    # 3. Derived dynamic flow pressure from density & speed (available in live NOAA too)
    df["p_dyn_calc"] = 1.6726e-6 * df["proton_density_cm3"] * (df["solar_wind_speed_kms"] ** 2)
    return df


def add_xgb_features(df):
    df = df.copy()

    # Cyclical seasonality (equinox storm peaks)
    month = df["timestamp"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    extra_cols = ["month_sin", "month_cos"]

    # Past-looking rolling windows (3h, 6h, 12h, 24h) capture cumulative storm energy
    for w in (3, 6, 12, 24):
        df[f"bz_{w}h_min"] = df["bz_gsm_nt"].rolling(w, min_periods=1).min()
        df[f"bz_south_{w}h_sum"] = df["bz_south"].rolling(w, min_periods=1).sum()
        df[f"newell_{w}h_mean"] = df["newell_coupling"].rolling(w, min_periods=1).mean()
        df[f"newell_{w}h_max"] = df["newell_coupling"].rolling(w, min_periods=1).max()
        df[f"speed_{w}h_mean"] = df["solar_wind_speed_kms"].rolling(w, min_periods=1).mean()
        df[f"bt_{w}h_mean"] = df["bt_nt"].rolling(w, min_periods=1).mean()
        df[f"pdyn_{w}h_max"] = df["p_dyn_calc"].rolling(w, min_periods=1).max()
        extra_cols.extend([
            f"bz_{w}h_min", f"bz_south_{w}h_sum", f"newell_{w}h_mean",
            f"newell_{w}h_max", f"speed_{w}h_mean", f"bt_{w}h_mean", f"pdyn_{w}h_max"
        ])

    # 3-hour shock deltas (detects sudden Coronal Mass Ejection arrival)
    df["speed_delta_3h"] = df["solar_wind_speed_kms"].diff(3).fillna(0.0)
    df["bt_delta_3h"] = df["bt_nt"].diff(3).fillna(0.0)
    df["bz_delta_3h"] = df["bz_gsm_nt"].diff(3).fillna(0.0)
    extra_cols.extend(["speed_delta_3h", "bt_delta_3h", "bz_delta_3h"])

    return df, GRU_COLS + extra_cols


def split_chronological(df):
    years = df["timestamp"].dt.year
    train_df = df[years <= TRAIN_END_YEAR].reset_index(drop=True)
    val_df = df[(years > TRAIN_END_YEAR) & (years <= VAL_END_YEAR)].reset_index(drop=True)
    test_df = df[years > VAL_END_YEAR].reset_index(drop=True)
    return train_df, val_df, test_df