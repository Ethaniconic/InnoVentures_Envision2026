import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from pathlib import Path

st.set_page_config(page_title="PS06 | Geomagnetic Risk Dashboard", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent.parent / "data/processed"

COLOR_MAP = {
    "Quiet (Kp < 4)": "#22c55e",
    "Elevated (Kp 4-5)": "#f59e0b",
    "Storm G1-G5 (Kp >= 5)": "#ef4444",
}
CLASS_ORDER = ["Quiet (Kp < 4)", "Elevated (Kp 4-5)", "Storm G1-G5 (Kp >= 5)"]

FAMOUS_STORMS = {
    "Custom Date Range": None,
    "May 2024 G5 Superstorm (Kp 9.0)": ("2024-05-08", "2024-05-15"),
    "Oct 2024 G4 Storm (Kp 8.7)": ("2024-10-08", "2024-10-14"),
    "Nov 2003 Superstorm (Kp 8.7)": ("2003-11-18", "2003-11-24"),
    "Bastille Day 2000 Storm (Kp 9.0)": ("2000-07-13", "2000-07-19"),
    "Latest Live NOAA Window (Dec 2026)": ("2026-12-12", "2026-12-20"),
}

@st.cache_data
def load_data():
    df = pd.read_csv(f"{BASE_DIR}/geomagnetic_cleaned.csv", parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    return df

df = load_data()

# --- SIDEBAR CONTROLS ---
st.sidebar.title("🛰️ Mission Controls")
preset = st.sidebar.selectbox("Historical Storm Preset", list(FAMOUS_STORMS.keys()), index=1)

min_d, max_d = df["timestamp"].min().date(), df["timestamp"].max().date()
if FAMOUS_STORMS[preset] is not None:
    s_default, e_default = pd.to_datetime(FAMOUS_STORMS[preset][0]).date(), pd.to_datetime(FAMOUS_STORMS[preset][1]).date()
else:
    s_default, e_default = pd.to_datetime("2024-01-01").date(), pd.to_datetime("2024-12-31").date()

s_default = max(min_d, min(max_d, s_default))
e_default = max(min_d, min(max_d, e_default))
date_range = st.sidebar.date_input("Date Range (UTC)", value=(s_default, e_default), min_value=min_d, max_value=max_d)
risk_filter = st.sidebar.multiselect("Risk Categories", CLASS_ORDER, default=CLASS_ORDER)

if len(date_range) != 2:
    st.stop()

start_ts = pd.Timestamp(date_range[0], tz="UTC")
end_ts = pd.Timestamp(date_range[1], tz="UTC") + pd.Timedelta(days=1)

view = df[(df["timestamp"] >= start_ts) & (df["timestamp"] < end_ts) & (df["risk_label"].isin(risk_filter))].copy()
if view.empty:
    st.warning("No records match the current filters.")
    st.stop()

# --- HEADER & KPI CARDS ---
st.title("🛰️ Geomagnetic Storm Activity & Risk Monitoring Dashboard")
st.caption("Sources: NASA SPDF OMNI2 (2000–2025) + NOAA SWPC Live Feed (Dec 2026) | 224,764 hourly records")

k1, k2, k3, k4, k5 = st.columns(5)
storm_hrs = int((view["risk_class"] == 2).sum())
storm_pct = (storm_hrs / len(view)) * 100
k1.metric("Hours in View", f"{len(view):,}")
k2.metric("Storm Hours (Kp ≥ 5)", f"{storm_hrs:,}", f"{storm_pct:.2f}% of window")
k3.metric("Peak Kp Index", f"{view['kp_index'].max():.1f}")
k4.metric("Strongest Southward Bz", f"{view['bz_gsm_nt'].min():.1f} nT")
k5.metric("Peak Wind Speed", f"{view['solar_wind_speed_kms'].max():.0f} km/s")

tab1, tab2, tab3 = st.tabs([
    "📈 Interactive Solar-Wind Timeline",
    "📊 Class Comparisons & Solar Cycles",
    "⚠️ Key Insights & Data Limitations"
])

# --- TAB 1: MULTI-PARAMETER TIMELINE ---
with tab1:
    span_days = (end_ts - start_ts).days
    if span_days > 45:
        plot_df = view.set_index("timestamp").resample("1D").agg({
            "bz_gsm_nt": "min", "bt_nt": "max", "solar_wind_speed_kms": "max",
            "flow_pressure_npa": "max", "kp_index": "max"
        }).reset_index()
        st.info(f"Showing daily peak/min aggregates across {span_days} days. Select a storm preset (≤ 45 days) for full hourly resolution.")
    else:
        plot_df = view

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=(
            "IMF Bz (Southward Driver) & Total Field |B| (nT)",
            "Solar Wind Speed (km/s)",
            "Flow Pressure (nPa)",
            "Planetary Kp Index (Storm Threshold = 5.0)"
        )
    )
    fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["bz_gsm_nt"], name="IMF Bz (nT)", line=dict(color="#38bdf8")), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["bt_nt"], name="IMF |B| (nT)", line=dict(color="#a855f7", dash="dot")), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)

    fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["solar_wind_speed_kms"], name="Speed (km/s)", line=dict(color="#f59e0b")), row=2, col=1)
    fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["flow_pressure_npa"], name="Pressure (nPa)", line=dict(color="#10b981")), row=3, col=1)

    fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["kp_index"], name="Kp Index", fill="tozeroy", line=dict(color="#ef4444")), row=4, col=1)
    fig.add_hline(y=5.0, line_dash="dash", line_color="#ef4444", annotation_text="G1 Storm (Kp=5)", row=4, col=1)
    fig.add_hline(y=4.0, line_dash="dot", line_color="#f59e0b", annotation_text="Elevated (Kp=4)", row=4, col=1)

    fig.update_layout(height=760, template="plotly_dark", hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig, width="stretch")

# --- TAB 2: CLASS COMPARISONS & HISTORICAL HEATMAP ---
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Solar-Wind Drivers Across Risk Categories")
        param = st.selectbox("Select Parameter to Compare", [
            "bz_gsm_nt", "bt_nt", "solar_wind_speed_kms", "flow_pressure_npa", "proton_density_cm3"
        ])
        sample_df = df.sample(min(25000, len(df)), random_state=42)
        fig_box = px.box(
            sample_df, x="risk_label", y=param, color="risk_label",
            category_orders={"risk_label": CLASS_ORDER}, color_discrete_map=COLOR_MAP,
            points=False, template="plotly_dark"
        )
        fig_box.update_layout(showlegend=False, xaxis_title="", height=420)
        st.plotly_chart(fig_box, width="stretch")

    with c2:
        st.subheader("26-Year Storm Frequency Heatmap (Year × Month)")
        pivot = df.assign(is_storm=(df["risk_class"] == 2).astype(int)).pivot_table(
            index="year", columns="month", values="is_storm", aggfunc="sum"
        ).fillna(0)
        fig_hm = px.imshow(
            pivot, color_continuous_scale="Inferno", aspect="auto",
            labels=dict(x="Month", y="Year", color="Storm Hours"), template="plotly_dark"
        )
        fig_hm.update_layout(height=420)
        st.plotly_chart(fig_hm, width="stretch")

    st.subheader("Annual Storm Hours Across Solar Cycles 23, 24 & 25")
    yearly = df.groupby("year").agg(storm_hours=("risk_class", lambda s: (s == 2).sum())).reset_index()
    fig_bar = px.bar(yearly, x="year", y="storm_hours", color="storm_hours", color_continuous_scale="YlOrRd", template="plotly_dark")
    fig_bar.update_layout(height=320, xaxis_title="Year", yaxis_title="Hours with Kp ≥ 5")
    st.plotly_chart(fig_bar, width="stretch")

# --- TAB 3: INSIGHTS & LIMITATIONS ---
with tab3:
    st.markdown("""
    ### Key Patterns Identified
    1. **Severe Class Imbalance:** Only **2.68%** of all hours (6,020 / 224,764) reach geomagnetic storm levels ($K_p \\ge 5$), requiring class-weighted modeling and PR-AUC / F1 evaluation in Round 3.
    2. **Southward $B_z$ + High Speed Coupling:** Median $B_z$ flips sharply negative while total IMF $|B|$ and solar wind speed spike hours *before* $K_p$ peaks—clearly visible in the May 2024 and Bastille Day 2000 presets.
    3. **11-Year Solar Cycle & Equinox Clustering:** The Year × Month heatmap reveals distinct solar maxima (2000–2005, 2015, 2024–2025) and higher storm density around March–April and September–October (Russell–McPherron effect).

    ### Data Limitations & Honest Uncertainty
    * **Satellite Sensor Dropouts During Extreme Events:** High-energy solar radiation during G4–G5 storms can temporarily blind L1 spacecraft sensors, causing short gaps handled via forward-fill (max 6h).
    * **Missing Live Fields:** `flow_pressure_npa` (1,923 rows) and `dst_nt` (172 rows) are absent in the live NOAA SWPC feed; Round 3 models should rely on the 7 core fields present in both streams.
    * **Risk ≠ Guaranteed Infrastructure Failure:** Elevated $K_p$ indicates geomagnetic hazard probability, not deterministic power-grid or satellite failure.
    """)