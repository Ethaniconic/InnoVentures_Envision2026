import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import shap
import streamlit as st
import torch
import torch.nn as nn

from config import CLASS_NAMES, CORE_COLS, SEQ_LEN
from data_prep import GRU_COLS, add_physics_features, add_xgb_features, load_continuous_data
from models import BiGRUAttention

# ==========================================
# 0. PAGE CONFIG & CUSTOM MISSION-CONTROL CSS
# ==========================================
st.set_page_config(
    page_title="PS06 | Space Weather Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid='stSidebar'], [data-testid='collapsedControl'] { display: none; }
    .stApp {
        background: radial-gradient(circle at top right, #0f1b33 0%, #060b14 55%, #04070d 100%);
        color: #f1f5f9;
    }
    .block-container {
        padding-top: 1.1rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 98% !important;
    }
    /* Header Banner */
    .mc-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 12px 18px;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid #1e293b;
        border-radius: 12px;
        margin-bottom: 12px;
    }
    .mc-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        color: #f8fafc;
        margin: 0;
    }
    .mc-sub {
        font-size: 0.82rem;
        color: #94a3b8;
        margin: 2px 0 0 0;
    }
    .mc-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.35);
        background: rgba(14, 165, 233, 0.12);
        color: #38bdf8;
    }
    .pulse-dot {
        width: 8px; height: 8px; border-radius: 50%;
        background: #22c55e;
        box-shadow: 0 0 8px #22c55e;
        display: inline-block;
    }
    /* Custom KPI Cards */
    .kpi-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid #1e293b;
        border-left: 4px solid var(--accent, #38bdf8);
        border-radius: 10px;
        padding: 12px 14px;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.76rem;
        color: #cbd5e1;
        margin-top: 4px;
    }
    /* Hub Status Rows */
    .hub-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 10px;
        margin-bottom: 5px;
        background: rgba(30, 41, 59, 0.45);
        border-radius: 8px;
        font-size: 0.82rem;
    }
    .hub-pill-risk {
        background: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.45);
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .hub-pill-ok {
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.35);
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    /* Tabs polish */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #1e293b;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(15, 23, 42, 0.6);
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        color: #94a3b8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(30, 41, 59, 0.95) !important;
        color: #38bdf8 !important;
        border-bottom: 2px solid #38bdf8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

COLORS = ["#22c55e", "#f59e0b", "#ef4444"]
RISK_LAT_LIMITS = [66, 57, 45]

FAMOUS_STORMS = {
    "May 2024 G5 Superstorm (Kp 9.0)": ("2024-05-10", "2024-05-13"),
    "Oct 2024 G4 Storm (Kp 8.7)": ("2024-10-10", "2024-10-12"),
    "Nov 2003 Superstorm (Dst -422 nT)": ("2003-11-19", "2003-11-22"),
    "Bastille Day 2000 Storm (Kp 9.0)": ("2000-07-14", "2000-07-17"),
    "Nov 2001 Severe Storm (Bz -57.8 nT)": ("2001-11-05", "2001-11-08"),
}

INFRA_HUBS = pd.DataFrame([
    {"hub": "Reykjavik (Grid / HF)", "lat": 64.1, "lon": -21.9},
    {"hub": "Fairbanks (GNSS / Sat)", "lat": 64.8, "lon": -147.7},
    {"hub": "Oslo (Nordic Grid)", "lat": 59.9, "lon": 10.7},
    {"hub": "London (UK Grid / Comms)", "lat": 51.5, "lon": -0.1},
    {"hub": "Toronto (Hydro-Quebec / NE)", "lat": 43.7, "lon": -79.4},
    {"hub": "Hobart (Southern Grid)", "lat": -42.9, "lon": 147.3},
])


def kpi_card(label, value, delta, accent="#38bdf8"):
    return f"""
    <div class="kpi-card" style="--accent: {accent};">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta">{delta}</div>
    </div>
    """


def style_fig(fig, height=340, margin=None):
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        margin=margin or dict(l=10, r=10, t=34, b=10),
        font=dict(color="#cbd5e1", size=11),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    return fig


# ==========================================
# 1. LOAD MODELS, METADATA & HISTORICAL DATA
# ==========================================
@st.cache_resource
def load_models():
    xgb = joblib.load("../models/xgb_model.joblib")
    with open("../models/xgb_meta.json") as f:
        meta = json.load(f)
    with open("../visualizations/ensemble_config.json") as f:
        ens_cfg = json.load(f)

    scaler = joblib.load("../models/bigru_scaler.joblib")
    gru = BiGRUAttention(input_dim=len(GRU_COLS))
    gru.load_state_dict(torch.load("../models/bigru_model.pt", map_location="cpu", weights_only=True))
    gru.eval()

    explainer = shap.TreeExplainer(xgb)
    return xgb, meta, ens_cfg, gru, scaler, explainer


@st.cache_data
def load_history():
    df = load_continuous_data()
    df, _ = add_xgb_features(df)
    return df


# ==========================================
# 2. LIVE NOAA FEEDS (RTSW 1m + ACE 1h + OVATION)
# ==========================================
@st.cache_data(ttl=180)
def fetch_live_noaa():
    try:
        mag_1m = pd.DataFrame(requests.get("https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json", timeout=10).json())
        pls_1m = pd.DataFrame(requests.get("https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json", timeout=10).json())
        mag_1m = mag_1m[mag_1m["active"] == True].rename(columns={
            "time_tag": "timestamp", "bt": "bt_nt", "bx_gsm": "bx_gsm_nt",
            "by_gsm": "by_gsm_nt", "bz_gsm": "bz_gsm_nt"
        })[["timestamp", "bt_nt", "bx_gsm_nt", "by_gsm_nt", "bz_gsm_nt"]]
        pls_1m = pls_1m[pls_1m["active"] == True].rename(columns={
            "time_tag": "timestamp", "proton_density": "proton_density_cm3",
            "proton_speed": "solar_wind_speed_kms", "proton_temperature": "proton_temp_k"
        })[["timestamp", "proton_density_cm3", "solar_wind_speed_kms", "proton_temp_k"]]

        mag_1h = pd.DataFrame(requests.get("https://services.swpc.noaa.gov/json/ace/mag/ace_mag_1h.json", timeout=10).json()).rename(columns={
            "time_tag": "timestamp", "bt": "bt_nt", "gsm_bx": "bx_gsm_nt",
            "gsm_by": "by_gsm_nt", "gsm_bz": "bz_gsm_nt"
        })[["timestamp", "bt_nt", "bx_gsm_nt", "by_gsm_nt", "bz_gsm_nt"]]
        pls_1h = pd.DataFrame(requests.get("https://services.swpc.noaa.gov/json/ace/swepam/ace_swepam_1h.json", timeout=10).json()).rename(columns={
            "time_tag": "timestamp", "dens": "proton_density_cm3",
            "speed": "solar_wind_speed_kms", "temperature": "proton_temp_k"
        })[["timestamp", "proton_density_cm3", "solar_wind_speed_kms", "proton_temp_k"]]

        for d in (mag_1m, pls_1m, mag_1h, pls_1h):
            d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
            for c in d.columns[1:]:
                d[c] = pd.to_numeric(d[c], errors="coerce")

        live_1m = (
            mag_1m.set_index("timestamp").resample("5min").mean()
            .join(pls_1m.set_index("timestamp").resample("5min").mean(), how="inner")
            .ffill().bfill().reset_index()
        )
        live_1m = add_physics_features(live_1m)

        live_1h = (
            mag_1h.set_index("timestamp").resample("1h").mean()
            .join(pls_1h.set_index("timestamp").resample("1h").mean(), how="inner")
            .ffill().bfill().tail(48).reset_index()
        )
        live_1h = add_physics_features(live_1h)
        live_1h, _ = add_xgb_features(live_1h)
        return live_1h, live_1m, True
    except Exception:
        return None, None, False


@st.cache_data(ttl=180)
def fetch_live_ovation():
    try:
        raw = requests.get("https://services.swpc.noaa.gov/json/ovation_aurora_latest.json", timeout=10).json()
        arr = np.array(raw["coordinates"])
        df = pd.DataFrame(arr, columns=["lon", "lat", "intensity"])
        df["lon"] = np.where(df["lon"] > 180, df["lon"] - 360, df["lon"])
        return df[df["intensity"] > 5], raw.get("Forecast Time", "Live")
    except Exception:
        return pd.DataFrame(columns=["lon", "lat", "intensity"]), "Unavailable"


# ==========================================
# 3. MODEL INFERENCE (ENSEMBLE + MC DROPOUT + SHAP)
# ==========================================
def enable_mc_dropout_only(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def predict_window(df_slice, xgb, xgb_cols, ens_cfg, gru, scaler, explainer, mc_passes=20):
    last_row = df_slice[xgb_cols].iloc[[-1]]
    xgb_p = xgb.predict_proba(last_row)[0]

    sv = explainer.shap_values(last_row)
    storm_shap = sv[0, :, 2] if isinstance(sv, np.ndarray) else sv[2][0]
    shap_df = pd.DataFrame({"feature": xgb_cols, "impact": storm_shap})
    shap_df = shap_df.reindex(shap_df["impact"].abs().sort_values(ascending=False).index).head(6)

    seq_arr = scaler.transform(df_slice[GRU_COLS].tail(SEQ_LEN))
    if len(seq_arr) < SEQ_LEN:
        pad = np.repeat(seq_arr[:1], SEQ_LEN - len(seq_arr), axis=0)
        seq_arr = np.vstack([pad, seq_arr])
    seq_t = torch.tensor(seq_arr, dtype=torch.float32).unsqueeze(0)

    gru.eval()
    with torch.no_grad():
        _, attn_w = gru(seq_t, return_weights=True)
        attn_weights = attn_w.squeeze(0).numpy()

    enable_mc_dropout_only(gru)
    with torch.no_grad():
        mc_probs = np.array([torch.softmax(gru(seq_t), dim=1).numpy()[0] for _ in range(mc_passes)])
    gru.eval()

    gru_p = mc_probs.mean(axis=0)
    storm_unc = mc_probs[:, 2].std() * 100.0

    blend = ens_cfg["bigru_weight"] * gru_p + ens_cfg["xgb_weight"] * xgb_p
    pred_cls = 0
    if (blend[1] + blend[2]) >= ens_cfg["t_elev"]:
        pred_cls = 1
    if blend[2] >= ens_cfg["t_storm"]:
        pred_cls = 2

    return pred_cls, blend, xgb_p, gru_p, storm_unc, attn_weights, shap_df


# ==========================================
# 4. GEOMAGNETIC OVAL HEATMAP & MAP RENDERER
# ==========================================
def compute_geomag_lat(lat_deg, lon_deg):
    pole_lat, pole_lon = np.radians(80.65), np.radians(-72.68)
    lat_r, lon_r = np.radians(lat_deg), np.radians(lon_deg)
    return np.degrees(np.arcsin(np.clip(
        np.sin(lat_r) * np.sin(pole_lat)
        + np.cos(lat_r) * np.cos(pole_lat) * np.cos(lon_r - pole_lon),
        -1.0, 1.0,
    )))


def generate_model_risk_map_grid(storm_prob, elev_prob, utc_hour=0):
    lons = np.arange(-180, 180, 2)
    lats = np.arange(-86, 87, 2)
    lon_g, lat_g = np.meshgrid(lons, lats)

    severity = min(1.0, storm_prob + 0.35 * elev_prob)
    geomag_lat = compute_geomag_lat(lat_g, lon_g)

    midnight_lon = (180.0 - 15.0 * utc_hour) % 360.0 - 180.0
    mlt_cos = np.cos(np.radians(lon_g - midnight_lon))

    oval_center_lat = (68.0 - 20.0 * severity) - 3.5 * mlt_cos
    oval_width = 4.5 + 4.5 * severity
    nightside_boost = 0.72 + 0.28 * mlt_cos

    ring = np.exp(-0.5 * ((np.abs(geomag_lat) - oval_center_lat) / oval_width) ** 2)
    intensity = np.clip(ring * nightside_boost * (25.0 + 75.0 * severity), 0, 100)

    grid = pd.DataFrame({"lon": lon_g.ravel(), "lat": lat_g.ravel(), "intensity": intensity.ravel()})
    return grid[grid["intensity"] > 8]


def render_global_map(heat_df, pred_cls, storm_prob, title_note):
    lat_limit = int(round(66 - 22 * storm_prob)) if pred_cls == 2 else RISK_LAT_LIMITS[pred_cls]

    fig = px.density_map(
        heat_df, lat="lat", lon="lon", z="intensity", radius=9,
        center={"lat": 32, "lon": -20}, zoom=1.55,
        map_style="carto-darkmatter",
        color_continuous_scale="Turbo", range_color=[0, 100],
        labels={"intensity": "Risk Index"},
    )

    # Dipole-tilted geomagnetic risk boundary (tracks the actual auroral oval)
    lons = np.arange(-180, 181, 6)
    dipole_shift = 9.35 * np.cos(np.radians(lons + 72.68))
    north_boundary = np.clip(lat_limit - dipole_shift, 15, 85)
    south_boundary = np.clip(-lat_limit - dipole_shift, -85, -15)

    for b_lats, label in [
        (north_boundary, f"North Dipole Risk Limit (~{lat_limit}° GM)"),
        (south_boundary, f"South Dipole Risk Limit (~{lat_limit}° GM)"),
    ]:
        fig.add_trace(go.Scattermap(
            lat=b_lats, lon=lons, mode="lines",
            line=dict(color=COLORS[pred_cls], width=2.2), name=label,
        ))

    hubs = INFRA_HUBS.copy()
    hubs["gm_lat"] = np.abs(compute_geomag_lat(hubs["lat"].values, hubs["lon"].values))
    hubs["at_risk"] = hubs["gm_lat"] >= lat_limit
    hubs["status"] = np.where(hubs["at_risk"], "AT RISK (Inside Oval)", "Nominal")
    hubs["color"] = np.where(hubs["at_risk"], "#ef4444", "#22c55e")

    fig.add_trace(go.Scattermap(
        lat=hubs["lat"], lon=hubs["lon"], mode="markers+text",
        marker=dict(size=10, color=hubs["color"]),
        text=hubs["hub"], textposition="top right",
        textfont=dict(size=10, color="#f8fafc"),
        hovertext=hubs["hub"] + " | GM Lat: " + hubs["gm_lat"].round(1).astype(str) + "° — " + hubs["status"],
        name="Grid & GNSS Hubs",
    ))

    fig.update_layout(
        height=560,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=34, b=0),
        title=dict(text=title_note, font=dict(size=12.5, color="#cbd5e1"), x=0.01),
        coloraxis_colorbar=dict(
            title="Energy", len=0.55, thickness=12,
            yanchor="middle", y=0.5, bgcolor="rgba(15,23,42,0.6)"
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=0.01, x=0.01,
            bgcolor="rgba(15,23,42,0.8)", font=dict(size=10.5)
        ),
    )
    return fig, hubs, lat_limit


def render_storm_gauge(storm_prob_pct, unc_pct, t_storm_pct, pred_cls):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=storm_prob_pct,
        number={"suffix": "%", "font": {"size": 34, "color": COLORS[pred_cls]}},
        title={"text": f"Storm Probability (±{unc_pct:.1f}% MC)", "font": {"size": 12, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
            "bar": {"color": COLORS[pred_cls], "thickness": 0.32},
            "bgcolor": "rgba(30,41,59,0.5)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "rgba(34,197,94,0.16)"},
                {"range": [35, t_storm_pct], "color": "rgba(245,158,11,0.18)"},
                {"range": [t_storm_pct, 100], "color": "rgba(239,68,68,0.22)"},
            ],
            "threshold": {
                "line": {"color": "#f8fafc", "width": 2.5},
                "thickness": 0.8,
                "value": t_storm_pct,
            },
        },
    ))
    return style_fig(fig, height=200, margin=dict(l=18, r=18, t=36, b=6))


# ==========================================
# 5. MAIN DASHBOARD
# ==========================================
xgb, meta, ens_cfg, gru, scaler, explainer = load_models()
xgb_cols = meta["features"]
hist_df = load_history()

# Top Mission-Control Header
st.markdown(
    """
    <div class="mc-header">
        <div>
            <div class="mc-title">🛰️ SPACE WEATHER MISSION CONTROL</div>
            <div class="mc-sub">PS06 Geomagnetic Storm Intelligence · XGBoost (Newell Physics + 24h) + Conv1D-BiGRU-Attention · Team InnoVentures</div>
        </div>
        <div class="mc-badge">
            <span class="pulse-dot"></span>
            2024–2025 Holdout: 0.7464 Macro F1 · 0.8124 Storm PR-AUC
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Single-Row Command Deck
with st.container(border=True):
    c_mode, c_ctrl = st.columns([1.3, 3.0], vertical_alignment="center")
    mode = c_mode.radio(
        "Operational Mode",
        ["🔴 Live NOAA Feed", "⏪ Historical Storm Replay"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode.startswith("🔴"):
        feed_window_hrs = c_ctrl.radio(
            "Live Telemetry Window",
            [3, 6, 24],
            index=1,
            format_func=lambda h: f"Last {h} Hours (5-min RTSW)",
            horizontal=True,
            label_visibility="collapsed",
        )
    else:
        c_ev, c_hr = c_ctrl.columns([1.3, 1.7], vertical_alignment="center")
        event_name = c_ev.selectbox("Recorded Historical Storm", list(FAMOUS_STORMS.keys()), label_visibility="collapsed")
        s_str, e_str = FAMOUS_STORMS[event_name]
        s_ts, e_ts = pd.Timestamp(s_str, tz="UTC"), pd.Timestamp(e_str, tz="UTC") + pd.Timedelta(days=1)
        event_hours = hist_df[(hist_df["timestamp"] >= s_ts) & (hist_df["timestamp"] < e_ts)].reset_index(drop=True)
        hour_idx = c_hr.slider(
            "Scrub Storm Timeline (UTC Hour)",
            min_value=0,
            max_value=max(0, len(event_hours) - 1),
            value=int(event_hours["kp_index"].idxmax()) if not event_hours.empty else 0,
        )

tab_main, tab_history, tab_eval = st.tabs([
    "🌍 Live / Replay Mission Map & Telemetry",
    "📅 26-Year Solar-Cycle & Risk Surface Heatmaps",
    "📊 Round 3 Benchmark & Uncertainty Audit",
])

# ------------------------------------------
# TAB 1: COMMAND CENTER (KPIs + MAP + AI PANEL + TELEMETRY/SHAP)
# ------------------------------------------
with tab_main:
    if mode.startswith("🔴"):
        live_1h, live_1m, is_online = fetch_live_noaa()
        ovation_df, ovation_time = fetch_live_ovation()

        if not is_online or live_1h is None or len(live_1h) < SEQ_LEN:
            st.warning("NOAA live feed temporarily unreachable — displaying latest historical 24h fallback window.")
            active_slice = hist_df.tail(48).copy()
            feed_df = active_slice.tail(feed_window_hrs)
            pred_cls, blend, xgb_p, gru_p, unc, attn_w, shap_df = predict_window(
                active_slice, xgb, xgb_cols, ens_cfg, gru, scaler, explainer
            )
            heat_df = generate_model_risk_map_grid(blend[2], blend[1], utc_hour=int(active_slice["timestamp"].iloc[-1].hour))
            map_title = "Fallback Geomagnetic Risk Oval (Offline Mode)"
        else:
            active_slice = live_1h
            cutoff = live_1m["timestamp"].max() - pd.Timedelta(hours=feed_window_hrs)
            feed_df = live_1m[live_1m["timestamp"] >= cutoff].copy()
            if feed_df.empty:
                feed_df = active_slice.tail(feed_window_hrs).copy()
            pred_cls, blend, xgb_p, gru_p, unc, attn_w, shap_df = predict_window(
                active_slice, xgb, xgb_cols, ens_cfg, gru, scaler, explainer
            )
            heat_df = ovation_df if not ovation_df.empty else generate_model_risk_map_grid(
                blend[2], blend[1], utc_hour=int(feed_df["timestamp"].iloc[-1].hour)
            )
            map_title = f"Live NOAA OVATION Energy Heatmap + Dipole Risk Boundary · Updated: {ovation_time}"

        cur_bz = feed_df["bz_gsm_nt"].iloc[-1]
        cur_spd = feed_df["solar_wind_speed_kms"].iloc[-1]
        cur_newell = feed_df["newell_coupling"].iloc[-1]
        k2_html = kpi_card("Telemetry Stream", "NOAA LIVE", f"Last {feed_window_hrs}h RTSW + ACE 1h", "#38bdf8")
    else:
        if event_hours.empty:
            st.warning(f"No continuous records available for {event_name}.")
            st.stop()
        selected_ts = event_hours.loc[hour_idx, "timestamp"]
        hist_pos = int(hist_df.index[hist_df["timestamp"] == selected_ts][0])
        active_slice = hist_df.iloc[max(0, hist_pos - SEQ_LEN + 1) : hist_pos + 1]

        pred_cls, blend, xgb_p, gru_p, unc, attn_w, shap_df = predict_window(
            active_slice, xgb, xgb_cols, ens_cfg, gru, scaler, explainer
        )
        actual_kp = event_hours.loc[hour_idx, "kp_index"]
        actual_lbl = event_hours.loc[hour_idx, "risk_label"]
        cur_bz = active_slice["bz_gsm_nt"].iloc[-1]
        cur_spd = active_slice["solar_wind_speed_kms"].iloc[-1]
        cur_newell = active_slice["newell_coupling"].iloc[-1]

        heat_df = generate_model_risk_map_grid(blend[2], blend[1], utc_hour=int(selected_ts.hour))
        map_title = f"IGRF Dipole Risk Heatmap — {event_name} · {selected_ts.strftime('%Y-%m-%d %H:%M UTC')}"
        k2_html = kpi_card("Recorded Ground Truth", f"Kp {actual_kp:.1f}", actual_lbl, "#a855f7")

    # 1. Custom HTML KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_card("Ensemble Risk Alert", CLASS_NAMES[pred_cls].split(" (")[0], f"Storm Prob: {blend[2]*100:.1f}% (±{unc:.1f}%)", COLORS[pred_cls]), unsafe_allow_html=True)
    k2.markdown(k2_html, unsafe_allow_html=True)
    k3.markdown(kpi_card("IMF Bz (GSM)", f"{cur_bz:+.1f} nT", "Southward Reconnection" if cur_bz < -5 else "Nominal Orientation", "#ef4444" if cur_bz < -5 else "#38bdf8"), unsafe_allow_html=True)
    k4.markdown(kpi_card("Solar Wind Speed", f"{cur_spd:.0f} km/s", "High-Speed Stream" if cur_spd > 550 else "Ambient Solar Wind", "#f59e0b" if cur_spd > 550 else "#22c55e"), unsafe_allow_html=True)
    k5.markdown(kpi_card("Newell Coupling", f"{cur_newell:.2f}", f"Flow Pressure: {active_slice['p_dyn_calc'].iloc[-1]:.2f} nPa", "#14b8a6"), unsafe_allow_html=True)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 2. Split Command Center: Global Map (Left) + AI Intelligence Panel (Right)
    col_map, col_ai = st.columns([1.95, 1.0], gap="medium")

    with col_map:
        fig_map, hubs_status, lat_limit = render_global_map(heat_df, pred_cls, blend[2], map_title)
        st.plotly_chart(fig_map, width="stretch")

    with col_ai:
        with st.container(border=True):
            st.plotly_chart(
                render_storm_gauge(blend[2] * 100, unc, ens_cfg["t_storm"] * 100, pred_cls),
                width="stretch",
            )

            # Model Agreement Bar (XGBoost vs Bi-GRU vs Blended Ensemble)
            agree_df = pd.DataFrame({
                "Model": ["XGBoost", "Conv-BiGRU", "Ensemble"],
                "Quiet": [xgb_p[0] * 100, gru_p[0] * 100, blend[0] * 100],
                "Elevated": [xgb_p[1] * 100, gru_p[1] * 100, blend[1] * 100],
                "Storm": [xgb_p[2] * 100, gru_p[2] * 100, blend[2] * 100],
            })
            fig_agree = go.Figure()
            for cls_name, clr in [("Quiet", "#22c55e"), ("Elevated", "#f59e0b"), ("Storm", "#ef4444")]:
                fig_agree.add_trace(go.Bar(
                    y=agree_df["Model"], x=agree_df[cls_name], name=cls_name,
                    orientation="h", marker_color=clr
                ))
            fig_agree.update_layout(
                barmode="stack",
                title=dict(text="Model Probability Breakdown (%)", font=dict(size=12, color="#94a3b8")),
                legend=dict(orientation="h", yanchor="bottom", y=-0.38, x=0.0, font=dict(size=10)),
            )
            st.plotly_chart(style_fig(fig_agree, height=160, margin=dict(l=5, r=5, t=28, b=36)), width="stretch")

            # Live Infrastructure Hub Watchlist
            st.markdown(
                f"<div style='font-size:0.78rem; color:#94a3b8; font-weight:600; margin:6px 0 6px 0;'>"
                f"INFRASTRUCTURE WATCHLIST (DIPOLE LIMIT: ~{lat_limit}° GM)</div>",
                unsafe_allow_html=True,
            )
            for _, row in hubs_status.sort_values("gm_lat", ascending=False).iterrows():
                pill = "<span class='hub-pill-risk'>AT RISK</span>" if row["at_risk"] else "<span class='hub-pill-ok'>NOMINAL</span>"
                st.markdown(
                    f"<div class='hub-row'><span>{row['hub']}</span>{pill}</div>",
                    unsafe_allow_html=True,
                )

    # 3. Bottom Telemetry + Explainability Row
    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    b_left, b_right = st.columns([1.35, 1.0], gap="medium")

    with b_left:
        with st.container(border=True):
            if mode.startswith("🔴"):
                fig_ts = make_subplots(
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                    subplot_titles=(f"Live IMF Bz & |B| — Last {feed_window_hrs}h (5-min)", "Live Solar-Wind Speed (km/s)")
                )
                fig_ts.add_trace(go.Scatter(
                    x=feed_df["timestamp"], y=feed_df["bz_gsm_nt"], name="IMF Bz (nT)",
                    line=dict(color="#38bdf8", width=2), fill="tozeroy", fillcolor="rgba(56,189,248,0.12)"
                ), row=1, col=1)
                fig_ts.add_trace(go.Scatter(
                    x=feed_df["timestamp"], y=feed_df["bt_nt"], name="IMF |B| (nT)",
                    line=dict(color="#a855f7", dash="dot", width=1.6)
                ), row=1, col=1)
                fig_ts.add_hline(y=0, line_dash="dash", line_color="#64748b", row=1, col=1)
                fig_ts.add_trace(go.Scatter(
                    x=feed_df["timestamp"], y=feed_df["solar_wind_speed_kms"], name="Speed (km/s)",
                    line=dict(color="#f59e0b", width=2)
                ), row=2, col=1)
            else:
                fig_ts = make_subplots(
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                    subplot_titles=(f"IMF Bz (nT) — {event_name}", "Recorded Planetary Kp vs. G1 Storm Threshold (Kp = 5)")
                )
                fig_ts.add_trace(go.Scatter(
                    x=event_hours["timestamp"], y=event_hours["bz_gsm_nt"], name="IMF Bz (nT)",
                    line=dict(color="#38bdf8", width=2), fill="tozeroy", fillcolor="rgba(56,189,248,0.12)"
                ), row=1, col=1)
                fig_ts.add_hline(y=0, line_dash="dash", line_color="#64748b", row=1, col=1)
                fig_ts.add_trace(go.Scatter(
                    x=event_hours["timestamp"], y=event_hours["kp_index"], name="Recorded Kp",
                    line=dict(color="#ef4444", width=2), fill="tozeroy", fillcolor="rgba(239,68,68,0.18)"
                ), row=2, col=1)
                fig_ts.add_hline(y=5.0, line_dash="dash", line_color="#ef4444", row=2, col=1)
                fig_ts.add_vline(x=selected_ts, line_width=2, line_dash="dot", line_color="#22c55e")

            fig_ts.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0))
            st.plotly_chart(style_fig(fig_ts, height=365), width="stretch")

    with b_right:
        with st.container(border=True):
            shap_plot = shap_df.sort_values("impact")
            fig_shap = px.bar(
                shap_plot, x="impact", y="feature", orientation="h",
                color=shap_plot["impact"] > 0,
                color_discrete_map={True: "#ef4444", False: "#38bdf8"},
                labels={"impact": "SHAP Log-Odds Impact", "feature": ""},
                title="Per-Alert SHAP Top Physical Drivers (XGBoost)",
            )
            fig_shap.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_shap, height=180, margin=dict(l=5, r=10, t=30, b=10)), width="stretch")

            hours_ago = [f"t-{SEQ_LEN - 1 - i}h" for i in range(SEQ_LEN)]
            fig_attn = px.bar(
                x=hours_ago, y=attn_w * 100,
                labels={"x": "24h Lookback", "y": "Weight (%)"},
                color=attn_w * 100, color_continuous_scale="Inferno",
                title="Conv1D-BiGRU Temporal Attention Profile",
            )
            fig_attn.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_attn, height=175, margin=dict(l=5, r=10, t=30, b=10)), width="stretch")

# ------------------------------------------
# TAB 2: 26-YEAR SOLAR-CYCLE + MODEL RISK SURFACE HEATMAPS
# ------------------------------------------
with tab_history:
    h_left, h_right = st.columns([1.25, 1.0], gap="medium")

    with h_left:
        with st.container(border=True):
            h = hist_df.copy()
            h["year"] = h["timestamp"].dt.year
            h["month"] = h["timestamp"].dt.month
            h["is_storm"] = (h["risk_class"] == 2).astype(int)
            pivot = h.pivot_table(index="year", columns="month", values="is_storm", aggfunc="sum").fillna(0)
            fig_hm = px.imshow(
                pivot, color_continuous_scale="Inferno", aspect="auto",
                labels=dict(x="Month", y="Year", color="Storm Hrs"),
                title="26-Year Geomagnetic Storm Density Heatmap (Year × Month)",
            )
            st.plotly_chart(style_fig(fig_hm, height=450), width="stretch")

    with h_right:
        with st.container(border=True):
            # Model-generated Bz vs Speed Risk Surface Heatmap
            bz_grid = np.linspace(-28, 10, 24)
            spd_grid = np.linspace(280, 850, 24)
            med = meta["medians"]
            rows = []
            for bz in bz_grid:
                bz_s = min(bz, 0.0)
                for spd in spd_grid:
                    bt = max(abs(bz) + 2.5, med.get("bt_nt", 5.1))
                    newell = (spd ** (4 / 3)) * (bt ** (2 / 3)) * (np.sin(np.arctan2(abs(med.get("by_gsm_nt", 0.0)), bz) / 2) ** (8 / 3)) / 1e4
                    pdyn = 1.6726e-6 * med.get("proton_density_cm3", 4.6) * (spd ** 2)
                    r = {c: med.get(c, 0.0) for c in xgb_cols}
                    r.update({
                        "bt_nt": bt, "bz_gsm_nt": bz, "solar_wind_speed_kms": spd,
                        "bz_south": bz_s, "newell_coupling": newell, "p_dyn_calc": pdyn,
                    })
                    for w in (3, 6, 12, 24):
                        if f"bz_{w}h_min" in r: r[f"bz_{w}h_min"] = bz
                        if f"bz_south_{w}h_sum" in r: r[f"bz_south_{w}h_sum"] = bz_s * w
                        if f"newell_{w}h_mean" in r: r[f"newell_{w}h_mean"] = newell
                        if f"newell_{w}h_max" in r: r[f"newell_{w}h_max"] = newell
                        if f"speed_{w}h_mean" in r: r[f"speed_{w}h_mean"] = spd
                        if f"bt_{w}h_mean" in r: r[f"bt_{w}h_mean"] = bt
                        if f"pdyn_{w}h_max" in r: r[f"pdyn_{w}h_max"] = pdyn
                    rows.append(r)

            prob_surface = xgb.predict_proba(pd.DataFrame(rows)[xgb_cols])[:, 2].reshape(len(bz_grid), len(spd_grid)) * 100
            fig_surf = px.imshow(
                prob_surface, x=np.round(spd_grid, 0), y=np.round(bz_grid, 1),
                origin="lower", aspect="auto", color_continuous_scale="Magma",
                labels=dict(x="Solar Wind Speed (km/s)", y="IMF Bz (nT)", color="Storm %"),
                title="Model Decision Surface Heatmap (IMF Bz vs. Wind Speed)",
            )
            fig_surf.add_scatter(
                x=[cur_spd], y=[cur_bz], mode="markers",
                marker=dict(color="#38bdf8", size=14, symbol="x", line=dict(width=2, color="white")),
                name="Active State",
            )
            st.plotly_chart(style_fig(fig_surf, height=450), width="stretch")

# ------------------------------------------
# TAB 3: ROUND 3 BENCHMARK & UNCERTAINTY AUDIT
# ------------------------------------------
with tab_eval:
    bench = pd.DataFrame([
        {"Model": "v1 — XGBoost (Balanced)", "Macro F1": 0.6400, "Storm F1": 0.6600, "Storm PR-AUC": np.nan, "Brier Score": np.nan},
        {"Model": "v2 — Ensemble (Core 7)", "Macro F1": 0.7177, "Storm F1": 0.7067, "Storm PR-AUC": 0.8095, "Brier Score": 0.0197},
        {"Model": "v3 — XGBoost (Newell+24h)", "Macro F1": 0.7177, "Storm F1": 0.7018, "Storm PR-AUC": 0.8016, "Brier Score": 0.0205},
        {"Model": "v3 — Conv-BiGRU (Focal)", "Macro F1": 0.7270, "Storm F1": 0.7214, "Storm PR-AUC": 0.7970, "Brier Score": 0.0216},
        {"Model": "v3 — Tuned Ensemble (50/50)", "Macro F1": 0.7464, "Storm F1": 0.7324, "Storm PR-AUC": 0.8124, "Brier Score": 0.0201},
    ])

    e1, e2 = st.columns([1.2, 1.0], gap="medium")
    with e1:
        with st.container(border=True):
            bench_melt = bench.melt(id_vars="Model", value_vars=["Macro F1", "Storm F1", "Storm PR-AUC"], var_name="Metric", value_name="Score")
            fig_bench = px.bar(
                bench_melt, x="Model", y="Score", color="Metric", barmode="group",
                color_discrete_map={"Macro F1": "#38bdf8", "Storm F1": "#ef4444", "Storm PR-AUC": "#f59e0b"},
                title="Iterative Model Progression on Unseen 2024–2025 Holdout",
            )
            fig_bench.update_yaxes(range=[0.55, 0.86])
            fig_bench.update_xaxes(tickangle=-15)
            st.plotly_chart(style_fig(fig_bench, height=370), width="stretch")

    with e2:
        with st.container(border=True):
            st.markdown("#### Holdout Metrics Table (2024–2025)")
            st.dataframe(
                bench,
                width="stretch",
                hide_index=True,
                column_config={
                    "Macro F1": st.column_config.NumberColumn(format="%.4f"),
                    "Storm F1": st.column_config.NumberColumn(format="%.4f"),
                    "Storm PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "Brier Score": st.column_config.NumberColumn(format="%.4f"),
                },
            )
            st.info(
                "**Honest Uncertainty & Operational Caveat:** Storm probabilities reflect calibrated geomagnetic hazard "
                "(Brier Score = 0.0201) paired with 20-pass Monte Carlo Dropout confidence intervals. Elevated alerts "
                "indicate heightened probability of magnetospheric disturbance—not guaranteed failure of any individual "
                "power grid, satellite, or communication asset."
            )