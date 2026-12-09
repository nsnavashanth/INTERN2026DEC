from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from utils.data_loader import load_data
from utils.preprocessing import add_co_prediction_features, filter_dataframe
from utils.anomaly_detection import load_or_train_isolation_forest
from utils.prediction import load_or_train_rf, FEATURES as RF_FEATURES
from utils.styling import inject_css
from utils.visualizations import timeseries, correlation_heatmap

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_iot_telemetry_25k.csv"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Environmental Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

@st.cache_resource
def build_models(df: pd.DataFrame):
    _, _, anomaly_df = load_or_train_isolation_forest(df, MODEL_DIR)
    featured = add_co_prediction_features(df)
    rf, metrics, evaluation = load_or_train_rf(featured, MODEL_DIR)
    merged = featured.merge(
        anomaly_df[["device", "datetime", "anomaly", "anomaly_score", "is_anomaly"]],
        on=["device", "datetime"],
        how="left",
    )
    return anomaly_df, rf, metrics, evaluation, merged

try:
    df = load_data(str(DATA_PATH))
    anomaly_df, rf_model, rf_metrics, rf_evaluation, modeled_df = build_models(df)
except Exception as exc:
    st.error(f"Application initialization failed: {exc}")
    st.stop()

st.sidebar.markdown("### ENVIRONMENTAL INTELLIGENCE")
st.sidebar.caption("IoT-based pollution monitoring platform")
page = st.sidebar.radio(
    "Navigation",
    [
        "Main Dashboard",
        "Environmental Monitoring",
        "Anomaly Alert Center",
        "Device Comparison",
        "Data Explorer",
        "Model Performance",
    ],
)

devices = sorted(df["device"].unique())
selected_devices = st.sidebar.multiselect("IoT devices", devices, default=devices)
if not selected_devices:
    selected_devices = devices

min_dt, max_dt = df["datetime"].min(), df["datetime"].max()
start_dt = st.sidebar.datetime_input("Start timestamp", min_dt)
end_dt = st.sidebar.datetime_input("End timestamp", max_dt)
if end_dt < start_dt:
    st.sidebar.error("End timestamp must be after start timestamp.")
    end_dt = start_dt

selected_sensor = st.sidebar.selectbox(
    "Primary sensor",
    ["co", "lpg", "smoke", "temp", "humidity", "light", "motion"],
)
speed = st.sidebar.select_slider("Replay speed", options=["Slow", "Normal", "Fast"], value="Normal")
speed_seconds = {"Slow": 3, "Normal": 1, "Fast": 0.25}[speed]

st.sidebar.divider()
st.sidebar.markdown("**Historical Data Replay**")
play = st.sidebar.button("▶ Play / Resume")
pause = st.sidebar.button("Ⅱ Pause")
reset = st.sidebar.button("↺ Restart")
if "replay_index" not in st.session_state:
    st.session_state.replay_index = 0
if "replaying" not in st.session_state:
    st.session_state.replaying = False
if play:
    st.session_state.replaying = True
if pause:
    st.session_state.replaying = False
if reset:
    st.session_state.replay_index = 0
    st.session_state.replaying = False
if st.session_state.replaying:
    st_autorefresh(interval=int(speed_seconds * 1000), key="replay_refresh")

filtered = filter_dataframe(
    modeled_df,
    selected_devices,
    pd.Timestamp(start_dt),
    pd.Timestamp(end_dt),
)

if st.session_state.replaying and not filtered.empty:
    replay_size = max(100, len(filtered) // 300)
    st.session_state.replay_index = min(
        st.session_state.replay_index + replay_size,
        len(filtered),
    )
    filtered = filtered.iloc[:st.session_state.replay_index]

if len(selected_devices) == 1:
    device = selected_devices[0]
    device_data = df[df["device"] == device]
else:
    device = "All selected devices"
    device_data = df[df["device"].isin(selected_devices)]
anomaly_count = int(filtered["is_anomaly"].sum()) if "is_anomaly" in filtered else 0

st.sidebar.divider()
st.sidebar.markdown("**Selected device information**")
st.sidebar.write(f"**Device:** {device}")
st.sidebar.write(f"**Records:** {len(device_data):,}")
st.sidebar.write(f"**First:** {device_data['datetime'].min()}")
st.sidebar.write(f"**Latest:** {device_data['datetime'].max()}")
st.sidebar.write(f"**Anomalies:** {anomaly_count:,}")
st.sidebar.caption("Activity status: historical replay; no claim of physical device availability.")

st.markdown("# ENVIRONMENTAL INTELLIGENCE")
st.markdown("#### IoT-Based Real-Time Pollution Monitoring & Analytics System")
st.caption("Historical telemetry analytics with statistical anomaly detection and CO prediction — not actual live hardware monitoring.")

def kpi_card(label, value, unit, status="status-good", sub=""):
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value} <span style="font-size:.72rem;color:#91aabd">{unit}</span></div>'
        f'<div class="kpi-sub {status}">{sub}</div></div>',
        unsafe_allow_html=True,
    )

def latest_with_change(frame, column):
    if frame.empty:
        return 0.0, 0.0
    vals = frame.sort_values("datetime")[column]
    if len(vals) < 2:
        return float(vals.iloc[-1]), 0.0
    return float(vals.iloc[-1]), float(vals.iloc[-1] - vals.iloc[-2])

def status_from_change(change, inverted=False):
    if change == 0:
        return "status-good", "No change"
    rise = change > 0
    if inverted:
        good = not rise
    else:
        good = not rise
    return ("status-warn" if rise else "status-good"), f"{abs(change):.4f} from previous"

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

co_latest, co_change = latest_with_change(filtered, "co")
lpg_latest, lpg_change = latest_with_change(filtered, "lpg")
smoke_latest, smoke_change = latest_with_change(filtered, "smoke")
temp_latest, temp_change = latest_with_change(filtered, "temp")
hum_latest, hum_change = latest_with_change(filtered, "humidity")

co_status, co_sub = status_from_change(co_change)
lpg_status, lpg_sub = status_from_change(lpg_change)
smoke_status, smoke_sub = status_from_change(smoke_change)
temp_status, temp_sub = status_from_change(temp_change)
hum_status, hum_sub = status_from_change(hum_change)

if page == "Main Dashboard":
    cols = st.columns(6)
    with cols[0]: kpi_card("Latest CO", f"{co_latest:.6f}", "raw sensor", co_status, co_sub)
    with cols[1]: kpi_card("Latest LPG", f"{lpg_latest:.6f}", "raw sensor", lpg_status, lpg_sub)
    with cols[2]: kpi_card("Latest Smoke", f"{smoke_latest:.6f}", "raw sensor", smoke_status, smoke_sub)
    with cols[3]: kpi_card("Temperature", f"{temp_latest:.2f}", "°C", temp_status, temp_sub)
    with cols[4]: kpi_card("Humidity", f"{hum_latest:.2f}", "% RH", hum_status, hum_sub)
    with cols[5]: kpi_card("Detected Anomalies", f"{anomaly_count:,}", "records", "status-bad" if anomaly_count else "status-good", f"{100*anomaly_count/len(filtered):.2f}% of visible records")

    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(timeseries(filtered, selected_sensor), use_container_width=True)
    with right:
        sensor_dist = px.histogram(filtered, x=selected_sensor, nbins=40, color="device", marginal="box", template="plotly_dark")
        sensor_dist.update_layout(height=420, title=f"{selected_sensor.upper()} Distribution")
        st.plotly_chart(sensor_dist, use_container_width=True)

    st.subheader("CO Prediction Simulator")
    latest = filtered.sort_values("datetime").iloc[-1]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    prev_co = c1.slider("Previous CO", 0.0, 0.02, float(max(0, latest["co"])), 0.0001, format="%.6f")
    prev_lpg = c2.slider("Previous LPG", 0.0, 0.02, float(latest["lpg"]), 0.0001, format="%.6f")
    prev_smoke = c3.slider("Previous Smoke", 0.0, 0.04, float(latest["smoke"]), 0.0001, format="%.6f")
    temp = c4.slider("Temperature °C", 15.0, 35.0, float(latest["temp"]), 0.1)
    humidity = c5.slider("Humidity % RH", 40.0, 90.0, float(latest["humidity"]), 0.5)
    roll = c6.slider("CO rolling average", 0.0, 0.02, float(latest["co"]), 0.0001, format="%.6f")
    simulator = pd.DataFrame([{
        "co_lag_1": prev_co,
        "co_lag_2": prev_co,
        "co_roll_3": roll,
        "lpg": prev_lpg,
        "smoke": prev_smoke,
        "temp": temp,
        "humidity": humidity,
    }])[RF_FEATURES]
    predicted = float(rf_model.predict(simulator)[0])
    diff = predicted - prev_co
    s1, s2, s3 = st.columns(3)
    s1.metric("Predicted Next CO", f"{predicted:.6f}", "model estimate")
    s2.metric("Current/Previous CO", f"{prev_co:.6f}", "input raw sensor value")
    s3.metric("Estimated Difference", f"{diff:+.6f}", "↗ higher" if diff >= 0 else "↘ lower")
    st.caption("This value is a Random Forest model estimate, not an actual sensor measurement.")

elif page == "Environmental Monitoring":
    st.subheader("Sensor Time-Series Analysis")
    st.plotly_chart(timeseries(filtered, selected_sensor), use_container_width=True)
    st.subheader("Multi-Sensor Comparison")
    compare_cols = st.multiselect("Sensors to normalize", ["co", "lpg", "smoke", "temp", "humidity", "light"], ["co", "lpg", "smoke"])
    if compare_cols:
        norm = filtered[["datetime", "device"] + compare_cols].copy()
        for col in compare_cols:
            mn, mx = norm[col].min(), norm[col].max()
            norm[col] = 0 if mx == mn else (norm[col] - mn) / (mx - mn)
        melted = norm.melt(id_vars=["datetime", "device"], var_name="Sensor", value_name="Normalized 0–1")
        fig = px.line(melted, x="datetime", y="Normalized 0–1", color="Sensor", line_group="device", template="plotly_dark")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Environmental Correlation")
        st.plotly_chart(correlation_heatmap(filtered), use_container_width=True)
    with c2:
        st.subheader("Temperature vs CO")
        scatter = px.scatter(filtered, x="temp", y="co", color="is_anomaly", hover_data=["device", "datetime"], template="plotly_dark", labels={"temp":"Temperature (°C)","co":"CO (raw sensor value)"})
        scatter.update_layout(height=480)
        st.plotly_chart(scatter, use_container_width=True)
    st.subheader("Environmental Distribution")
    dist_cols = st.multiselect("Distribution parameters", ["co","lpg","smoke","temp","humidity"], ["co","lpg","smoke","temp","humidity"])
    if dist_cols:
        for col in dist_cols:
            fig = px.histogram(filtered, x=col, color="device", marginal="box", nbins=45, template="plotly_dark")
            fig.update_layout(height=300, title=f"{col.upper()} distribution")
            st.plotly_chart(fig, use_container_width=True)

elif page == "Anomaly Alert Center":
    anomalies = filtered[filtered["is_anomaly"]]
    total = len(filtered)
    critical_threshold = float(anomalies["anomaly_score"].quantile(0.10)) if not anomalies.empty else 0
    anomaly_pct = 100 * len(anomalies) / total if total else 0
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total anomalies", f"{len(anomalies):,}")
    c2.metric("Anomaly percentage", f"{anomaly_pct:.2f}%")
    c3.metric("Affected devices", anomalies["device"].nunique())
    c4.metric("Demo critical threshold", f"{critical_threshold:.4f}")
    st.caption("Severity labels below are configurable demonstration thresholds, not regulatory pollution classifications.")
    a,b = st.columns(2)
    with a:
        counts = anomalies.groupby("device").size().reset_index(name="Anomalies")
        st.plotly_chart(px.bar(counts, x="device", y="Anomalies", template="plotly_dark"), use_container_width=True)
    with b:
        trend = anomalies.groupby(pd.Grouper(key="datetime", freq="6h")).size().reset_index(name="Anomalies")
        st.plotly_chart(px.area(trend, x="datetime", y="Anomalies", template="plotly_dark"), use_container_width=True)
    st.subheader("Recent anomalous records")
    st.dataframe(anomalies.sort_values("datetime", ascending=False).head(500), use_container_width=True)
    st.download_button("Download anomaly records", anomalies.to_csv(index=False), "anomaly_records.csv", "text/csv")

elif page == "Device Comparison":
    st.subheader("Cross-Device Sensor Comparison")
    c1,c2,c3 = st.columns(3)
    for col, title, container in [( "co","CO readings",c1),("lpg","LPG readings",c2),("smoke","Smoke readings",c3)]:
        with container:
            fig=px.box(filtered,x="device",y=col,color="device",template="plotly_dark",title=title)
            fig.update_layout(showlegend=False,height=380)
            st.plotly_chart(fig,use_container_width=True)
    summary=filtered.groupby("device").agg(
        Records=("co","size"), CO_Mean=("co","mean"), LPG_Mean=("lpg","mean"),
        Smoke_Mean=("smoke","mean"), Temperature_Mean=("temp","mean"),
        Humidity_Mean=("humidity","mean"), Anomaly_Count=("is_anomaly","sum")
    ).reset_index()
    st.subheader("Device Summary")
    st.dataframe(summary.round(6),use_container_width=True)
    activity=filtered.groupby(["datetime","device"]).size().reset_index(name="Records")
    st.plotly_chart(px.line(activity,x="datetime",y="Records",color="device",template="plotly_dark"),use_container_width=True)
    st.download_button("Download device comparison",summary.to_csv(index=False),"device_comparison.csv","text/csv")

elif page == "Data Explorer":
    st.subheader("Cleaned Dataset Explorer")
    search = st.text_input("Search all displayed cells")
    columns = st.multiselect("Sensor columns", [c for c in filtered.columns if c not in ["datetime","device"]], ["co","lpg","smoke","temp","humidity"])
    display_cols = ["device","datetime"] + columns
    display = filtered[display_cols] if columns else filtered
    if search:
        display = display[display.apply(lambda row: row.astype(str).str.contains(search, case=False).any(), axis=1)]
    st.dataframe(display, use_container_width=True, height=420)
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Records",f"{len(df):,}")
    c2.metric("Columns",len(df.columns))
    c3.metric("Devices",df["device"].nunique())
    c4.metric("Missing",int(df.isna().sum().sum()))
    c5.metric("Duplicates",int(df.duplicated().sum()))
    c6.metric("Filtered",f"{len(display):,}")
    st.caption(f"Timestamp range: {df['datetime'].min()} to {df['datetime'].max()}")
    st.subheader("Descriptive Statistics")
    st.dataframe(filtered.select_dtypes("number").describe().T, use_container_width=True)
    st.download_button("Download filtered data",filtered.to_csv(index=False),"filtered_sensor_data.csv","text/csv")

elif page == "Model Performance":
    st.subheader("CO Random Forest Regressor")
    c1,c2,c3 = st.columns(3)
    c1.metric("MAE",f"{rf_metrics['MAE']:.6f}")
    c2.metric("RMSE",f"{rf_metrics['RMSE']:.6f}")
    c3.metric("R² Score",f"{rf_metrics['R2']:.4f}")
    st.caption("Chronological 80/20 train/test split; metrics are from unseen future observations.")
    c1,c2 = st.columns(2)
    with c1:
        actual_pred=rf_evaluation.sort_values("datetime")
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=actual_pred["datetime"],y=actual_pred["co"],name="Actual",mode="lines",line=dict(color="#47d7a3")))
        fig.add_trace(go.Scatter(x=actual_pred["datetime"],y=actual_pred["predicted"],name="Predicted",mode="lines",line=dict(color="#69a8ff")))
        fig.update_layout(template="plotly_dark",height=420,title="Actual vs Predicted CO")
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        residual_fig=px.histogram(rf_evaluation,x="residual",nbins=50,marginal="box",template="plotly_dark")
        residual_fig.update_layout(height=420,title="Residual Distribution")
        st.plotly_chart(residual_fig,use_container_width=True)
    importances=pd.DataFrame({"Feature":RF_FEATURES,"Importance":rf_model.feature_importances_}).sort_values("Importance",ascending=False)
    st.plotly_chart(px.bar(importances,x="Importance",y="Feature",orientation="h",template="plotly_dark"),use_container_width=True)
    st.subheader("Isolation Forest")
    anomaly_count_all=int(anomaly_df["is_anomaly"].sum())
    normal_count_all=len(anomaly_df)-anomaly_count_all
    c1,c2=st.columns(2)
    c1.metric("Detected anomalies",f"{anomaly_count_all:,}")
    c2.metric("Normal observations",f"{normal_count_all:,}")
    pie=px.pie(names=["Normal","Anomalous"],values=[normal_count_all,anomaly_count_all],hole=.55,color_discrete_sequence=["#47d7a3","#ff6b73"],template="plotly_dark")
    pie.update_layout(title="Normal vs Anomalous Percentage")
    st.plotly_chart(pie,use_container_width=True)
    st.plotly_chart(px.histogram(anomaly_df,x="anomaly_score",nbins=60,color="is_anomaly",template="plotly_dark",title="Isolation Forest Anomaly Score Distribution"),use_container_width=True)
    st.caption("Anomaly detection is unsupervised and identifies statistical deviations; it is not supervised pollution classification.")
    st.download_button("Download CO predictions",rf_evaluation.to_csv(index=False),"co_prediction_results.csv","text/csv")
