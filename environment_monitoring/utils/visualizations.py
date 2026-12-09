import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PLOT_TEMPLATE = "plotly_dark"

def timeseries(df: pd.DataFrame, sensor: str) -> go.Figure:
    fig = px.line(df, x="datetime", y=sensor, color="device", labels={"datetime": "Timestamp", sensor: sensor.upper()}, template=PLOT_TEMPLATE)
    fig.update_traces(line_width=1.5)
    anomalies = df[df["is_anomaly"]] if "is_anomaly" in df else pd.DataFrame()
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies["datetime"], y=anomalies[sensor], mode="markers",
            marker=dict(size=7, color="#ff6b73", symbol="circle-open"),
            name="Anomaly", hovertemplate="%{x}<br>Value: %{y}<extra>Anomaly</extra>",
        ))
    fig.update_layout(height=420, margin=dict(l=20,r=20,t=30,b=20), legend_title="")
    return fig

def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cols = ["co", "lpg", "smoke", "temp", "humidity", "light", "motion"]
    corr = df[cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, template=PLOT_TEMPLATE)
    fig.update_layout(height=480, margin=dict(l=20,r=20,t=30,b=20))
    return fig
