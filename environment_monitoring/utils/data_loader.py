from pathlib import Path
import pandas as pd
import streamlit as st

REQUIRED_COLUMNS = {
    "device", "datetime", "co", "humidity", "light",
    "lpg", "motion", "smoke", "temp",
}

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df["datetime"] = pd.to_datetime(df["datetime"], errors="raise")
    df = df.sort_values(["device", "datetime"]).reset_index(drop=True)
    numeric = ["co", "humidity", "light", "lpg", "motion", "smoke", "temp"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    if df[numeric].isna().any().any():
        raise ValueError("Required sensor columns contain invalid numeric values")
    return df

