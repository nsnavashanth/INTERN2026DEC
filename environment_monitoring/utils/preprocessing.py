import pandas as pd

def add_co_prediction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values(["device", "datetime"])
    for lag in (1, 2):
        out[f"co_lag_{lag}"] = out.groupby("device", sort=False)["co"].shift(lag)
    out["co_roll_3"] = (
        out.groupby("device", sort=False)["co"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=3).mean())
    )
    return out

def filter_dataframe(
    df: pd.DataFrame,
    devices: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    return df[
        df["device"].isin(devices)
        & (df["datetime"] >= start)
        & (df["datetime"] <= end)
    ].copy()

