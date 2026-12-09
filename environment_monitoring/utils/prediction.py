from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["co_lag_1", "co_lag_2", "co_roll_3", "lpg", "smoke", "temp", "humidity"]

def load_or_train_rf(df: pd.DataFrame, model_dir: Path) -> tuple[object, dict, pd.DataFrame]:
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "rf_regressor.joblib"
    model = None
    if model_path.exists():
        try:
            candidate = joblib.load(model_path)
            if getattr(candidate, "n_features_in_", 0) == len(FEATURES):
                model = candidate
        except Exception:
            model = None

    training = df.dropna(subset=FEATURES + ["co"]).copy()
    training = training.sort_values("datetime").reset_index(drop=True)
    split_index = int(len(training) * 0.80)
    train = training.iloc[:split_index]
    test = training.iloc[split_index:]

    if model is None:
        model = RandomForestRegressor(
            n_estimators=180,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(train[FEATURES], train["co"])
        joblib.dump(model, model_path)

    predictions = model.predict(test[FEATURES])
    metrics = {
        "MAE": mean_absolute_error(test["co"], predictions),
        "RMSE": mean_squared_error(test["co"], predictions) ** 0.5,
        "R2": r2_score(test["co"], predictions),
    }
    evaluation = test[["device", "datetime", "co"]].copy()
    evaluation["predicted"] = predictions
    evaluation["residual"] = evaluation["co"] - evaluation["predicted"]
    return model, metrics, evaluation

