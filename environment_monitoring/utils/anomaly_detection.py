from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURES = ["co", "lpg", "smoke", "temp", "humidity", "light", "motion"]

def load_or_train_isolation_forest(
    df: pd.DataFrame,
    model_dir: Path,
) -> tuple[object, StandardScaler, pd.DataFrame]:
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "isolation_forest.joblib"
    scaler_path = model_dir / "scaler.joblib"

    compatible = False
    model = scaler = None
    if model_path.exists() and scaler_path.exists():
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            compatible = getattr(model, "n_features_in_", 0) == len(FEATURES)
        except Exception:
            compatible = False

    if not compatible:
        scaler = StandardScaler()
        model = IsolationForest(
            n_estimators=250,
            contamination="auto",
            random_state=42,
            n_jobs=-1,
        )
        scaled = scaler.fit_transform(df[FEATURES])
        model.fit(scaled)
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)

    scaled = scaler.transform(df[FEATURES])
    result = df.copy()
    result["anomaly"] = model.predict(scaled)
    result["anomaly_score"] = model.decision_function(scaled)
    result["is_anomaly"] = result["anomaly"] == -1
    return model, scaler, result

