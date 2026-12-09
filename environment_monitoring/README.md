# Environmental Intelligence Dashboard

A Streamlit IoT environmental monitoring and analytics dashboard for the provided
25,000-record `cleaned_iot_telemetry_25k.csv` dataset.

## Features

- Dark, responsive environmental monitoring interface
- Device and date/time filtering
- CO, LPG, smoke, temperature, humidity, light, and motion analytics
- Isolation Forest anomaly detection
- Chronological CO prediction with a Random Forest Regressor
- Interactive CO prediction simulator
- Historical data replay
- Alert center, device comparison, data explorer, and model performance pages
- CSV downloads for filtered data, anomalies, predictions, and device summaries

## Dataset

The included CSV has 25,000 records and 9 columns:
`device`, `datetime`, `co`, `humidity`, `light`, `lpg`, `motion`, `smoke`, `temp`.
It has no missing values or duplicate records and covers 2020-07-12 through 2020-07-20.

Raw CO, LPG, and smoke values are reported as sensor values. The dataset does not
provide calibration information for converting them to ppm or other regulatory units.

## Install

Run in VS Code from this directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Run

```powershell
streamlit run app.py
```

Open `http://localhost:8502` when the app is started with the configured port.

## Dashboard links

Verified dashboard links are stored in [links/](links/), including Windows
`.url` shortcuts for the local, local-network, and external addresses.

## Machine learning

**Isolation Forest** uses standardized CO, LPG, smoke, temperature, humidity, light,
and motion features. It is trained once and saved as `models/isolation_forest.joblib`
with `models/scaler.joblib`. `-1` indicates an anomaly; `1` indicates normal. Results
are statistical deviations, not confirmed pollution emergencies.

**Random Forest** predicts the next CO sensor reading using device-specific lag and
rolling features: CO lag 1, CO lag 2, CO rolling mean (3 readings), LPG, smoke,
temperature, and humidity. Training uses an 80/20 chronological split. Reported MAE,
RMSE, and R² come from the held-out future observations. The model is saved as
`models/rf_regressor.joblib`.

Generated model files and Python caches are excluded from Git. The application
trains and saves compatible models automatically when they are absent.

## Replay and limitations

Historical Replay advances through actual CSV records; it does not connect to physical
IoT hardware or MQTT. It is designed so a live MQTT ingestion layer can replace the
historical source later.
