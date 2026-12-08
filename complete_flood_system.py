from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ==============================================================================
# 1. REGIONAL THRESHOLDS (GUWAHATI - BRAHMAPUTRA BASIN & IMD STANDARDS)
# ==============================================================================
@dataclass
class AssamFloodThresholds:
    basin_name: str = "Brahmaputra Basin (Guwahati Station)"
    warning_level_m: float = 48.68    # CWC Yellow Alert Mark
    danger_level_m: float = 49.68     # CWC Orange Alert (Danger Mark)
    highest_flood_m: float = 51.46    # CWC Red Alert (Highest Flood Level)
    heavy_rain_mm: float = 64.5       # IMD Heavy Rainfall (24h)
    very_heavy_rain_mm: float = 115.6 # IMD Very Heavy Rainfall (24h)
    extreme_rain_mm: float = 204.5    # IMD Extremely Heavy Rainfall (24h)


# ==============================================================================
# 2. EMBEDDED RAINFALL & RIVER GAUGE DATASET (ASSAM MONSOON BENCHMARKS)
# ==============================================================================
def load_assam_rainfall_data() -> pd.DataFrame:
    """Returns sample monsoon telemetry modeled on Guwahati & upstream stations."""
    data = [
        {"Date": "2026-05-20", "Station": "Guwahati", "Local_Rain_mm": 14.2,  "Upstream_Rain_mm": 22.0,  "River_Level_m": 45.80, "Soil_Moisture_Pct": 42.0},
        {"Date": "2026-06-12", "Station": "Guwahati", "Local_Rain_mm": 68.5,  "Upstream_Rain_mm": 85.0,  "River_Level_m": 48.75, "Soil_Moisture_Pct": 74.0},
        {"Date": "2026-06-28", "Station": "Guwahati", "Local_Rain_mm": 124.0, "Upstream_Rain_mm": 155.0, "River_Level_m": 49.82, "Soil_Moisture_Pct": 86.0},
        {"Date": "2026-07-14", "Station": "Guwahati", "Local_Rain_mm": 212.4, "Upstream_Rain_mm": 245.0, "River_Level_m": 51.52, "Soil_Moisture_Pct": 95.0},
        {"Date": "2026-08-05", "Station": "Guwahati", "Local_Rain_mm": 45.0,  "Upstream_Rain_mm": 60.0,  "River_Level_m": 48.10, "Soil_Moisture_Pct": 68.0},
    ]
    return pd.DataFrame(data)


# ==============================================================================
# 3. MACHINE LEARNING MODEL (RANDOM FOREST FLOOD RISK CLASSIFIER)
# ==============================================================================
def train_ml_predictor() -> tuple[RandomForestClassifier, float]:
    rng = np.random.default_rng(seed=42)
    samples = 600

    local_rain = rng.uniform(0, 260, samples)
    upstream_rain = rng.uniform(0, 300, samples)
    river_level = rng.uniform(44.0, 52.2, samples)
    soil_moisture = rng.uniform(25.0, 98.0, samples)

    # Label 1 = High Flood Risk (Danger level crossed or extreme combined runoff)
    high_risk = (
        (river_level >= 49.68) |
        ((river_level >= 48.68) & (local_rain + upstream_rain >= 170)) |
        ((local_rain >= 150) & (soil_moisture >= 82))
    ).astype(int)

    X = pd.DataFrame({
        "Local_Rain_mm": local_rain,
        "Upstream_Rain_mm": upstream_rain,
        "River_Level_m": river_level,
        "Soil_Moisture_Pct": soil_moisture
    })
    y = high_risk

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test)) * 100
    return model, accuracy


# ==============================================================================
# 4. FLOOD ALERT & CLASSIFICATION ENGINE
# ==============================================================================
def classify_imd_rainfall(rain_mm: float) -> str:
    if rain_mm == 0:
        return "Dry"
    elif rain_mm < 15.6:
        return "Light Rain"
    elif rain_mm < 64.5:
        return "Moderate Rain"
    elif rain_mm < 115.6:
        return "Heavy Rain"
    elif rain_mm < 204.5:
        return "Very Heavy Rain"
    return "Extremely Heavy Rain"


def generate_alert(row: pd.Series, thresh: AssamFloodThresholds) -> tuple[str, str]:
    level = row["River_Level_m"]
    rain = row["Local_Rain_mm"]

    if level >= thresh.highest_flood_m:
        return (
            "RED ALERT (EXTREME)",
            "Immediate evacuation of low-lying wards; deploy NDRF/SDRF rescue boats; open all relief camps."
        )
    elif level >= thresh.danger_level_m or rain >= thresh.extreme_rain_mm:
        return (
            "ORANGE ALERT (DANGER)",
            "Suspend ferry services; issue CAP-SMS warnings; mobilize district rescue teams & medical units."
        )
    elif level >= thresh.warning_level_m or rain >= thresh.heavy_rain_mm:
        return (
            "YELLOW ALERT (WATCH)",
            "Activate 24/7 control room; run urban dewatering pumps; monitor hourly river gauge rise."
        )
    return (
        "GREEN (NORMAL)",
        "Routine 6-hour telemetry logging and embankment inspection."
    )


# ==============================================================================
# 5. FLOOD MANAGEMENT PLAN GENERATOR
# ==============================================================================
def save_flood_management_plan(thresh: AssamFloodThresholds, accuracy: float, alert_df: pd.DataFrame) -> None:
    high_risk_days = alert_df[alert_df["Alert_Status"].str.contains("ORANGE|RED")].shape[0]

    plan_text = f"""================================================================================
INTEGRATED FLOOD MANAGEMENT & EARLY WARNING PLAN
Target Region : {thresh.basin_name}
Tech Stack    : Python 3.12.10, Pandas, NumPy, Scikit-Learn (Random Forest)
ML Accuracy   : {accuracy:.1f}% Validation Score
================================================================================

1. HYDROLOGICAL & METEOROLOGICAL THRESHOLDS
   - Warning Level (Yellow Alert) : {thresh.warning_level_m} m
   - Danger Level (Orange Alert)  : {thresh.danger_level_m} m
   - Highest Flood (Red Alert)    : {thresh.highest_flood_m} m
   - IMD Heavy Rainfall Benchmark : >= {thresh.heavy_rain_mm} mm / 24 hrs

2. PHASE I: PRE-MONSOON PREPAREDNESS & MITIGATION
   - Hazard Zonation: Map flood-prone wards using historical inundation and DEM data.
   - Drainage & Embankments: Desilt urban storm drains and reinforce weak river embankments.
   - Sensor Calibration: Test automated rain gauges, ultrasonic water sensors, and pumps.

3. PHASE II: REAL-TIME MONITORING & ML EARLY WARNING
   - Data Fusion: Combine local rainfall, upstream catchment rain, soil moisture, and river gauge levels.
   - Predictive Analytics: Random Forest classifier estimates 24-hour severe flood probability.
   - Automated Alerts: Trigger color-coded warnings (Green -> Yellow -> Orange -> Red).

4. PHASE III: EMERGENCY RESPONSE (DURING FLOOD)
   - Search & Rescue: Deploy SDRF/NDRF boat teams to marooned zones based on Red/Orange alerts.
   - Relief Shelters: Activate high-ground relief camps with drinking water, rations, and medical aid.
   - Traffic & Ferry Control: Halt river transport and divert traffic from waterlogged corridors.

5. PHASE IV: POST-FLOOD RECOVERY & MODEL RETRAINING
   - Damage Audit: Assess infrastructure, housing, and agricultural losses.
   - Continuous Learning: Append new monsoon CSV logs into the ML training dataset.

6. CURRENT DATASET SUMMARY
   - Total Days Analyzed      : {len(alert_df)}
   - Severe Alert Days Found  : {high_risk_days} (Orange/Red)
   - Detailed Logs Exported   : flood_alerts_report.csv
================================================================================
"""
    with open("flood_management_plan.txt", "w", encoding="utf-8") as file:
        file.write(plan_text)

    print(plan_text)


# ==============================================================================
# 6. MAIN EXECUTION
# ==============================================================================
def main() -> None:
    thresholds = AssamFloodThresholds()
    df = load_assam_rainfall_data()
    model, accuracy = train_ml_predictor()

    # Predict ML flood probability
    features = df[["Local_Rain_mm", "Upstream_Rain_mm", "River_Level_m", "Soil_Moisture_Pct"]]
    df["ML_Flood_Risk_Pct"] = (model.predict_proba(features)[:, 1] * 100).round(1)

    # Apply IMD rainfall categories and CWC alert rules
    df["Rain_Category"] = df["Local_Rain_mm"].apply(classify_imd_rainfall)
    alerts = df.apply(lambda row: generate_alert(row, thresholds), axis=1)
    df["Alert_Status"] = [a[0] for a in alerts]
    df["Action_Plan"] = [a[1] for a in alerts]

    # Save CSV report and Flood Management Plan document
    df.to_csv("flood_alerts_report.csv", index=False)
    save_flood_management_plan(thresholds, accuracy, df)

    print("\n--- LIVE TELEMETRY & ALERT OUTPUT ---")
    print(df[["Date", "Local_Rain_mm", "River_Level_m", "ML_Flood_Risk_Pct", "Alert_Status"]].to_string(index=False))
    print("\n[SUCCESS] Files generated in your folder:")
    print("  1. flood_alerts_report.csv")
    print("  2. flood_management_plan.txt")


if __name__ == "__main__":
    main()
