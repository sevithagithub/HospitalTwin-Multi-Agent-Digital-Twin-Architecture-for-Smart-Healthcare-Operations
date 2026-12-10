from pathlib import Path
import sys
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


def available_models():
    if not MODEL_DIR.exists():
        return {}
    loaded = {}
    for p in MODEL_DIR.glob("*.joblib"):
        try:
            loaded[p.stem] = joblib.load(p)
        except Exception:
            continue
    return loaded


def train_models():
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from ml.pipeline import main as pipeline_main
    return pipeline_main()


def predict_current(twin):
    models = available_models()
    if not models:
        return {"status": "no_models", "message": "Run python ml\\pipeline.py after placing the original datasets in data\\raw."}
    results = {}
    if "bed_occupancy" in models and twin.get("beds", {}).get("available"):
        rate = twin["beds"]["value"] / max(twin["beds"]["capacity"], 1)
        x = pd.DataFrame([{
            "lag_1": rate, "lag_2": rate, "lag_7": rate, "rolling_7": rate,
            "available_beds": twin["beds"]["capacity"], "day_of_week": pd.Timestamp.today().dayofweek
        }])
        results["bed_occupancy"] = round(max(0.0, min(1.0, float(models["bed_occupancy"].predict(x)[0]))), 4)
    if "icu_demand" in models and twin.get("icu", {}).get("available"):
        v = float(twin["icu"]["value"])
        x = pd.DataFrame([{
            "lag_1": v, "lag_2": v, "lag_7": v, "rolling_7": v,
            "day_of_week": pd.Timestamp.today().dayofweek, "month": pd.Timestamp.today().month, "state_code": 0
        }])
        results["icu_demand"] = round(max(0.0, float(models["icu_demand"].predict(x)[0])), 2)
    results["models"] = sorted(results.keys())
    return results
