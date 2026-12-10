from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
PROCESSED.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def find_file(prefix):
    matches = list(RAW.glob(prefix + "*.csv"))
    if not matches:
        raise FileNotFoundError(f"Required original dataset not found: {prefix}*.csv in {RAW}")
    return matches[0]


def load_nhs_beds():
    available = pd.read_csv(find_file("KH03-Available-Overnight-only"))
    occupied = pd.read_csv(find_file("KH03-Occupied-Overnight-only"))
    available["date"] = pd.to_datetime(available["Effective_Snapshot_Date"], errors="coerce", format="mixed", dayfirst=True)
    occupied["date"] = pd.to_datetime(occupied["Effective_Snapshot_Date"], errors="coerce", format="mixed", dayfirst=True)
    available["Number_Of_Beds"] = pd.to_numeric(available["Number_Of_Beds"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    occupied["Number_Of_Beds"] = pd.to_numeric(occupied["Number_Of_Beds"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    a = available.dropna(subset=["date"]).groupby("date", as_index=False)["Number_Of_Beds"].sum().rename(columns={"Number_Of_Beds": "available_beds"})
    o = occupied.dropna(subset=["date"]).groupby("date", as_index=False)["Number_Of_Beds"].sum().rename(columns={"Number_Of_Beds": "occupied_beds"})
    df = a.merge(o, on="date", how="inner").sort_values("date")
    df["occupancy_rate"] = np.where(df["available_beds"] > 0, df["occupied_beds"] / df["available_beds"], np.nan)
    return df.dropna(subset=["occupied_beds"]).reset_index(drop=True)


def load_hospital_beds():
    available = pd.read_csv(find_file("KH03-Available-Overnight-only"))
    occupied = pd.read_csv(find_file("KH03-Occupied-Overnight-only"))
    for d in (available, occupied):
        d["date"] = pd.to_datetime(d["Effective_Snapshot_Date"], errors="coerce", format="mixed", dayfirst=True)
        d["Number_Of_Beds"] = pd.to_numeric(d["Number_Of_Beds"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    a = available.dropna(subset=["date", "Organisation_Code"]).groupby(["Organisation_Code", "date"], as_index=False)["Number_Of_Beds"].sum().rename(columns={"Number_Of_Beds": "available_beds"})
    o = occupied.dropna(subset=["date", "Organisation_Code"]).groupby(["Organisation_Code", "date"], as_index=False)["Number_Of_Beds"].sum().rename(columns={"Number_Of_Beds": "occupied_beds"})
    df = a.merge(o, on=["Organisation_Code", "date"], how="inner").sort_values(["Organisation_Code", "date"])
    df["occupancy_rate"] = np.where(df["available_beds"] > 0, df["occupied_beds"] / df["available_beds"], np.nan)
    return df.dropna(subset=["occupancy_rate"]).reset_index(drop=True)


def load_multispecialty():
    f = find_file("KH03-Occupied-by-Spec-Overnight-only")
    d = pd.read_csv(f)
    d["date"] = pd.to_datetime(d["Effective_Snapshot_Date"], errors="coerce", format="mixed", dayfirst=True)
    d["Number_Of_Beds"] = pd.to_numeric(d["Number_Of_Beds"].astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0)
    d["Specialty"] = d["Specialty"].astype(str).str.replace(r"\.0$", "", regex=True)
    # General & Acute consultant main specialty codes are in the 100-499 range.
    # This is based on the NHS KH03 specialty coding documentation.
    d["specialty_num"] = pd.to_numeric(d["Specialty"], errors="coerce")
    ga = d[d["specialty_num"].between(100, 499, inclusive="both")].copy()
    latest = ga["date"].max()
    x = ga[ga["date"].eq(latest)]
    active = x[x["Number_Of_Beds"] > 0].groupby("Organisation_Code").agg(
        active_specialties=("Specialty", "nunique"),
        specialty_bed_days=("Number_Of_Beds", "sum"),
    ).reset_index()
    active["is_multispecialty"] = active["active_specialties"] >= 5
    return active, latest


def make_icu_lag_features(df, lags=(1, 2, 7)):
    out = df.copy().sort_values(["state", "date"]).reset_index(drop=True)
    grouped = out.groupby("state", sort=False)["icu_occupied"]
    for lag in lags:
        out[f"lag_{lag}"] = grouped.shift(lag)
    out["rolling_7"] = grouped.shift(1).transform(lambda s: s.rolling(7).mean())
    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["state_code"] = out["state"].astype("category").cat.codes
    return out.dropna().reset_index(drop=True)


def make_lag_features(df, value_col, lags=(1, 2, 7)):
    out = df.copy().sort_values("date").reset_index(drop=True)
    for lag in lags:
        out[f"lag_{lag}"] = out[value_col].shift(lag)
    out["rolling_7"] = out[value_col].shift(1).rolling(7).mean()
    out["day_of_week"] = out["date"].dt.dayofweek
    return out.dropna().reset_index(drop=True)


def make_hospital_lag_features(df):
    out = df.copy().sort_values(["Organisation_Code", "date"]).reset_index(drop=True)
    g = out.groupby("Organisation_Code", sort=False)["occupancy_rate"]
    for lag in (1, 2, 4):
        out[f"lag_{lag}"] = g.shift(lag)
    out["rolling_4"] = g.shift(1).transform(lambda s: s.rolling(4).mean())
    out["quarter"] = out["date"].dt.quarter
    out["org_code"] = out["Organisation_Code"].astype(str)
    return out.dropna().reset_index(drop=True)


def train_one(df, target, feature_cols, name, min_rows=20, split_by_time=False):
    if len(df) < min_rows:
        raise RuntimeError(f"Not enough original observations for {name}: {len(df)} rows")
    if split_by_time and "date" in df.columns:
        unique_dates = sorted(df["date"].unique())
        split_date = unique_dates[max(1, int(len(unique_dates) * 0.8) - 1)]
        train_mask = df["date"] <= split_date
        test_mask = ~train_mask
        if test_mask.sum() == 0:
            split = int(len(df) * 0.8)
            train_mask = np.arange(len(df)) < split
            test_mask = ~train_mask
    else:
        split = int(len(df) * 0.8)
        split = min(max(split, 1), len(df) - 1)
        train_mask = np.arange(len(df)) < split
        test_mask = ~train_mask

    x_train, x_test = df.loc[train_mask, feature_cols], df.loc[test_mask, feature_cols]
    y_train, y_test = df.loc[train_mask, target], df.loc[test_mask, target]
    model = RandomForestRegressor(n_estimators=250, random_state=7, n_jobs=-1)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    joblib.dump(model, MODEL_DIR / f"{name}.joblib")
    return {"MAE": float(mae), "RMSE": float(rmse), "training_rows": int(len(x_train)), "evaluation_rows": int(len(x_test)), "data_source": "original public datasets only"}


def train_hospital_model(hospital_df):
    feat = make_hospital_lag_features(hospital_df)
    if feat.empty:
        raise RuntimeError("Not enough hospital-level observations to train hospital occupancy model")
    codes = sorted(feat["Organisation_Code"].astype(str).unique())
    code_map = {code: i for i, code in enumerate(codes)}
    feat["org_code_id"] = feat["Organisation_Code"].map(code_map).astype(float)
    feature_cols = ["lag_1", "lag_2", "lag_4", "rolling_4", "available_beds", "quarter", "org_code_id"]
    metrics = train_one(feat, "occupancy_rate", feature_cols, "hospital_occupancy", min_rows=100, split_by_time=True)
    feat.to_csv(PROCESSED / "hospital_occupancy_training.csv", index=False)
    (PROCESSED / "hospital_org_codes.json").write_text(json.dumps(code_map, indent=2))
    metrics["target"] = "hospital occupancy rate (0-1)"
    metrics["eligible_hospitals"] = int(hospital_df["Organisation_Code"].nunique())
    return metrics


def load_icu():
    f = RAW / "hhs_estimated_icu_beds.csv"
    if not f.exists():
        raise FileNotFoundError(f"Required original dataset not found: {f}")
    d = pd.read_csv(f)
    d["date"] = pd.to_datetime(d["collection_date"], errors="coerce")
    d["icu_occupied"] = pd.to_numeric(d["Staffed Adult ICU Beds Occupied Estimated"], errors="coerce")
    d = d.dropna(subset=["date", "icu_occupied", "state"]).copy()
    return d.sort_values(["state", "date"])[["state", "date", "icu_occupied"]]


def main():
    print("=" * 72)
    print("REAL-DATA ML PIPELINE - NO DEMO/SYNTHETIC DATA")
    print("=" * 72)

    nhs = load_nhs_beds()
    nhs_features = make_lag_features(nhs, "occupancy_rate")
    nhs_features.to_csv(PROCESSED / "nhs_bed_training.csv", index=False)
    bed_features = ["lag_1", "lag_2", "lag_7", "rolling_7", "available_beds", "day_of_week"]
    bed_metrics = train_one(nhs_features, "occupancy_rate", bed_features, "bed_occupancy")
    bed_metrics["target"] = "occupancy_rate (0-1)"

    hospital = load_hospital_beds()
    eligible, latest = load_multispecialty()
    eligible_codes = set(eligible.loc[eligible["is_multispecialty"], "Organisation_Code"].astype(str))
    hospital_model_df = hospital[hospital["Organisation_Code"].astype(str).isin(eligible_codes)].copy()
    hospital_metrics = train_hospital_model(hospital_model_df)
    hospital_metrics["latest_snapshot"] = latest.strftime("%Y-%m-%d")
    hospital_metrics["multispecialty_definition"] = "At least 5 active General & Acute consultant main specialties in the latest supplied KH03 snapshot"

    icu = load_icu()
    icu_features = make_icu_lag_features(icu)
    icu_features.to_csv(PROCESSED / "hhs_icu_training.csv", index=False)
    icu_feature_cols = ["lag_1", "lag_2", "lag_7", "rolling_7", "day_of_week", "month", "state_code"]
    icu_metrics = train_one(icu_features, "icu_occupied", icu_feature_cols, "icu_demand", min_rows=100)

    metrics = {
        "bed_occupancy": bed_metrics,
        "hospital_occupancy": hospital_metrics,
        "icu_demand": icu_metrics,
        "medicine_demand": {"status": "not trained", "reason": "No original medicine-demand dataset supplied"},
        "staff_requirement": {"status": "not trained", "reason": "No original staff-requirement dataset supplied"},
        "lab_workload": {"status": "not trained", "reason": "No original laboratory-workload dataset supplied"},
    }
    (PROCESSED / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"NHS daily observations used: {len(nhs)}")
    print(f"Hospital-level observations used: {len(hospital_model_df)}")
    print(f"Eligible multispecialty organisations: {len(eligible_codes)}")
    print(f"HHS ICU daily observations used: {len(icu)}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
