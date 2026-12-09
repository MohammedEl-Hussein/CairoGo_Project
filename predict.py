
import argparse
import os
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "final_model.joblib")
LOOKUPS_PATH = os.path.join(HERE, "lookups.joblib")

RAW_REQUIRED = [
    "trip_id", "customer_id", "driver_id", "request_ts",
    "pickup_zone", "dropoff_zone", "distance_km", "surge_multiplier",
    "est_fare", "eta_estimate_min", "weather", "payment_method", "service_level",
]


def prepare_features(raw_df: pd.DataFrame, lookups: dict) -> pd.DataFrame:
    df = raw_df.copy()

    for col in RAW_REQUIRED:
        if col not in df.columns:
            df[col] = np.nan

    df["request_ts"] = pd.to_datetime(df["request_ts"], errors="coerce")

    legacy_to_zone = lookups["legacy_to_zone"]
    for col in ("pickup_zone", "dropoff_zone"):
        df[col] = df[col].astype("object").replace(legacy_to_zone)

    df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    df["est_fare"] = pd.to_numeric(df["est_fare"], errors="coerce")
    shift_day = pd.Timestamp(lookups["shift_day"])
    mile_per_km = float(lookups["mile_per_km"])
    late = df["request_ts"].notna() & (df["request_ts"] >= shift_day)
    df.loc[late, "distance_km"] = df.loc[late, "distance_km"] / mile_per_km

    z_type = lookups["zone_type"]
    z_metro = lookups["zone_has_metro"]
    df["pickup_zone_type"] = df["pickup_zone"].map(z_type)
    df["dropoff_zone_type"] = df["dropoff_zone"].map(z_type)
    df["pickup_has_metro"] = df["pickup_zone"].map(z_metro)
    df["dropoff_has_metro"] = df["dropoff_zone"].map(z_metro)

    drv_id = pd.to_numeric(df["driver_id"], errors="coerce")
    drv = lookups["drivers"]
    df["rating_avg"] = drv_id.map(drv["rating_avg"])
    df["experience_months"] = drv_id.map(drv["experience_months"])
    df["vehicle_type"] = drv_id.map(drv["vehicle_type"])
    drv_join = pd.to_datetime(drv_id.map(drv["join_date"]), errors="coerce")
    df["driver_age_days"] = (df["request_ts"] - drv_join).dt.days
    drv_home = drv_id.map(drv["home_zone"])

    cust_id = pd.to_numeric(df["customer_id"], errors="coerce")
    cust = lookups["customers"]
    df["channel"] = cust_id.map(cust["channel"])
    df["loyalty_tier"] = cust_id.map(cust["loyalty_tier"])
    cust_signup = pd.to_datetime(cust_id.map(cust["signup_date"]), errors="coerce")
    df["cust_tenure_days"] = (df["request_ts"] - cust_signup).dt.days
    cust_home = cust_id.map(cust["home_zone"])
    df["same_home_zone"] = (drv_home == cust_home).astype(str)

    df["fare_per_km"] = df["est_fare"] / df["distance_km"].clip(lower=0.1)
    df["hour"] = df["request_ts"].dt.hour
    df["dow"] = df["request_ts"].dt.dayofweek

    num_cols = lookups["num_features"]
    cat_cols = lookups["cat_features"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in cat_cols:
        df[col] = df[col].astype("object")

    return df[num_cols + cat_cols]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score CairoGo ride requests with p_fail.")
    parser.add_argument("--input", required=True, help="Path to input CSV (holdout_inputs schema).")
    parser.add_argument("--output", required=True, help="Path to output CSV (trip_id,p_fail).")
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    if len(raw) == 0:
        pd.DataFrame(columns=["trip_id", "p_fail"]).to_csv(args.output, index=False)
        return

    model = joblib.load(MODEL_PATH)
    lookups = joblib.load(LOOKUPS_PATH)

    X = prepare_features(raw, lookups)
    probs = model.predict_proba(X)[:, 1]
    probs = np.where(np.isfinite(probs), probs, float(lookups.get("fallback_rate", 0.17)))
    probs = np.clip(probs, 0.0, 1.0)

    out = pd.DataFrame({"trip_id": raw["trip_id"].values, "p_fail": probs})
    out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
