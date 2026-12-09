"""Member 2 helpers: temporary cleaning, features, split, metrics.
Swap load/clean/time_split/recall_at_15 for M1's cairogo_utils.py when it is ready."""
import math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

SHIFT_DAY = pd.Timestamp("2026-08-25")   # distance_km switched km -> miles on/after this day (verify with M1's audit)
MILE_PER_KM = 0.621371
LEAK = ["actual_trip_time_min", "cancel_reason", "driver_arrival_min", "trip_rating"]
TARGET = "request_failed"

NUM = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "fare_per_km",
       "hour", "dow", "rating_avg", "experience_months", "driver_age_days",
       "cust_tenure_days", "pickup_has_metro", "dropoff_has_metro"]
CAT = ["pickup_zone_type", "dropoff_zone_type", "weather", "payment_method", "service_level",
       "vehicle_type", "channel", "loyalty_tier", "same_home_zone"]
FEATURES = NUM + CAT


def load(d):
    r = lambda f: pd.read_csv(f"{d}/{f}.csv")
    ts = ["request_ts"]
    return dict(trips=pd.read_csv(f"{d}/trips.csv", parse_dates=ts),
                recent=pd.read_csv(f"{d}/recent_labelled.csv", parse_dates=ts),
                holdout=pd.read_csv(f"{d}/holdout_inputs.csv", parse_dates=ts),
                customers=pd.read_csv(f"{d}/customers.csv", parse_dates=["signup_date"]),
                drivers=pd.read_csv(f"{d}/drivers.csv", parse_dates=["join_date"]),
                zones=r("zones"))


def clean(df, customers, drivers, zones):
    """Raw requests -> model features. Uses request-time columns only."""
    df = df.copy()
    df["request_ts"] = pd.to_datetime(df["request_ts"])
    # 1) zone-name fix via legacy_name
    legacy = dict(zip(zones.legacy_name, zones.zone_name))
    for c in ("pickup_zone", "dropoff_zone"):
        df[c] = df[c].replace(legacy)
    # 2) unit fix (miles -> km)
    late = df["request_ts"] >= SHIFT_DAY
    df.loc[late, "distance_km"] = df.loc[late, "distance_km"] / MILE_PER_KM
    # 3) lookups (left joins: unknown ids -> NaN, handled by imputers)
    z = zones.set_index("zone_name")
    df["pickup_zone_type"] = df.pickup_zone.map(z.zone_type)
    df["dropoff_zone_type"] = df.dropoff_zone.map(z.zone_type)
    df["pickup_has_metro"] = df.pickup_zone.map(z.has_metro)
    df["dropoff_has_metro"] = df.dropoff_zone.map(z.has_metro)
    d = drivers.drop_duplicates("driver_id").set_index("driver_id")
    df["rating_avg"] = df.driver_id.map(d.rating_avg)
    df["experience_months"] = df.driver_id.map(d.experience_months)
    df["vehicle_type"] = df.driver_id.map(d.vehicle_type)
    df["driver_age_days"] = (df.request_ts - df.driver_id.map(d.join_date)).dt.days
    drv_home = df.driver_id.map(d.home_zone)
    c = customers.drop_duplicates("customer_id").set_index("customer_id")
    df["channel"] = df.customer_id.map(c.channel)
    df["loyalty_tier"] = df.customer_id.map(c.loyalty_tier)
    df["cust_tenure_days"] = (df.request_ts - df.customer_id.map(c.signup_date)).dt.days
    df["same_home_zone"] = (drv_home == df.customer_id.map(c.home_zone)).astype(str)
    # 4) simple derived features
    df["fare_per_km"] = df.est_fare / df.distance_km.clip(lower=0.1)
    df["hour"] = df.request_ts.dt.hour
    df["dow"] = df.request_ts.dt.dayofweek
    for col in NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CAT:
        df[col] = df[col].astype("object")
    return df


def time_split(df, frac=0.8):
    df = df.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    n = int(len(df) * frac)
    return df.iloc[:n].copy(), df.iloc[n:].copy()


def recall_at_15(y, p, trip_id):
    y, p, t = np.asarray(y), np.asarray(p), np.asarray(trip_id)
    order = np.lexsort((t, -p))           # p desc, trip_id asc
    top = order[: int(math.floor(0.15 * len(y)))]
    return float(y[top].sum() / y.sum())


def cost(y, p, thr=0.2):
    y = np.asarray(y); pred = np.asarray(p) >= thr
    fn = ((y == 1) & ~pred).sum(); fp = ((y == 0) & pred).sum()
    return float((4 * fn + fp) / len(y))


def metrics(y, p, tid, full=True):
    m = dict(auc=float(roc_auc_score(y, p)), recall_at_15=recall_at_15(y, p, tid))
    if full:
        m.update(brier=float(brier_score_loss(y, p)), cost=cost(y, p))
    return m


def make_pre(scale=True):
    num = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num.append(("sc", StandardScaler()))
    cat = [("imp", SimpleImputer(strategy="constant", fill_value="missing")),
           ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num), NUM), ("cat", Pipeline(cat), CAT)])


def pipe(model, scale=True):
    return Pipeline([("pre", make_pre(scale)), ("m", model)])
