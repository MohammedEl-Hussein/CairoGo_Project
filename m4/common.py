"""M4 shared helpers (Tasks 4 and 5).

Everything here is small and self-contained so it works BEFORE M1 publishes the team's
cairogo_utils.py / features.py. When M1's versions exist, you may swap the marked functions;
the rest of the code does not change.
"""
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---- request-time columns only (data_dictionary.md: recorded_at == at_request) -------------
NUM = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "hour"]
CAT = ["weather", "payment_method", "service_level", "zone_type"]


def load_pack(pack_dir):
    """Read trips.csv and zones.csv from the pack folder (never committed to git)."""
    trips = pd.read_csv(os.path.join(pack_dir, "trips.csv"), parse_dates=["request_ts"])
    zones = pd.read_csv(os.path.join(pack_dir, "zones.csv"))
    return trips, zones


def fix_zones(df, zones):
    """Old zone names (legacy_name) -> current zone_name. SWAP for M1's version if different."""
    zmap = {**dict(zip(zones.legacy_name, zones.zone_name)),
            **dict(zip(zones.zone_name, zones.zone_name))}
    df = df.copy()
    for c in ["pickup_zone", "dropoff_zone"]:
        df[c] = df[c].map(zmap).fillna(df[c])
    return df


def add_features(df, zones):
    """Adds hour and pickup zone_type (needed for the model and for 'mean k_i by zone type')."""
    df = df.copy()
    df["hour"] = df.request_ts.dt.hour
    df["zone_type"] = df.pickup_zone.map(dict(zip(zones.zone_name, zones.zone_type)))
    return df


def prepare(pack_dir):
    """trips cleaned + sorted by time. TODO(M1): also apply the unit-shift fix here if M1's audit finds one."""
    trips, zones = load_pack(pack_dir)
    trips = fix_zones(trips, zones)
    trips = add_features(trips, zones)
    trips = trips.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    return trips, zones


def make_prep():
    """Impute + scale numbers, impute + one-hot categories. Always .fit() on TRAIN rows only."""
    return ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("sc", StandardScaler())]), NUM),
         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                           ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)],
        sparse_threshold=0)  # force a dense array (kNN code below needs dense)


# ---- TA-guide helpers (copied from the guide's Task 5 pseudocode) --------------------------
def cost(y, p, thr=0.2):
    """Published cost (4*FN + FP) / n at threshold 0.2."""
    y, pred = np.asarray(y), (np.asarray(p) >= thr).astype(int)
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return (4 * fn + fp) / len(y)


def forward_resamples(df, n=5):
    """n forward-in-time (train, test) pairs from the historical trips only (expanding window)."""
    df = df.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    edges = np.linspace(0, len(df), n + 2).astype(int)
    return [(df.iloc[: edges[i + 1]], df.iloc[edges[i + 1]: edges[i + 2]]) for i in range(n)]


def time_split(df, frac=0.8):
    """First 80% train / last 20% validation by time (same rule as the team's shared split)."""
    df = df.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    cut = int(len(df) * frac)
    return df.iloc[:cut], df.iloc[cut:]


def recall_at_15(y, p, trip_id):
    """Failures inside the top floor(0.15*N) by p (ties: trip_id ascending) / all failures."""
    y, p, tid = np.asarray(y), np.asarray(p), np.asarray(trip_id)
    order = np.lexsort((tid, -p))
    top = order[: int(np.floor(0.15 * len(y)))]
    return float(y[top].sum() / y.sum())
