"""Task 4 - customer segments with K-means."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["log_requests", "fail_rate", "avg_fare", "avg_distance_km", "avg_surge", "avg_eta_min", "night_share"]
SEEDS = [0, 1, 2, 3, 4]


def customer_table(trips):
    """One row per customer_id in trips.csv (request-time columns + the observed failure rate)."""
    g = trips.groupby("customer_id")
    t = pd.DataFrame({
        "n_requests": g.size(),
        "fail_rate": g.request_failed.mean(),
        "avg_fare": g.est_fare.mean(),
        "avg_distance_km": g.distance_km.mean(),
        "avg_surge": g.surge_multiplier.mean(),
        "avg_eta_min": g.eta_estimate_min.mean(),          # NaN-safe: mean skips missing ETAs
        "night_share": g.request_ts.apply(lambda s: s.dt.hour.isin([22, 23, 0, 1, 2, 3, 4]).mean()),
    })
    t["avg_eta_min"] = t.avg_eta_min.fillna(t.avg_eta_min.median())
    t["log_requests"] = np.log1p(t.n_requests)             # request counts are very skewed
    return t


def scan_k(X, k_range=range(2, 11)):
    """Silhouette + stability (mean pairwise ARI over 5 seeds) + cluster-size range for each k."""
    rows = []
    for k in k_range:
        labs = [KMeans(k, n_init=10, random_state=s).fit_predict(X) for s in SEEDS]
        share = pd.Series(labs[0]).value_counts(normalize=True)
        rows.append(dict(k=k,
                         silhouette=silhouette_score(X, labs[0]),
                         stability_ari=float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labs, 2)])),
                         min_share=share.min(), max_share=share.max()))
    t = pd.DataFrame(rows)
    t["sizes_ok"] = (t.min_share >= 0.02) & (t.max_share <= 0.80)
    return t


def choose_k(scan, ari_min=0.8):
    """Rule: sizes valid (2%-80%) and stable (ARI >= ari_min) -> highest silhouette. Falls back to best ARI."""
    ok = scan[scan.sizes_ok & (scan.stability_ari >= ari_min)]
    if ok.empty:
        ok = scan[scan.sizes_ok]
    return int(ok.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0].k)


def interpret(cust, labels):
    """Draft one-sentence descriptions (>= 8 words, with numbers). READ AND EDIT THESE BY HAND."""
    cust = cust.assign(cluster=labels)
    overall = cust[["n_requests", "fail_rate", "avg_fare", "avg_distance_km", "avg_surge", "avg_eta_min", "night_share"]]
    z = (cust.groupby("cluster")[overall.columns].mean() - overall.mean()) / overall.std()
    names = {"n_requests": ("frequent riders", "occasional riders"),
             "fail_rate": ("high-failure customers", "reliable customers"),
             "avg_fare": ("high-fare customers", "low-fare customers"),
             "avg_distance_km": ("long-distance riders", "short-distance riders"),
             "avg_surge": ("surge-exposed customers", "low-surge customers"),
             "avg_eta_min": ("long-ETA customers", "short-ETA customers"),
             "night_share": ("night riders", "daytime riders")}
    out = {}
    for c, row in z.iterrows():
        f = row.abs().idxmax()
        label = names[f][0] if row[f] > 0 else names[f][1]
        s = cust[cust.cluster == c]
        out[str(c)] = (f"{label.capitalize()}: {len(s)/len(cust):.0%} of customers ({len(s)}), "
                       f"{s.n_requests.mean():.1f} requests each, failure rate {s.fail_rate.mean():.2f}, "
                       f"average fare {s.avg_fare.mean():.0f} EGP, distance {s.avg_distance_km.mean():.1f} km, "
                       f"night share {s.night_share.mean():.2f}.")
    return out, cust.groupby("cluster")[overall.columns].mean().round(2).assign(size=cust.groupby("cluster").size())


def fit_segments(trips, k=None):
    cust = customer_table(trips)
    X = StandardScaler().fit_transform(cust[FEATURES])
    scan = scan_k(X)
    k = k or choose_k(scan)
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    labels = km.labels_
    interp, profile = interpret(cust, labels)
    row = scan[scan.k == k].iloc[0]
    seg = pd.DataFrame({"customer_id": cust.index, "cluster": labels.astype(int)})
    result = dict(method="KMeans", k=int(k), features=FEATURES, scaled=True,
                  silhouette=float(row.silhouette), stability_ari=float(row.stability_ari),
                  stability_method="mean pairwise ARI of 5 K-means runs with different seeds (n_init=10 each)")
    return seg, scan, result, interp, profile
