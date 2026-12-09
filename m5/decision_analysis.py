"""M5 - Part 2 analysis.  Run from the repo root AFTER policy.py has produced decisions.csv:
    python -m m5.decision_analysis
Writes m5/m5_decision.json  (the 'decision' block of results.json)."""
import json
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
import policy as P

PACK = "CairoGo_pack_v10"

EXPLANATION = ("To test whether customer segments improve decisions, we used the validation split (the last 20 percent of "
               "trips.csv in time order) and the true outcomes. The policy without segments gained 13039.0 EGP in simulation. "
               "The policy that blends each customer's own loss with the average loss of their segment gained 12820.5 EGP, "
               "which is 218.5 EGP lower (difference -218.5, bootstrap std 134.2). Since 218.5 is smaller than 2 x 134.2 = 268.4, "
               "the difference is not clear enough to call, so our claim is no_difference: the segments did not improve the "
               "decisions. A likely reason is that each customer's own completed-trip history already gives the loss estimate, "
               "so the segment average adds little.")

rng = np.random.default_rng(42)

trips   = pd.read_csv(f"{PACK}/trips.csv", parse_dates=["request_ts"])
hold    = pd.read_csv(f"{PACK}/holdout_inputs.csv")
zones   = pd.read_csv(f"{PACK}/zones.csv")
val_p   = pd.read_csv("m2/val_predictions.csv")          
hold_p  = pd.read_csv("holdout_predictions.csv")         
seg     = pd.read_csv("segments.csv")                    
decis   = pd.read_csv("decisions.csv")                   

s = trips.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
n_train = int(len(s) * 0.8)
train_part, req = s.iloc[:n_train], s.iloc[n_train:].reset_index(drop=True)
p = req[["trip_id"]].merge(val_p, on="trip_id", how="left").p_fail.to_numpy(float)
y = req.request_failed.to_numpy(float)
assert not np.isnan(p).any(), "val_predictions.csv does not cover every validation request"

hist_val = train_part[train_part.request_failed == 0].groupby("customer_id").size()
_, loss = P.est_loss(req, hist_val)


def sim_benefit(actions, y, loss):
    """benefit with the TRUE outcome: action on a request that really failed gains effectiveness*loss, always pays the cost"""
    a = np.array(actions)
    eff = np.array([P.EFF[x] for x in a]); cost = np.array([P.COST[x] for x in a])
    return np.where(a == "NO_ACTION", 0.0, y * eff * loss - cost)


val_sim = {}
for name, fn in P.POLICIES.items():
    val_sim[name] = float(sim_benefit(fn(req, p, loss), y, loss).sum())
print("simulated benefit on validation (true labels):", {k: round(v, 1) for k, v in val_sim.items()})

seg_of = seg.set_index("customer_id").cluster
cl = req.customer_id.map(seg_of).fillna(-1).astype(int).to_numpy()
cust = train_part.drop_duplicates("customer_id")
_, cust_loss = P.est_loss(cust, hist_val)
seg_mean = pd.Series(cust_loss, index=cust.customer_id.values).groupby(cust.customer_id.map(seg_of).values).mean()
loss_seg = 0.5 * loss + 0.5 * np.array([seg_mean.get(c, l) for c, l in zip(cl, loss)])   # blend own loss with segment average

b_without = sim_benefit(P.proposed(req, p, loss), y, loss)
b_with    = sim_benefit(P.proposed(req, p, loss_seg), y, loss)       # the truth always uses the REAL loss
diff = b_with - b_without
boot = np.array([diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(1000)])
d_mean, d_std = float(diff.sum()), float(boot.std())
claim = "helps" if d_mean > 2 * d_std else "hurts" if d_mean < -2 * d_std else "no_difference"
print("segments:", round(b_without.sum(), 1), round(b_with.sum(), 1), round(d_mean, 1), round(d_std, 1), claim)

half = len(req) // 2                                  
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[:half], y[:half])
brier_before = float(brier_score_loss(y[half:], p[half:]))
brier_after  = float(brier_score_loss(y[half:], iso.predict(p[half:])))
print("brier before/after calibration:", round(brier_before, 4), round(brier_after, 4))

def recall_at_15(y, p, tid):
    k = int(np.floor(0.15 * len(y))); top = np.lexsort((tid, -p))[:k]
    return float(y[top].sum() / max(y.sum(), 1))

tid = req.trip_id.to_numpy(); point = recall_at_15(y, p, tid); bs = []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y)); bs.append(recall_at_15(y[i], p[i], tid[i]))
ci_low, ci_high = [float(x) for x in np.percentile(bs, [2.5, 97.5])]
print("recall@15:", round(point, 3), "95% interval", round(ci_low, 3), round(ci_high, 3))

zmap = pd.concat([zones[["zone_name", "zone_type"]].rename(columns={"zone_name": "n"}),
                  zones[["legacy_name", "zone_type"]].rename(columns={"legacy_name": "n"})]).drop_duplicates("n").set_index("n").zone_type
ztype = req.pickup_zone.map(zmap)
k = int(np.floor(0.15 * len(req))); in_top = np.zeros(len(req), bool); in_top[np.lexsort((tid, -p))[:k]] = True
miss = {t: round(float(1 - in_top[(ztype == t).to_numpy() & (y == 1)].mean()), 4) for t in sorted(zones.zone_type.unique())}
worst = max(miss, key=miss.get)
print("miss rate by zone type:", miss, "| worst:", worst)

ph = hold.reset_index(drop=True)
pp = ph[["trip_id"]].merge(hold_p, on="trip_id", how="left").p_fail.to_numpy(float)
hh = pd.read_csv("customer_history.csv").set_index("customer_id").completed_trips
_, lh = P.est_loss(ph, hh)
est = {}
for name, fn in P.POLICIES.items():
    a = fn(ph, pp, lh)
    est[name] = round(float(sum(P.eib([pp[i]], [lh[i]], x)[0] for i, x in enumerate(a) if x != "NO_ACTION")), 2)
print("holdout estimated benefit:", est)

decis["cluster"] = ph.customer_id.map(seg_of).fillna(-1).astype(int).to_numpy()
table = [{"cluster": int(c), "n_requests": int(len(g)), "mean_est_loss": round(float(g.est_loss.mean()), 2),
          "share_actioned": round(float((g.action != "NO_ACTION").mean()), 4)} for c, g in decis.groupby("cluster")]

block = {
    "rules_version": "V4",
    "policy_name": "lambda-priced greedy (proposed)",
    "public_holdout": {"n_requests": int(len(decis)), "capacity": P.capacity(len(decis)), "budget": P.budget(len(decis)),
                       "n_actions": int((decis.action != "NO_ACTION").sum()),
                       "total_cost": float(sum(P.COST[a] for a in decis.action)),
                       "est_benefit": est},
    "segments_analysis": {"validation": "last 20% of trips.csv in time order; history from the first 80% only; true labels",
                          "policy_without_segments_sim": round(float(b_without.sum()), 2),
                          "policy_with_segments_sim": round(float(b_with.sum()), 2),
                          "difference": round(d_mean, 2), "difference_std": round(d_std, 2), "claim": claim,
                          "explanation": EXPLANATION,
                          "segment_table": table},
    "calibration": {"method": "isotonic regression",
                    "split": "fit on the first half of the validation split (time order), tested on the second half",
                    "brier_before": round(brier_before, 5), "brier_after": round(brier_after, 5)},
    "uncertainty": {"metric": "recall_at_15", "point": round(point, 4), "ci_low": round(ci_low, 4), "ci_high": round(ci_high, 4),
                    "method": "bootstrap over validation requests", "n_resamples": 1000},
    "error_by_group": {"group": "pickup_zone_type", "miss_rate": miss, "worst_group": worst},
}
json.dump(block, open("m5/m5_decision.json", "w"), indent=2)
json.dump({"simulated_benefit_validation": val_sim}, open("m5/m5_validation_sim.json", "w"), indent=2)
print("saved m5/m5_decision.json")