"""Task 5 - Local-k kNN (simplified teaching version, see LOCAL_K_NOTES.md)."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from .common import (cost, forward_resamples, make_prep, recall_at_15, time_split)

K_GRID = [1, 3, 5, 9, 15, 25]  # small ODD grid (guide: {1,3,5,9});
M = 25                        # local neighbourhood = the point + its M nearest points (our choice; toy example uses 2)
R = 3                         # a new point is answered by its R nearest training points
N_SUB = 5000                  # training subsample (the computation is heavy)


def _neighbours_without_self(X, kmax):
    """Index matrix (n x kmax) of each point's nearest neighbours, never the point itself."""
    n = len(X)
    nn = NearestNeighbors(n_neighbors=kmax + 1).fit(X)
    idx_all = nn.kneighbors(X, return_distance=False)
    is_self = idx_all == np.arange(n)[:, None]
    is_self[~is_self.any(1), -1] = True          # duplicates: self not in list -> drop the farthest
    return idx_all[~is_self].reshape(n, kmax)


def fit_local_k(X_tr, y_tr, k_grid=K_GRID, m=M):
    """For every training point choose k_i by LOCAL leave-one-out error, store the consensus label.

    LOO error of a point j for a candidate k = 1 if the majority vote of j's k nearest neighbours
        (j itself is never one of them) is wrong, else 0.      (same rule as the guide's toy example)
    Neighbourhood of i = i itself + its m nearest points; local error = mean LOO error over it.
    A point never uses its own label to predict itself.
    k_i = candidate with the smallest local error; ties -> the smaller k (grid is ascending).
    consensus_i = (2*y_i + sum of the labels of its k_i neighbours) / (2 + k_i)
    """
    y = np.asarray(y_tr, dtype=float)
    n, kmax = len(y), max(k_grid)
    idx = _neighbours_without_self(X_tr, kmax)
    csum = np.cumsum(y[idx], axis=1)                       # csum[:, k-1] = sum of the first k labels
    hood = np.column_stack([np.arange(n), idx[:, :m]])     # the point itself + its m nearest points
    local_err = []
    for k in k_grid:
        wrong = ((csum[:, k - 1] / k >= 0.5).astype(float) != y).astype(float)   # LOO 0/1 error
        local_err.append(wrong[hood].mean(axis=1))
    k_i = np.asarray(k_grid)[np.argmin(np.column_stack(local_err), axis=1)]      # argmin: first = smaller k
    consensus = (2 * y + csum[np.arange(n), k_i - 1]) / (2 + k_i)
    return k_i, consensus


def predict_local_k(X_new, X_tr, consensus, r=R):
    """Average of the stored consensus of the r nearest training points."""
    nn = NearestNeighbors(n_neighbors=r).fit(X_tr)
    idx = nn.kneighbors(X_new, return_distance=False)
    return np.asarray(consensus)[idx].mean(axis=1)


def _subsample(df, n_sub, rng):
    if len(df) <= n_sub:
        return df
    return df.iloc[np.sort(rng.choice(len(df), n_sub, replace=False))]


def best_fixed_k(sub, k_grid=K_GRID):
    """Choose the fixed k on TRAIN ONLY: inner time split of the training subsample."""
    inner_tr, inner_va = time_split(sub, 0.8)
    prep = make_prep().fit(inner_tr)
    Xa, Xb = prep.transform(inner_tr), prep.transform(inner_va)
    costs = {k: cost(inner_va.request_failed,
                     KNeighborsClassifier(k).fit(Xa, inner_tr.request_failed).predict_proba(Xb)[:, 1])
             for k in k_grid}
    return min(costs, key=lambda k: (costs[k], k)), costs


def run_resamples(trips, n=5, n_sub=N_SUB, seed=0):
    rng = np.random.default_rng(seed)
    rows, zone_k, last = [], [], None
    for i, (tr, te) in enumerate(forward_resamples(trips, n)):
        sub = _subsample(tr, n_sub, rng)
        k_fixed, _ = best_fixed_k(sub)
        prep = make_prep().fit(sub)                         # fitted on train rows only
        Xtr, Xte = prep.transform(sub), prep.transform(te)
        ytr, yte = sub.request_failed.values, te.request_failed.values

        k_i, cons = fit_local_k(Xtr, ytr)
        p_local = predict_local_k(Xte, Xtr, cons)
        p_fixed = KNeighborsClassifier(k_fixed).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

        c_l, c_f = cost(yte, p_local), cost(yte, p_fixed)
        rows.append(dict(resample=i + 1, n_train_sub=len(sub), n_test=len(te), best_fixed_k=k_fixed,
                         cost_local_k=c_l, cost_fixed_k=c_f, delta=c_l - c_f))
        zone_k.append(pd.Series(k_i, index=sub.index).groupby(sub.zone_type.values).mean())
        last = dict(te=te, p=p_local, Xte=Xte, Xtr=Xtr, k_i=k_i, cons=cons, sub=sub)
    table = pd.DataFrame(rows)
    mean_k = pd.concat(zone_k, axis=1).mean(axis=1)
    return table, mean_k, last


def claim_from(delta_mean, delta_std):
    """Rule: more than 2 std. delta = cost(Local-k) - cost(best fixed k); negative = Local-k better."""
    if delta_mean < -2 * delta_std:
        return "improves"
    if delta_mean > 2 * delta_std:
        return "worse"
    return "no_difference"


def failure_cases(last, n_cases=3):
    """Three test trips of the last resample where Local-k is clearly wrong:
    the 2 worst missed failures (y=1, lowest p) and the worst false alarm (y=0, highest p).
    Ties are broken by trip_id so the choice is deterministic."""
    te, p = last["te"].reset_index(drop=True), last["p"]
    y, tid = te.request_failed.values, te.trip_id.values
    fn = np.where(y == 1)[0]; fn = fn[np.lexsort((tid[fn], p[fn]))][:n_cases - 1]       # lowest p first
    fp = np.where(y == 0)[0]; fp = fp[np.lexsort((tid[fp], -p[fp]))][:1]                # highest p first
    pick = list(fn) + list(fp)
    nn = NearestNeighbors(n_neighbors=R).fit(last["Xtr"])
    nb = nn.kneighbors(last["Xte"], return_distance=False)
    out = []
    for j in pick:
        yj = int(y[j]); r = te.iloc[j]
        labs = last["sub"].request_failed.values[nb[j]]
        ks, cons = last["k_i"][nb[j]], last["cons"][nb[j]]
        kind = "failed but was predicted safe" if yj == 1 else "did not fail but was predicted risky"
        eta = "missing" if pd.isna(r.eta_estimate_min) else f"{r.eta_estimate_min:.1f} min"
        reason = (f"Trip {int(r.trip_id)} {kind} (p={p[j]:.2f}): its 3 nearest training trips had labels "
                  f"{labs.tolist()} (k_i {ks.tolist()}, mean consensus {cons.mean():.2f}), so the neighbour "
                  f"average ignored what made this request risky or safe (ETA {eta}, surge {r.surge_multiplier}, "
                  f"{r.zone_type} pickup, weather {r.weather if pd.notna(r.weather) else 'missing'}).")
        out.append(dict(trip_id=int(r.trip_id), y=yj, p_local_k=round(float(p[j]), 3), reason=reason,
                        eta=r.eta_estimate_min, surge=r.surge_multiplier, zone_type=r.zone_type,
                        weather=r.weather, service_level=r.service_level))
    return pd.DataFrame(out)


def validation_metrics(trips, n_sub=N_SUB, seed=0):
    """Local-k on the team's 80/20 time split -> results.json validation.local_k."""
    tr, va = time_split(trips, 0.8)
    sub = _subsample(tr, n_sub, np.random.default_rng(seed))
    prep = make_prep().fit(sub)
    Xtr, Xva = prep.transform(sub), prep.transform(va)
    _, cons = fit_local_k(Xtr, sub.request_failed.values)
    p = np.clip(predict_local_k(Xva, Xtr, cons), 0, 1)
    y = va.request_failed.values
    return dict(auc=float(roc_auc_score(y, p)), recall_at_15=recall_at_15(y, p, va.trip_id.values),
                brier=float(brier_score_loss(y, p)), cost=float(cost(y, p)))