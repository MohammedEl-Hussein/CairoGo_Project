"""M2: Task 3 (model comparison) and Task 3b (holdout predictions).

From the repo root:   python -m m2.run_m2 CairoGo_pack_v10
Writes:  m2/m2_results.json         numbers for results.json (M1 merges them)
         m2/val_predictions.csv     trip_id,y_true,p_fail on the validation split (for M5)
         holdout_predictions.csv    trip_id,p_fail for holdout_inputs.csv (goes in the ZIP root)
         final_model.joblib         fitted final pipeline (for M3's predict.py)
"""
import json, sys, warnings
import joblib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from m2.common import *

warnings.filterwarnings("ignore")


def make_hgb():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                          l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.15, random_state=42)


def task3(D, verbose=True):
    """Compare logistic / HGB / kNN / MLP on the shared 80/20 time split."""
    args = (D["customers"], D["drivers"], D["zones"])
    tr_raw, va_raw = time_split(D["trips"])
    tr, va = clean(tr_raw, *args), clean(va_raw, *args)
    Xtr, ytr, Xva, yva = tr[FEATURES], tr[TARGET].values, va[FEATURES], va[TARGET].values
    if verbose:
        print(f"train {len(tr)} ({ytr.mean():.3f} fail) | valid {len(va)} ({yva.mean():.3f} fail)")

    def run(name, model, scale=True, full=True):
        p = pipe(model, scale).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        m = metrics(yva, p, va.trip_id.values, full)
        if verbose:
            print(f"{name:14s}", {k: round(v, 4) for k, v in m.items()})
        return m, p

    m_log, _ = run("logistic", LogisticRegression(max_iter=2000))
    m_hgb, p_hgb = run("hgb", make_hgb())

    # fixed k for kNN chosen on an inner time split of TRAIN only (never on validation)
    itr, iva = time_split(tr, 0.8)
    best_k, best_auc = None, -1
    for k in [5, 11, 21, 31, 51, 75, 101, 151]:
        p = pipe(KNeighborsClassifier(n_neighbors=k), True).fit(itr[FEATURES], itr[TARGET]) \
            .predict_proba(iva[FEATURES])[:, 1]
        a = roc_auc_score(iva[TARGET], p)
        if a > best_auc:
            best_k, best_auc = k, a
    m_knn_s, _ = run(f"knn k={best_k} sc", KNeighborsClassifier(n_neighbors=best_k), True)
    m_knn_u, _ = run(f"knn k={best_k} raw", KNeighborsClassifier(n_neighbors=best_k), False)

    H = (64, 32)
    mlp = lambda: MLPClassifier(hidden_layer_sizes=H, early_stopping=True, validation_fraction=0.15,
                                n_iter_no_change=10, max_iter=300, random_state=42)
    m_nn_s, _ = run("mlp scaled", mlp(), True)
    m_nn_u, _ = run("mlp unscaled", mlp(), False)

    others = (m_log, m_hgb, m_knn_s)
    nn_better = (m_nn_s["auc"] - max(m["auc"] for m in others) > 0.01 and
                 m_nn_s["recall_at_15"] - max(m["recall_at_15"] for m in others) > 0.01)
    res = dict(
        validation=dict(logistic=m_log, hgb=m_hgb, knn_fixed=dict(k=best_k, **m_knn_s),
                        nn=dict(auc=m_nn_s["auc"], recall_at_15=m_nn_s["recall_at_15"],
                                hidden_layers=list(H), early_stopping=True)),
        nn_scaling=dict(auc_scaled=m_nn_s["auc"], auc_unscaled=m_nn_u["auc"]),
        nn_decision="deploy" if nn_better else "do_not_deploy",
        knn_scaling="scaled" if m_knn_s["auc"] >= m_knn_u["auc"] else "unscaled",
        self_reported_holdout_recall=m_hgb["recall_at_15"])
    val_pred = pd.DataFrame({"trip_id": va.trip_id.values, "y_true": yva, "p_fail": p_hgb})
    return res, val_pred


def task3b(D, verbose=True):
    """Fit the final HGB on trips + recent_labelled and score holdout_inputs."""
    args = (D["customers"], D["drivers"], D["zones"])
    tr, rec = clean(D["trips"], *args), clean(D["recent"], *args)
    full = pd.concat([tr, rec], ignore_index=True)
    model = pipe(make_hgb()).fit(full[FEATURES], full[TARGET])
    ho = clean(D["holdout"], *args)
    p = np.clip(model.predict_proba(ho[FEATURES])[:, 1], 0, 1)
    out = pd.DataFrame({"trip_id": D["holdout"].trip_id.values, "p_fail": p})
    assert len(out) == len(D["holdout"]) and out.trip_id.is_unique and out.p_fail.between(0, 1).all()
    if verbose:
        print(f"holdout predictions: {len(out)} rows, mean p_fail = {out.p_fail.mean():.3f}")
    return model, out


def main(pack):
    D = load(pack)
    res, val_pred = task3(D)
    json.dump(res, open("m2/m2_results.json", "w"), indent=2)
    val_pred.to_csv("m2/val_predictions.csv", index=False)
    model, out = task3b(D)
    joblib.dump(model, "final_model.joblib")
    out.to_csv("holdout_predictions.csv", index=False)
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "CairoGo_pack_v10")
