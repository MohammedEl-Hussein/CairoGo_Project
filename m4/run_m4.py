"""M4's work in one command (run from the repo root):

    python -m m4.run_m4                 # uses CairoGo_pack_v10/ in the repo folder
    python -m m4.run_m4 --pack <folder> # or any other pack folder

Writes:  segments.csv (repo root)  and  m4/m4_results.json (numbers for results.json).
The full tables and plots are shown in team_analysis.ipynb (Task 4 and Task 5 sections).
"""
import argparse, json, os
from . import local_k, segments
from .common import prepare

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))


def build(trips, n_sub=local_k.N_SUB, k=None):
    """Runs Task 4 + Task 5. Returns everything the notebook wants to display."""
    seg, scan, seg_res, interp, profile = segments.fit_segments(trips, k=k)
    table, mean_k, last = local_k.run_resamples(trips, n=5, n_sub=n_sub)
    d_mean, d_std = float(table.delta.mean()), float(table.delta.std(ddof=1))
    fc = local_k.failure_cases(last)
    results = dict(
        segmentation=seg_res,
        segment_interpretations=interp,
        local_k=dict(k_selected_on="train_only", n_resamples=int(len(table)),
                     delta_cost_mean=d_mean, delta_cost_std=d_std,
                     claim=local_k.claim_from(d_mean, d_std),
                     mean_k_by_zone_type={str(a): float(b) for a, b in mean_k.items()},
                     failure_case_trip_ids=[int(x) for x in fc.trip_id],
                     failure_reasons=list(fc.reason)),
        validation_local_k=local_k.validation_metrics(trips, n_sub=n_sub))
    return dict(seg=seg, scan=scan, profile=profile, table=table, mean_k=mean_k, fc=fc, results=results)


def save(out):
    out["seg"].to_csv(os.path.join(ROOT, "segments.csv"), index=False)
    with open(os.path.join(HERE, "m4_results.json"), "w") as f:
        json.dump(out["results"], f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=os.path.join(ROOT, "CairoGo_pack_v10"))
    ap.add_argument("--n-sub", type=int, default=local_k.N_SUB)
    ap.add_argument("--k", type=int, default=None, help="force the number of clusters")
    a = ap.parse_args()
    trips, _ = prepare(a.pack)
    out = build(trips, a.n_sub, a.k)
    assert len(out["seg"]) == trips.customer_id.nunique()
    save(out)
    r = out["results"]
    print(out["scan"].round(3).to_string(index=False)); print("chosen k:", r["segmentation"]["k"])
    print(out["profile"].to_string()); print(out["table"].round(4).to_string(index=False))
    print("Local-k claim:", r["local_k"]["claim"], "| delta mean", round(r["local_k"]["delta_cost_mean"], 4),
          "std", round(r["local_k"]["delta_cost_std"], 4))
    print("mean k by zone type:", {a: round(b, 2) for a, b in r["local_k"]["mean_k_by_zone_type"].items()})
    print("Local-k validation:", r["validation_local_k"])
    print("wrote segments.csv and m4/m4_results.json")
