"""CairoGo dashboard starter (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files (results.json, holdout_predictions.csv, decisions.csv, segments.csv, dashboard/summary.json).
Replace every TODO with your team's real content. Allowed alternatives: Gradio (dashboard/app.py) or static HTML (dashboard/index.html).
Graded (0.30): the app starts (0.10), dashboard/summary.json matches decisions.csv (0.05), screenshot checklist (0.15)."""
import json, os
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
res = json.load(open(rd("results.json"))) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "est_benefit"])
summ = json.load(open(rd("dashboard/summary.json"))) if os.path.exists(rd("dashboard/summary.json")) else {}
pred = pd.read_csv(rd("holdout_predictions.csv")) if os.path.exists(rd("holdout_predictions.csv")) else pd.DataFrame(columns=["trip_id", "p_fail"])
seg = pd.read_csv(rd("segments.csv")) if os.path.exists(rd("segments.csv")) else pd.DataFrame(columns=["customer_id", "cluster"])

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

a, b, c, d = st.columns(4)
a.metric("Requests", summ.get("n_requests", len(dec)))
b.metric("Actions used / capacity", f"{summ.get('n_actions', 0)} / {summ.get('capacity', '?')}")
c.metric("Budget used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Estimated benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.0f}")

st.header("1. Failure-risk summary and model comparison")
left, right = st.columns(2)
with left:
    st.subheader("Predicted failure risk on the public holdout")
    if len(pred):
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean p_fail", f"{pred.p_fail.mean():.3f}")
        m2.metric("Requests with p_fail > 0.5", int((pred.p_fail > 0.5).sum()))
        m3.metric("Top-15% p_fail cut-off", f"{pred.p_fail.quantile(0.85):.3f}")
        counts, edges = np.histogram(pred.p_fail, bins=10, range=(0, 1))
        st.bar_chart(pd.Series(counts, index=[f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(10)]))
with right:
    st.subheader("Models compared on the same time-based validation split")
    v = res.get("validation", {})
    rows = [{"model": k, "AUC": m.get("auc"), "recall@15%": m.get("recall_at_15")} for k, m in v.items() if isinstance(m, dict) and "auc" in m]
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("model").round(3))
        st.caption(f"Neural network decision: {res.get('nn_decision')}  |  kNN features: {res.get('knn_scaling')}  |  "
                   f"validation-based holdout recall estimate: {res.get('self_reported_holdout_recall')}")
    else:
        st.info("Model comparison not found in results.json")


st.header("2. Requests to act on first")
st.dataframe(dec[dec.action != "NO_ACTION"].sort_values("est_benefit", ascending=False).head(15))
st.caption("Ranked by estimated benefit (simulated EGP) = p_fail x assumed effect x failure loss - action cost.")


st.header("3. Recommended actions and budget")
l2, r2 = st.columns(2)
with l2:
    st.bar_chart(dec.action.value_counts())
    if summ.get("capacity"):
        st.progress(min(summ["n_actions"] / summ["capacity"], 1.0), text=f"Capacity used: {summ['n_actions']} of {summ['capacity']}")
        st.progress(min(summ["total_cost"] / summ["budget"], 1.0), text=f"Budget used: {summ['total_cost']:,.0f} of {summ['budget']:,.0f} EGP")
with r2:
    eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
    if eb:
        st.subheader("Estimated benefit by policy (EGP, simulated)")
        st.dataframe(pd.DataFrame({"estimated benefit (EGP)": eb}))

st.header("4. Customer segments")
interp = res.get("segment_interpretations", {})
if len(seg) and interp:
    tab = seg.cluster.astype(str).value_counts().rename("customers").to_frame()
    tab["share"] = (tab.customers / tab.customers.sum()).round(3)
    tab["profile"] = [interp.get(i, "") for i in tab.index]
    st.dataframe(tab.sort_index(), width="stretch")
sa = res.get("decision", {}).get("segments_analysis", {})
if sa:
    st.write(f"Did segments improve the decisions? Simulated gain without segments {sa.get('policy_without_segments_sim')} EGP vs "
             f"with segments {sa.get('policy_with_segments_sim')} EGP (claim: **{sa.get('claim')}**).")

st.header("5. Recommendation")
eg = res.get("decision", {}).get("error_by_group", {})
worst = eg.get("worst_group")
miss = eg.get("miss_rate", {}).get(worst) if worst else None
hf = max(interp, key=lambda k: float(interp[k].split("failure rate ")[1].split(",")[0])) if interp else None
ben = eb.get("proposed", 0) if eb else 0
base = eb.get("top_risk_contact", 0) if eb else 0
st.success(
    f"Use the benefit-ranked policy for the daily 15% budget (about {ben:,.0f} EGP simulated vs {base:,.0f} EGP for contacting the riskiest 15%). "
    + (f"Pickups in {worst} zones are missed most often by the model (miss rate {miss:.0%} at the 15% capacity): review the model or "
       f"add manual checks there. " if worst else "")
    + (f"Segment {hf} has the highest failure rate; target it with proactive contact. " if hf else "")
    + ("Segments did not measurably improve the decisions, so keep the segment-free policy. " if sa.get("claim") == "no_difference" else "")
    + "All EGP figures are simulated."
)
