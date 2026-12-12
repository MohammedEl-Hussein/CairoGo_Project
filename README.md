# CairoGo - team 20230360 (pack v10)

Repository (private): https://github.com/MohammedEl-Hussein/CairoGo_Project

## Final model and policy

- Model: HistGradientBoostingClassifier with the zone-name fix and the distance unit fix (miles to km from 2026-08-25), trained on trips + recent_labelled.
- Validation (last 20% of trips by time): AUC 0.964, recall@15% 0.711. The MLP (AUC 0.944) is not deployed.
- Policy: lambda-priced greedy under 15% capacity and 3 EGP per request. Estimated benefit on the public holdout: 7,089 EGP (simulated, not observed profit).
- Recommendation: use this policy, keep it segment-free (segments made no clear difference), and review new_city pickups, where validation misses are highest.

## Who did which task

| Member (GitHub)    | Work                                                                   |
| ------------------ | ---------------------------------------------------------------------- |
| mohamed-w4el       | Task 1 (audit), Task 2 (missingness)                                   |
| Zeyad Ahmed        | Task 3 (model comparison), Task 3b (holdout predictions)               |
| sherifahmedeisa    | Task 6 (recent period), Task 8 (predict.py), service and Docker files  |
| Farida_87          | Task 4 (segments), Task 5 (Local-k)                                    |
| MohammedEl-Hussein | Task 7 (reviews), Part 2 (policy, decisions, calibration, uncertainty) |

## Rerun

Unzip CairoGo_pack_v10 and the reviews folder next to these files (not included), use Python 3.13 with service/requirements.txt (plus jupyter and matplotlib), then run team_analysis.ipynb.

    python predict.py --input in.csv --output out.csv
    python policy.py --input in.csv --predictions out.csv --output decisions.csv
