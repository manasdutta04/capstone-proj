"""Latency, drift, fairness, privacy and human-oversight analysis for the served system.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_serving_report.py

Sends 200 simulated requests through the API test client (logs/predictions.jsonl is
started afresh for this run), then writes reports/partE_serving_and_responsible_ai.md.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.model_selection import cross_val_predict

from app.main import app
from mlops.drift import EMPTY_SHARE, drift_table, shifted_copy
from mlops.monitoring import LOG_PATH, monitor
from mlops.pipeline_gates import DEFAULT_MIN_MINORITY_SHARE
from src.classification import (COST_FN, COST_FP, TARGET, cost_sweep, make_classifier_pipeline,
                                stratified_folds)
from src.features import RAW_INPUT_COLUMNS, restaurant_frequency
from src.reporting import md_table, write_report

REPORT = "reports/partE_serving_and_responsible_ai.md"
N_REQUESTS = 200
CALL_COST = 40          # assumed cost of a human support call, INR
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


# ======================================================================== latency
def latency_section(s):
    LOG_PATH.unlink(missing_ok=True)
    monitor.reset()
    test = pd.read_csv("data/test.csv").dropna(subset=RAW_INPUT_COLUMNS)
    client_ms = []
    with TestClient(app) as client:
        for i in range(N_REQUESTS):
            row = test.iloc[i % len(test)]
            body = {"restaurant_id": int(row.restaurant_id), "order_ts": str(row.order_ts), "city": row.city,
                    "items": int(row["items"]), "order_value_inr": float(row.order_value_inr),
                    "distance_km": float(row.distance_km), "rider_load": int(row.rider_load),
                    "weather": row.weather, "payment_mode": row.payment_mode, "promo_used": int(row.promo_used)}
            path = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
            start = time.perf_counter()
            r = client.post(path, json=body)
            client_ms.append((time.perf_counter() - start) * 1000)
            assert r.status_code == 200
        snapshot = monitor.snapshot()
    server = snapshot["latency_ms"]
    client_p = {f"p{q}": float(np.percentile(client_ms, q)) for q in (50, 95, 99)}
    print(f"latency over {N_REQUESTS} requests (in-handler): P50 {server['p50']:.2f} ms, "
          f"P95 {server['p95']:.2f} ms, P99 {server['p99']:.2f} ms")

    s.append("## 4. Structured logging and service metrics")
    s.append("Every prediction request appends one JSON line to `logs/predictions.jsonl` (git-ignored) with the "
             "UTC timestamp, model version, endpoint, the prediction, a confidence value and the latency in "
             "milliseconds. The confidence is the larger class probability for cancel-risk, the 95 percent band "
             "half-width (1.96 x test RMSE) for the ETA, and the top retrieval similarity for the assistant. "
             "The raw request body, the support question text, customer identifiers and keys are never written. "
             "`mlops/monitoring.py` keeps a **counter** (total predictions, total errors including 422s), a "
             "**gauge** (share of the last 100 cancel-risk predictions that were flagged) and a **latency "
             "distribution**; `/info` exposes the snapshot.")
    s.append(f"{N_REQUESTS} simulated requests (alternating `/predict/eta` and `/predict/cancel-risk`, built from "
             "complete rows of `data/test.csv`) through the FastAPI test client:")
    s.append(md_table(pd.DataFrame([
        {"latency (ms)": "inside the endpoint (model work)", **{k.upper(): v for k, v in server.items() if k != "count"}},
        {"latency (ms)": "end to end through the test client", **{k.upper(): v for k, v in client_p.items()}},
    ]), digits=2))
    s.append(md_table(pd.DataFrame([{
        "total predictions": snapshot["counters"]["total_predictions"],
        "total errors": snapshot["counters"]["total_errors"],
        "flagged share of last 100 cancel-risk predictions": snapshot["gauges"]["cancel_flagged_share_last_100"],
    }]), digits=2))
    s.append("The P99 matters more than the average because a delivery app makes several calls per order and "
             "customers notice the slow tail, not the mean: one request in a hundred at P99 latency is thousands "
             "of slow checkouts a day at this volume, while an average can look healthy even when that tail is "
             "timing out. The 20 sample log lines are in `docs/verification_log.md`.")
    return {"p50": server["p50"], "p99": server["p99"], "errors": snapshot["counters"]["total_errors"]}


# ======================================================================== drift
def drift_section(s):
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    shifted, info = shifted_copy(test)
    base = drift_table(train, test)
    moved = drift_table(train, shifted)
    assert (base["PSI"] <= 0.2).all(), "unshifted test set should show no PSI above 0.2"
    assert moved.loc[moved.feature == "distance_km", "PSI"].iloc[0] > 0.2, "shifted distance should drift"
    print(f"drift: max PSI test {base['PSI'].max():.4f}; shifted distance_km PSI "
          f"{moved.loc[moved.feature == 'distance_km', 'PSI'].iloc[0]:.4f}")

    s.append("## 5. Drift detection")
    s.append("`mlops/drift.py` compares each input with `data/train.csv` as the reference, ignoring missing values: "
             "the two-sample Kolmogorov-Smirnov test and the Population Stability Index, PSI = sum over bins of "
             "(actual share - expected share) x ln(actual share / expected share), with 10 bins whose edges are the "
             f"reference deciles and {EMPTY_SHARE:g} substituted for empty bins. For discrete columns the decile "
             "edges coincide, so duplicates are dropped and the bins actually used are reported (`promo_used` "
             "collapses to one bin, whose PSI is 0 by definition). Weather is compared over four categories, with "
             f"missing as its own category ({int(train.weather.isna().sum())} of {len(train):,} training rows and "
             f"{int(test.weather.isna().sum())} of {len(test):,} test rows). `prep_time_min` is excluded from the "
             "models by the leakage register but is still monitored as a data input. Status: no drift (PSI < 0.1), "
             "monitor (0.1 to 0.2), significant drift (> 0.2).")
    s.append("**(a) Training reference versus `data/test.csv`:**")
    s.append(md_table(base, digits=4))
    s.append(f"**(b) Training reference versus a shifted test copy**: `distance_km` + 4 and weather relabelled to "
             f"`heavy_rain` at random (seed 42) for {info['relabelled']} rows (missing weather included) so that heavy "
             f"rain goes from {info['before']} to {info['after']} of {info['rows']:,} rows (25 percent):")
    s.append(md_table(moved, digits=4))
    s.append("The unshifted test set shows no drift on any input, as expected from a random split. In the shifted "
             "copy `distance_km` and weather show significant drift, and the KS test agrees for distance; every "
             "other input is unchanged.")
    s.append("**Retraining rule.** If any model input shows significant drift (PSI above 0.2) for two consecutive "
             "weekly checks, or the ETA's live RMSE on delivered orders rises more than 15 percent above its test "
             "value, we retrain on the most recent 120 days of data and release only through the pipeline gates. "
             "A single week in the monitor band (0.1 to 0.2) triggers an investigation of the source system, not "
             "an automatic retrain.")
    moved_psi = moved.set_index("feature")["PSI"]
    return {"base_max": float(base["PSI"].max()), "distance": float(moved_psi["distance_km"]),
            "weather": float(moved_psi.iloc[-1])}


# ======================================================================== fairness
def fairness_section(s):
    test = pd.read_csv("data/test.csv")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    flag = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    y = test[TARGET].to_numpy()
    rows = []
    for city in CITIES:
        m = (test["city"] == city).to_numpy()
        f, t = flag[m], y[m]
        tp, fp = int((f & t).sum()), int((f & (1 - t)).sum())
        rows.append({"city": city, "orders": int(m.sum()), "cancelled": int(t.sum()),
                     "selection rate": f.mean(), "true-positive rate": tp / t.sum(),
                     "false-positive rate": fp / (1 - t).sum(), "precision": tp / f.sum() if f.sum() else 0.0})
    fair = pd.DataFrame(rows)
    dpd = fair["selection rate"].max() - fair["selection rate"].min()
    eod = fair["true-positive rate"].max() - fair["true-positive rate"].min()
    ratio = fair["selection rate"].min() / fair["selection rate"].max()
    print(f"fairness: demographic parity difference {dpd:.4f}, equal-opportunity difference {eod:.4f}, "
          f"selection ratio {ratio:.3f}")
    s.append("## 6. Responsible AI")
    s.append(f"### Fairness across cities (cancel-risk flag at threshold {threshold:.2f}, test set)")
    s.append(md_table(fair, digits=3))
    s.append(md_table(pd.DataFrame([
        {"measure": "demographic parity difference (max - min selection rate)", "value": dpd},
        {"measure": "equal-opportunity difference (max - min true-positive rate)", "value": eod},
        {"measure": "selection ratio (lowest / highest selection rate)", "value": ratio},
        {"measure": "flagged? (selection ratio below 0.80)", "value": "yes" if ratio < 0.8 else "no"},
    ]), digits=3))
    worst = fair.loc[fair["true-positive rate"].idxmin()]
    best = fair.loc[fair["true-positive rate"].idxmax()]
    s.append(
        f"Interpretation: the selection ratio of {ratio:.2f} is "
        + ("below" if ratio < 0.8 else "above")
        + " the 0.80 rule of thumb, so flags are spread "
        + ("unevenly" if ratio < 0.8 else "fairly evenly")
        + f" across cities. The true-positive rate ranges from {worst['true-positive rate']:.2f} in {worst['city']} to "
          f"{best['true-positive rate']:.2f} in {best['city']}, but each city has only "
          f"{int(fair['cancelled'].min())} to {int(fair['cancelled'].max())} cancelled test orders, so one or two "
          "orders move a city's rate by several points, and much of this gap is likely sampling noise rather than a "
          "stable difference. Where real differences exist they come from the inputs that drive risk (cash "
          "payment, distance, rider load, basket value), whose mix differs by city, rather than from the city "
          "label itself. The flag is still a finding to act on, not to explain away. "
          "**Mitigation:** monitor the per-city true-positive rate monthly on a rolling window large enough to "
          "be stable, and if a city's rate stays materially below the others, use a per-city threshold chosen "
          "by the same cost rule. The trade-off is that per-city thresholds raise total cost slightly and treat "
          "identical orders differently depending on location, which must itself be justified and documented.")
    return {"ratio": float(ratio), "eod": float(eod), "tpr_low": worst, "tpr_high": best,
            "min_pos": int(fair["cancelled"].min()), "max_pos": int(fair["cancelled"].max())}


# ======================================================================== privacy
PRIVACY = [
    ("orders.csv", "order_id", "quasi-identifier", "unique per order; links to a customer through customer_id"),
    ("orders.csv", "customer_id", "direct identifier", "identifies a customer account"),
    ("orders.csv", "restaurant_id", "non-identifying", "identifies a business, not a person"),
    ("orders.csv", "order_ts", "quasi-identifier", "exact time of an order narrows down a person"),
    ("orders.csv", "city", "quasi-identifier", "location; combined with time and value it narrows a person"),
    ("orders.csv", "items", "non-identifying", "basket size"),
    ("orders.csv", "order_value_inr", "quasi-identifier", "an exact amount can be matched to a payment record"),
    ("orders.csv", "distance_km", "quasi-identifier", "with the restaurant it approximates a home address"),
    ("orders.csv", "prep_time_min", "non-identifying", "kitchen timing"),
    ("orders.csv", "rider_load", "non-identifying", "operational load"),
    ("orders.csv", "weather", "non-identifying", "environmental"),
    ("orders.csv", "payment_mode", "non-identifying", "coarse category"),
    ("orders.csv", "promo_used", "non-identifying", "binary flag"),
    ("orders.csv", "delivery_time_min", "non-identifying", "outcome measure"),
    ("orders.csv", "cancelled", "non-identifying", "outcome flag"),
    ("orders.csv", "refund_issued", "non-identifying", "outcome flag"),
    ("customers.csv", "customer_id", "direct identifier", "identifies a customer account"),
    ("customers.csv", "city", "quasi-identifier", "location"),
    ("customers.csv", "monthly_orders", "quasi-identifier", "behavioural profile; distinctive values single people out"),
    ("customers.csv", "avg_order_value_inr", "quasi-identifier", "behavioural profile"),
    ("customers.csv", "promo_share", "quasi-identifier", "behavioural profile"),
    ("customers.csv", "late_night_share", "quasi-identifier", "behavioural profile revealing daily habits"),
    ("restaurants.csv", "restaurant_id", "non-identifying", "business identifier"),
    ("restaurants.csv", "cuisine", "non-identifying", "business attribute"),
    ("restaurants.csv", "rating", "non-identifying", "business attribute"),
    ("restaurants.csv", "avg_prep_min", "non-identifying", "business attribute"),
    ("restaurants.csv", "price_tier", "non-identifying", "business attribute"),
    ("interactions.csv", "user_id", "direct identifier", "identifies a panel member"),
    ("interactions.csv", "restaurant_id", "non-identifying", "business identifier"),
    ("interactions.csv", "rating", "quasi-identifier", "a person's rating history can be matched to public reviews"),
    ("tickets.csv", "ticket_id", "quasi-identifier", "links to a support conversation and its customer"),
    ("tickets.csv", "text", "quasi-identifier", "free text can contain names, numbers or addresses"),
    ("tickets.csv", "category", "non-identifying", "label"),
    ("anomaly_truth.csv", "order_id", "quasi-identifier", "links back to an order"),
    ("help_center.json", "doc_id", "non-identifying", "policy identifier"),
    ("help_center.json", "text", "non-identifying", "public policy text"),
    ("golden_set.json", "question", "non-identifying", "synthetic evaluation question"),
    ("golden_set.json", "expected_doc_id", "non-identifying", "policy identifier"),
]


def privacy_section(s):
    table = pd.DataFrame(PRIVACY, columns=["file", "column / key", "class", "reason"])
    for f in ["orders.csv", "customers.csv", "restaurants.csv", "interactions.csv", "tickets.csv", "anomaly_truth.csv"]:
        header = pd.read_csv(f"data/{f}", nrows=0).columns.tolist()
        assert sorted(header) == sorted(table.loc[table.file == f, "column / key"]), f"privacy table incomplete for {f}"
    for f in ["help_center.json", "golden_set.json"]:
        keys = sorted(json.load(open(f"data/{f}"))[0].keys())
        assert keys == sorted(table.loc[table.file == f, "column / key"]), f"privacy table incomplete for {f}"
    s.append("### Privacy")
    s.append("Every column of the six generated CSV files and every key of the two JSON files (the script asserts "
             "the table covers them all):")
    s.append(md_table(table))
    s.append("**Pseudonymisation** replaces an identifier with a consistent token (for example a keyed hash) so "
             "records can still be linked by whoever holds the key; **anonymisation** removes or generalises "
             "data so that no one, including the data holder, can re-identify a person.")
    s.append("**Decision for prediction logs: store no identifiers at all.** Monitoring needs the timestamp, model "
             "version, prediction, confidence and latency, none of which requires knowing whose order it was, so "
             "the logs omit order, customer and restaurant ids and the request body. Pseudonymised ids were "
             "considered (they would allow joining a prediction to its later outcome to measure live accuracy), "
             "but the key would make the logs personal data again; that join is done instead in the order "
             "database, which already has access controls, and only aggregate accuracy is exported to monitoring.")


# ======================================================================== human oversight
def oversight_section(s):
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    from sklearn.linear_model import LogisticRegression
    pipe = make_classifier_pipeline(LogisticRegression(max_iter=2000), restaurant_frequency(train), linear=True)
    oof = cross_val_predict(pipe, train, train[TARGET], cv=stratified_folds(), method="predict_proba")[:, 1]
    sweep = cost_sweep(train[TARGET], oof)
    call_precision = CALL_COST / COST_FN
    high = float(sweep.loc[(sweep.threshold > threshold) & (sweep.precision >= call_precision), "threshold"].min())
    proba = joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
    y = test[TARGET].to_numpy()
    bands = [("low", 0.0, threshold, "no action", 0), ("medium", threshold, high, "proactive confirmation message", COST_FP),
             ("high", high, 1.01, "human support call", CALL_COST)]
    rows = []
    n = len(test)
    for name, lo, hi, action, unit in bands:
        m = (proba >= lo) & (proba < hi)
        per_1000 = m.sum() / n * 1000
        cancels = y[m].sum() / n * 1000
        cost = per_1000 * unit if unit else cancels * COST_FN
        rows.append({"band": name, "probability range": f"[{lo:.2f}, {min(hi, 1.0):.2f})" if hi <= 1 else f"[{lo:.2f}, 1.00]",
                     "action": action, "orders per 1,000": per_1000, "cancellations per 1,000": cancels,
                     "cancellation rate in band": y[m].mean() if m.any() else 0.0,
                     "cost implication (INR per 1,000 orders)": cost})
    table = pd.DataFrame(rows)
    print(f"oversight bands: low < {threshold:.2f} <= medium < {high:.2f} <= high")
    s.append("### Human oversight")
    s.append(f"The band edges come from the cost sweep on training out-of-fold predictions. The lower edge is the "
             f"cost-optimal flag threshold ({threshold:.2f}). The upper edge is the lowest sweep threshold at which "
             f"out-of-fold precision reaches {call_precision:.2f} = INR {CALL_COST} / INR {COST_FN}: a human call "
             f"(assumed to cost INR {CALL_COST}) pays for itself once at least one in three called orders would "
             f"otherwise waste a dispatch. That gives **{high:.2f}**. Volumes and costs are measured on the test set.")
    s.append(md_table(table, digits=3))
    s.append("The cost for the low band is the expected cost of the cancellations it lets through (INR 120 each); "
             "for the other bands it is the cost of the action itself. A human reviews every high-band order "
             "before any rider is dispatched, and support staff can override the model in either direction; "
             "overrides are logged and reviewed monthly to recalibrate the bands.")
    return {"high": high, "threshold": threshold, "bands": table}


def static_sections(s):
    s.insert(1, "Generated by `scripts/partE_serving_report.py`. Command outputs (API checks, Docker, gates, log "
                "lines) are pasted verbatim in `docs/verification_log.md`.")
    s.append("## 1. API")
    s.append("`app/main.py` is a FastAPI service with `GET /` (welcome), `GET /health` (`{\"status\": \"ok\"}`), "
             "`GET /info` (model names, versions, request fields, engineered features, assistant settings and the "
             "live metric snapshot), `POST /predict/eta` (`eta_minutes`, `model_version`), `POST /predict/cancel-risk` "
             "(`cancel_probability`, `flag` from the saved threshold, `threshold`, `model_version`) and "
             "`POST /support/ask` (`answer`, `refused`, `sources` and the guardrail decisions: input guard, content "
             "policy, similarity threshold, output guard). Pydantic models validate every body: `items` at least 1, "
             "`weather` restricted to clear / rain / heavy_rain, `city`, `payment_mode` and `promo_used` restricted "
             "to their known values, positive distance and order value. The two pipelines and the threshold are "
             "loaded once in the start-up hook. Both pipelines begin with "
             "`FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`, so the service runs the same "
             "feature code as training, with the training-set restaurant counts stored inside the pickled step and "
             "never recomputed from requests. The request fields follow the leakage register: `prep_time_min` is not "
             "accepted. `tests/api_checks.py` asserts 200s for valid input, 422s for invalid bodies, API = offline "
             "predictions within 1e-9 on five complete test rows, and refusal of an injection attempt.")
    s.append("## 2. Packaging")
    s.append("`requirements.txt` pins every library the code imports. The `Dockerfile` starts from "
             "`python:3.13-slim`, sets `/app` as the working directory, copies and installs `requirements.txt` "
             "before copying the code (so the dependency layer is cached), installs the CPU build of PyTorch "
             "from the PyTorch CPU wheel index (`--extra-index-url`), and starts Uvicorn on 0.0.0.0:8000. "
             "`.dockerignore` keeps the virtual environment, git data, the Chroma store, logs and the local `.env` "
             "out of the image. Inside the container `/support/ask` has no Chroma store until "
             "`scripts/partD_build_index.py` is run; it then returns the refusal string with `refused: true`.")
    s.append("## 3. Release gates")
    s.append(f"`mlops/pipeline_gates.py` runs three gates and exits with status 1 if any fails: a **data-quality "
             "gate** on `data/train.csv` (no missing values after the pipeline's imputation, exactly the expected "
             "31 features, a binary `cancelled`, no constant engineered feature, minority share at least "
             f"{DEFAULT_MIN_MINORITY_SHARE:.0%}); a **model gate** (ETA test RMSE at least 30 percent below the "
             "training-mean baseline; cancel-risk PR-AUC at least twice the positive rate; no NaN probabilities); "
             "and an **output gate** (labels only 0 or 1; every ETA positive). A passing run and a failing run (a "
             "training copy with `distance_km` set to a constant) are in the verification log. The minority-share "
             "threshold is a command-line option because cancellations are naturally rare (about 6.5 percent): a "
             "fixed balance requirement would block every honest release, so the floor only guards against a "
             "broken label feed, and it can be lowered for an even rarer event.")


def main():
    s = ["# Serving, MLOps and responsible AI"]
    static_sections(s)
    lat = latency_section(s)
    drift = drift_section(s)
    fair = fairness_section(s)
    privacy_section(s)
    over = oversight_section(s)
    bands = over["bands"].set_index("band")
    s[2:2] = [
        "## Key findings",
        "\n".join([
            "- **The API behaves exactly like the offline models:** on five complete test orders the served ETA and "
            "cancel probability match the saved pipelines to within 1e-9, because both pipelines carry "
            "`build_features` and the training-set restaurant counts inside them.",
            f"- **It is fast:** over {N_REQUESTS} simulated requests the model work takes {lat['p50']:.1f} ms at the "
            f"median and {lat['p99']:.1f} ms at the 99th percentile, with {lat['errors']} errors.",
            "- **Bad releases are stopped:** the gates pass on the real training data and block a copy with a "
            "constant feature, exiting with status 1 and naming the reason.",
            f"- **Drift is detected where it should be:** no input drifts on the real test set (largest PSI "
            f"{drift['base_max']:.3f}), while the shifted copy flags distance (PSI {drift['distance']:.2f}) and "
            f"weather (PSI {drift['weather']:.2f}) as significant.",
            f"- **Fairness needs watching:** the cancel flag's selection ratio across cities is {fair['ratio']:.2f}, "
            f"below the 0.80 rule of thumb, but each city has only {fair['min_pos']} to {fair['max_pos']} test "
            "cancellations, so the gap is flagged for monitoring rather than treated as proven bias.",
            f"- **Humans stay in the loop for the riskiest orders:** about {bands.loc['high', 'orders per 1,000']:.0f} "
            f"in 1,000 orders (probability at or above {over['high']:.2f}) go to a support call, about "
            f"{bands.loc['medium', 'orders per 1,000']:.0f} get an automatic confirmation, and the rest need no action.",
        ]),
    ]
    s.append("## 7. What a production team would add next")
    s.append("\n".join([
        "- **Measure live accuracy.** The logs deliberately hold no identifiers, so live ETA error and real "
        "cancellation outcomes must be computed inside the order database and exported as aggregates; that "
        "daily job is the missing link between monitoring inputs and monitoring outcomes.",
        "- **Shrink the image.** The container is about 3 GB because the support assistant needs PyTorch and "
        "sentence-transformers; serving the two prediction models from a separate, scikit-learn-only image "
        "would make it a fraction of that and let the two services scale independently.",
        "- **Build the retrieval index inside the image.** Today `/support/ask` refuses inside the container until "
        "the Chroma store is built; running `scripts/partD_build_index.py` during the image build (with the "
        "embedding model downloaded at build time) would make the container self-sufficient.",
        "- **Alert, not just log.** The counters, gauge and latency distribution are computed in process; "
        "exporting them to an alerting system with thresholds (for example P99 above 100 ms or a flagged share "
        "far from 13 percent) would turn them into actual monitoring.",
    ]))
    s.append("Model cards and decision records: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, "
             "`docs/decisions.md`.")
    write_report(REPORT, s)
    print(f"report written to {REPORT}")


if __name__ == "__main__":
    main()
