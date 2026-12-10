# Model card: cancellation risk

| Field | Value |
|---|---|
| File | `models/cancel_pipeline.joblib` (SHA-256 `2a0f890362148763ffc6ff1832a13240a1c7df26b198070171c7bc8080e825b3`) and `models/cancel_threshold.json` |
| Model | Logistic regression (scikit-learn defaults) inside a pipeline: `build_features` -> imputation, scaling, drop-first one-hot -> logistic regression |
| Decision threshold | 0.13, chosen by business cost on training out-of-fold predictions (missed cancellation INR 120, unnecessary call INR 15) |
| Output | `cancel_probability` and a 0/1 `flag` |
| Trained by | `scripts/partB_cancel.py`, seed 42 |
| Served by | `POST /predict/cancel-risk` in `app/main.py` |

## Intended use

Flag orders at placement time that are likely to be cancelled, so operations can send a confirmation message or, for the riskiest orders, have a person call before a rider is dispatched (see the oversight bands in `reports/partE_serving_and_responsible_ai.md`). It supports operations staff; it must not be used to refuse orders, change prices or restrict payment options for a customer.

## Training data

The same 9,568 training orders as the ETA model, with a positive rate of 6.5 percent. `refund_issued` and `delivery_time_min` are excluded because they are recorded after the outcome (with them a plain logistic regression reaches a meaningless test ROC-AUC of 0.998). `prep_time_min` is excluded and `rider_load` kept, matching the ETA leakage register.

## Metrics

Model choice: five approaches compared with stratified 5-fold cross-validation; the default logistic regression had the highest mean PR-AUC (0.260, fold standard deviation 0.034), a near tie with class-weighted logistic regression and the random forest. A PyTorch network was also tested and did worse (test PR-AUC 0.270).

Test set (2,392 orders, 157 cancellations):

| Metric | Value |
|---|---|
| PR-AUC | 0.328 (no-skill level 0.066) |
| ROC-AUC | 0.806 |
| At threshold 0.13: recall / precision | 0.503 / 0.259 |
| Cost per 1,000 orders at 0.13 | INR 5,330 (INR 7,274 at the default 0.5; INR 7,876 if nothing is flagged) |

By city at threshold 0.13 (test set):

| City | Selection rate | True-positive rate | Precision |
|---|---|---|---|
| Bengaluru | 0.127 | 0.39 | 0.20 |
| Mumbai | 0.162 | 0.62 | 0.21 |
| Delhi | 0.107 | 0.44 | 0.23 |
| Hyderabad | 0.127 | 0.62 | 0.33 |
| Pune | 0.110 | 0.46 | 0.37 |

The selection ratio (0.66) is below the 0.80 rule of thumb; each city has only 25 to 41 test cancellations, so these rates are noisy.

## Limitations

- Half of all cancellations are still missed at the chosen threshold; the signals available at order time explain only part of the risk.
- Precision is about one in four: most flagged orders would have completed. This is acceptable only because the action (a confirmation message) is cheap and harmless.
- The threshold depends on the two cost figures; if the cost of a wasted dispatch or of a call changes, the threshold must be re-derived from the sweep.
- Probabilities come from a model trained on synthetic data over four months and must be recalibrated on live data.

## Monitoring after release

- **Flag rate:** the gauge in `mlops/monitoring.py` tracks the share of the last 100 predictions that were flagged; on the test set about 13 percent of orders are flagged, so a sustained move far from that level means the inputs or the model have changed.
- **Inputs:** weekly PSI and KS drift checks on the order-time inputs, with the same retraining rule as the delivery-time model.
- **Outcome and fairness:** monthly recall, precision and cost per 1,000 orders on settled orders, and the per-city selection and true-positive rates, computed in the order database because the prediction log holds no identifiers.
- **Threshold:** re-derived from the cost sweep whenever the cost of a wasted dispatch (INR 120) or of a confirmation call (INR 15) changes.

## Ethical considerations

- Cash on delivery raises the predicted risk. Cash users may include customers without cards or bank access, so a flag must never lead to blocking cash payment or to worse service for these customers; the permitted action is a courtesy confirmation.
- Selection rates differ between cities (ratio 0.66); per-city true-positive rates are monitored monthly, with a per-city threshold as the documented mitigation if a gap persists.
- Every high-risk flag passes through a human before any action that affects the customer, and staff can override the model.
- No identifiers are stored in the prediction log.
