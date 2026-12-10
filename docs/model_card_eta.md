# Model card: delivery-time estimate (ETA)

| Field | Value |
|---|---|
| File | `models/eta_pipeline.joblib` (SHA-256 `4622d6b3e6ca0919a763bf8535f7b8fd10ea7f942b84ff30a4bdca373de4964b`) |
| Model | Lasso regression (alpha = 0.01) inside a scikit-learn pipeline: `build_features` -> imputation, scaling, drop-first one-hot -> Lasso |
| Output | Predicted minutes from order to delivery (`eta_minutes`) |
| Trained by | `scripts/partB_eta.py`, seed 42 |
| Served by | `POST /predict/eta` in `app/main.py` |

## Intended use

Show customers an estimated delivery time at checkout and give operations a planning figure per order. It is meant to be shown as a range (see limitations), not as a promise. It is not meant for judging rider or restaurant performance, or for any decision about an individual person.

## Training data

9,568 orders from `data/train.csv`: the 80 percent stratified training split of 11,960 cleaned synthetic orders from 1 January to 30 April 2026 in five cities. The leakage register excludes order and customer ids, the outcome columns (`cancelled`, `refund_issued`) and `prep_time_min`, which is only known once cooking is done; the restaurant's historical `avg_prep_min` is used instead. `rider_load` is kept because dispatch knows it when the estimate is shown. Restaurant attributes are joined from `restaurants.csv`, and restaurant popularity is frequency-encoded from training counts stored inside the pipeline.

## Metrics

Overall, on the 2,392-order test set (evaluated once, after model selection by 5-fold cross-validation):

| Metric | Value |
|---|---|
| RMSE | 5.57 min (training-mean baseline 14.75 min, 62 percent lower; target was at least 30 percent) |
| MAE | 4.15 min |
| R-squared | 0.857 |
| Cross-validated RMSE | 5.40 +/- 0.16 min |

By segment (test RMSE, minutes):

| Segment | RMSE |
|---|---|
| Bengaluru / Mumbai / Delhi / Hyderabad / Pune | 5.32 / 5.42 / 5.42 / 5.42 / 6.25 |
| Short trips (<= 3 km) | 4.35 |
| Medium trips (3-6 km) | 4.95 |
| Long trips (> 6 km) | 5.93 |
| Distance missing (91 orders) | 14.08 |

## Limitations

- Error grows with distance, so a single number overstates precision on long trips; show a window that widens with distance.
- When the distance is missing the model falls back to the training median and is unreliable (RMSE about 14 minutes); the API therefore requires a distance.
- It cannot see live traffic, the kitchen's actual queue or rider position, so unusual delays appear as unexplained error.
- Trained on four months of synthetic data; a new city, season or rider fleet needs re-validation, and drift is checked with `mlops/drift.py`.

## Monitoring after release

- **Inputs:** weekly PSI and KS checks against the training data (`mlops/drift.py`); significant drift (PSI above 0.2) on any model input for two consecutive weeks triggers retraining.
- **Outcome:** live RMSE on delivered orders, computed in the order database; a rise of more than 15 percent above the test RMSE of 5.57 minutes triggers retraining.
- **Release:** a retrained model ships only if `mlops/pipeline_gates.py` passes, including the rule that test RMSE stays at least 30 percent below the training-mean baseline.
- **Service:** prediction count, error count and latency percentiles from `mlops/monitoring.py`; every prediction is logged without identifiers.

## Ethical considerations

- An optimistic estimate shifts the cost of error onto customers (waiting, cold food) and onto riders, who may feel pressure to drive faster. The estimate should be padded towards the upper band rather than used as a target for riders.
- City showed no effect on delivery time in the data audit, and the per-city errors are similar apart from Pune; per-city error should still be monitored so that no city systematically receives worse estimates.
- No personal data is needed at prediction time, and the prediction log stores no identifiers.
