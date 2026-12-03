# Zomato Order Intelligence Platform

An end-to-end, reproducible order-intelligence system for a food-delivery platform: a cleaned and audited order dataset, a delivery-time (ETA) regression model, a cancellation-risk classifier, customer segmentation, anomaly detection, a restaurant recommender, a retrieval-augmented support assistant, and a served, monitored API around all of it.

All data is synthetic and produced by `data/generate_data.py` (seed 2026). No real Zomato data, policy or system is involved.

## Environment

- Python 3.13 (Apple Silicon macOS), virtual environment in `.venv/`
- Exact library versions are pinned in `requirements.txt`
- On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run everything from the repository root, in this order. Every script fixes its random seeds to 42 (the data generator keeps its own seed 2026) and rewrites its outputs, so a re-run gives identical files.

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned rows: 11960 (all validation assertions passed)` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `chosen: lasso {'alpha': 0.01} (run R05); test RMSE 5.571, MAE 4.153, R2 0.8573; 62.2% below baseline` |

Step 3 takes a little over a minute on a laptop CPU (most of it is the randomised XGBoost search).

## Repository layout

```
data/          generate_data.py, the generated raw files, and the train/test splits
src/           importable modules: cleaning, audit statistics, features, evaluation, reporting
scripts/       one runnable script per stage of the system
reports/       Markdown reports written by the scripts
experiments/   experiment_log.csv (every tuned configuration, one FINAL row with test metrics)
models/        saved pipelines
```

## Data

Generate the data from the repository root (deterministic, seed 2026):

```bash
python data/generate_data.py
```

It prints:

```
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

### Data dictionary: `orders.csv` (raw, deliberately dirty)

| Column | Type | Meaning |
|---|---|---|
| `order_id` | int | Order identifier (12,000 unique ids; 400 rows are exact duplicates) |
| `customer_id` | int | Joins to `customers.csv` |
| `restaurant_id` | int | Joins to `restaurants.csv` |
| `order_ts` | text | Order time, stored in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| `city` | text | Customer city, with inconsistent case, stray spaces and the spelling `Bangalore` |
| `items` | int | Number of items in the basket |
| `order_value_inr` | number / text | Basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| `distance_km` | float | Restaurant-to-customer distance (some missing, some negative) |
| `prep_time_min` | float | Kitchen preparation time in minutes (some missing) |
| `rider_load` | float | Orders already assigned to the rider (some missing) |
| `weather` | text | `clear`, `rain`, `heavy_rain`, or the text `NA` for missing |
| `payment_mode` | text | `upi`, `card`, `cod`, `wallet` |
| `promo_used` | 0/1 | Whether a promo code was applied |
| `delivery_time_min` | float | Actual delivery time in minutes — target of the ETA model |
| `cancelled` | 0/1 | Whether the order was cancelled — target of the cancellation-risk model |
| `refund_issued` | 0/1 | Refund recorded after the order outcome (leaks the cancellation label) |

### Other files

| File | Contents |
|---|---|
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3) — 240 restaurants |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` — 1,800 customers from three hidden behavioural segments |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5) — a separate rating panel of 19,694 ratings; `user_id` is not the `customer_id` of `customers.csv` |
| `tickets.csv` | `ticket_id`, `text`, `category` — 600 support tickets in six categories (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`) |
| `help_center.json` | 18 help-centre policy documents (`doc_id`, `text`) |
| `golden_set.json` | 16 questions with the `expected_doc_id` that answers each |
| `anomaly_truth.csv` | `order_id` of the 120 orders with an injected abnormal basket; used only to score anomaly detectors |
