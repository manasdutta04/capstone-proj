# Zomato Order Intelligence Platform

An end-to-end, reproducible order-intelligence system for a food-delivery platform: a cleaned and audited order dataset, a delivery-time (ETA) regression model, a cancellation-risk classifier, customer segmentation, anomaly detection, a restaurant recommender, a retrieval-augmented support assistant, and a served, monitored API around all of it.

All data is synthetic and produced by `data/generate_data.py` (seed 2026). No real Zomato data, policy or system is involved.

## Environment

- Python 3.13.5 (Apple Silicon macOS), virtual environment in `.venv/`; PyTorch is the standard CPU build. The brief suggests Python 3.11 or 3.12; this project was built and verified on 3.13 with the exact versions pinned in `requirements.txt`, and the Docker image uses the matching `python:3.13-slim` base. The 3.12 path has not been run.
- Exact library versions are pinned in `requirements.txt`
- On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Choices for the support assistant

| Need | What this project uses | Notes |
|---|---|---|
| Language model (triage, answers, injection check, judge) | Two interchangeable backends, chosen with `LLM_BACKEND`: **`groq`** (default, used for the reported results): `qwen/qwen3.8-27b` (open-weight) through the Groq API, temperature 0, reasoning off. **`local`**: `Qwen/Qwen2.5-0.5B-Instruct` run on CPU with Hugging Face transformers, greedy decoding (`do_sample=False`), free and offline after a one-time ~1 GB download, no key needed | The Groq key is read from the `GROQ_API_KEY` environment variable or a local `.env` file, which is git-ignored and never committed. Each backend caches its responses (`experiments/llm_responses.json` for Groq, `experiments/llm_responses_local.json` for the local model), so the scripts reproduce the reported numbers **without a key or a download**. With neither a live backend nor a cached response, deterministic stubs with the same function signatures take over (keyword triage, top policy returned verbatim, overlap-based judge). `LLM_MODE=offline` forces cache/stub only. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d), run locally | Downloaded once from the Hugging Face hub |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, run locally | Downloaded once from the Hugging Face hub |
| Vector store | ChromaDB, in-process, persisted to `chroma_store/` (git-ignored) | Rebuilt by `scripts/partD_build_index.py` |
| BM25 | `rank-bm25` (`BM25Okapi`) | Letters-and-digits tokeniser |

To use your own Groq key: `echo 'GROQ_API_KEY=...' > .env` in the repository root. To use the free local model instead, prefix any command with `LLM_BACKEND=local`, for example `LLM_BACKEND=local PYTHONPATH=. python scripts/partD_support_assistant.py`.

## Reproducing the results

Run everything from the repository root, in this order. Every script fixes its random seeds to 42 (the data generator keeps its own seed 2026) and rewrites its outputs, so a re-run gives identical files; the only exception is the latency table in the serving report, because timings vary from run to run.

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned rows: 11960 (all validation assertions passed)` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `chosen: lasso {'alpha': 0.01} (run R05); test RMSE 5.571, MAE 4.153, R2 0.8573; 62.2% below baseline` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `test cost per 1,000 orders: 5330.3 INR at 0.13 vs 7274.2 INR at 0.50` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `trained 21 epochs; best validation PR-AUC 0.2556 at epoch 13` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `recommender sparsity 0.9179; held-out RMSE global mean 1.1751, item-based 1.0055` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `collection 'help_center' in chroma_store/ holds 18 documents` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `LLM calls: cache 262, groq 0, stub 0` (with the committed cache; best retriever hybrid + cross-encoder, refusal threshold 0.30) |
| 8b | `LLM_BACKEND=local PYTHONPATH=. python scripts/partD_support_assistant.py` | `LLM calls: cache 260, local 0, stub 0` (optional: the same evaluation with the free local model, written to `reports/partD_support_assistant_local.md`) |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 10 | `PYTHONPATH=. python -m mlops.pipeline_gates` | `ALL GATES PASSED` (exit status 0) |
| 11 | `PYTHONPATH=. python scripts/partE_serving_report.py` | `drift: max PSI test 0.0031; shifted distance_km PSI 4.8945` |
| 12 | `PYTHONPATH=. python scripts/partE_verification_log.py` | `verification log written to docs/verification_log.md` (needs Docker running) |

Step 3 takes a little over a minute on a laptop CPU (most of it is the randomised XGBoost search); the others finish in seconds. Step 5 reads the fitted preprocessing from the model saved by step 4, so run them in order. Steps 7 and 8 download the two small Hugging Face models on first use; step 8 needs no API key because every language-model response is cached.

## Reproducibility check

On 11 December 2026 the repository was cloned fresh from GitHub into an empty folder, with no `.env` file and `LLM_MODE=offline` (no API calls), and steps 1 to 11 above were run in order:

| Check | Result |
|---|---|
| Every script | exit status 0 |
| `tests/api_checks.py` | `ALL API CHECKS PASSED` |
| `mlops.pipeline_gates` | `ALL GATES PASSED` |
| Language-model calls | all 262 served from the committed cache; none sent to an API |
| Committed outputs (data splits, models, experiment log, reports) | regenerated byte-for-byte identical, except the latency timings in the serving report |

## Where to find what

| Topic | File |
|---|---|
| Data cleaning, split, imputation, hypothesis tests | `reports/partA_data_audit.md` |
| Delivery-time model, experiment log | `reports/partB_eta_model.md`, `experiments/experiment_log.csv` |
| Cancellation-risk model, threshold by cost, SHAP | `reports/partB_cancel_risk.md` |
| Neural-network challenger | `reports/partB_neural_challenger.md` |
| Segments, abnormal baskets, recommender | `reports/partC_customer_intelligence.md` |
| Support assistant: triage, retrieval, guardrails, judge | `reports/partD_support_assistant.md` |
| The same evaluation with the free local model | `reports/partD_support_assistant_local.md` |
| API, gates, monitoring, drift, fairness, privacy, oversight | `reports/partE_serving_and_responsible_ai.md` |
| Command outputs pasted verbatim (API checks, gates, Docker, log lines) | `docs/verification_log.md` |
| Model cards, decision records, risk register | `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md` |

Every report opens with a short key-findings summary and ends with what the results mean for the business or what to improve next.

## Running the API

For a new engineer, after the setup above and steps 1 to 7 (so the models and the Chroma store exist):

```bash
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

FastAPI serves its interactive schema at the `/docs` path of the running server. A quick check:

```bash
curl -s http://localhost:8000/health
```

```bash
curl -s -X POST http://localhost:8000/predict/cancel-risk -H 'Content-Type: application/json' -d '{"restaurant_id": 17, "order_ts": "2026-03-14 19:30", "city": "Pune", "items": 3, "order_value_inr": 640, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "cod", "promo_used": 0}'
```

| Endpoint | Returns |
|---|---|
| `GET /`, `GET /health`, `GET /info` | welcome message; `{"status": "ok"}`; model names, versions, feature lists and live metrics |
| `POST /predict/eta` | `eta_minutes`, `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag` (threshold 0.13), `threshold`, `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources`, `guardrails` |

With Docker (Docker Engine was available and used for this project; the image installs the CPU build of PyTorch):

```bash
docker build -t order-intelligence-api .
```

```bash
docker run -p 8000:8000 order-intelligence-api
```

### Optional web interface (Streamlit)

`app/streamlit_app.py` is a small front end over the same API: an order form that returns the delivery-time estimate and the cancellation risk with its recommended action, a chat with the support assistant showing sources and guardrail decisions, the model-selection results, and live service metrics. It only calls the API, so it shows exactly what the API returns. With the API running, start it in a second terminal:

```bash
streamlit run app/streamlit_app.py
```

It opens on port 8501 and reads the API address from `API_URL` (default `http://localhost:8000`). It is not deployed anywhere.

Every prediction is logged as one JSON line to `logs/predictions.jsonl` (git-ignored, no request bodies or identifiers).

## Repository layout

```
data/          generate_data.py, the generated raw files, and the train/test splits
src/           importable modules: cleaning, audit statistics, features, evaluation, classification,
               neural network, segmentation, anomaly detection, recommender, reporting
app/           FastAPI service (main.py), optional Streamlit UI (streamlit_app.py), and the support
               assistant: language-model client (Groq or local Qwen), triage, retrieval, answers, judge
guardrails/    input guard (prompt injection, harmful content) and output guard (personal data, links)
prompts/       prompt templates: triage (zero-shot, few-shot), grounded answer, judge rubric, injection check
mlops/         release gates, monitoring (counters, gauge, latency) and drift detection (KS, PSI)
tests/         api_checks.py: end-to-end API checks with FastAPI's test client
docs/          verification log, model cards, decision records and risk register
Dockerfile     slim Python image serving the API with Uvicorn on port 8000
scripts/       one runnable script per stage of the system
reports/       Markdown reports written by the scripts
experiments/   experiment_log.csv (every tuned configuration, one FINAL row with test metrics),
               llm_responses.json and llm_responses_local.json (cached model responses), human_grades.json (manual answer grades)
models/        saved pipelines, the cancellation threshold, the neural-network weights and the
               assistant configuration (retriever and refusal threshold)
```

## Results at a glance

| Model | Held-out result |
|---|---|
| Delivery-time estimate (Lasso) | test RMSE 5.57 min vs 14.75 for the training-mean baseline (62% lower) |
| Cancellation risk (logistic regression, threshold 0.13 chosen by cost) | test PR-AUC 0.328; INR 5,330 per 1,000 orders vs 7,274 at the default 0.5 threshold |
| Neural-network challenger (PyTorch, 64-32) | test PR-AUC 0.270, INR 5,600 per 1,000 orders: not served |
| Customer segments (K-Means) | 3 segments; elbow and Dunn index agree |
| Abnormal baskets | z-score rule F1 1.00, isolation forest F1 0.975 |
| Item-based recommender | held-out RMSE 1.006 vs 1.175 for the global mean |
| Ticket triage (Qwen, zero-shot and few-shot) | accuracy 1.00 on 100 tickets, no invalid outputs |
| Policy retrieval (hybrid + cross-encoder) | Hit Rate @3 0.875, MRR 0.863 on 16 golden questions |
| Refusal guardrail (threshold 0.30) | 16/16 golden answered, 5/8 out-of-scope refused |
| Prompt-injection guard (keywords + model) | recall 1.00, precision 0.91 on 20 prompts |
| Answer quality (LLM judge) | mean accuracy 4.19 / 5, groundedness 5.00 / 5 |
| API vs offline predictions | identical within 1e-9 on five test orders; P99 latency of a few milliseconds in the endpoint (timings vary between runs) |
| Drift | no input drifts on the test set; the shifted copy shows significant drift in distance (PSI 4.89) and weather (0.23) |
| Fairness by city (cancel flag) | selection ratio 0.66, below 0.80 and flagged; small per-city samples |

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
