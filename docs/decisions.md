# Decision records

## DR-1: Exclude `prep_time_min`, keep `rider_load`

- **Context.** Both columns influence delivery time and cancellation. The models are used at the moment an order is placed, so a feature is only legitimate if its value is known then.
- **Decision.** `prep_time_min` is the kitchen's measured preparation time, known only after cooking, so it is excluded from every model; the restaurant's historical `avg_prep_min` stands in for it. `rider_load` comes from the dispatch system in real time and is kept. The API's request schema follows the same list.
- **Consequence.** ETA error is somewhat higher than it would be with the leaked column (test RMSE 5.57 minutes), but the offline metric now reflects what the service can achieve. Drift monitoring still tracks `prep_time_min` as a data input.

## DR-2: Choose the cancellation threshold by business cost, not at 0.5

- **Context.** Cancellations are 6.5 percent of orders. A missed cancellation costs INR 120 and an unnecessary confirmation call INR 15, so the two errors are far from symmetric.
- **Decision.** Sweep thresholds from 0.05 to 0.95 on out-of-fold training predictions and keep the cheapest: 0.13. The test set is used only to report the result.
- **Consequence.** Test cost falls from INR 7,274 to INR 5,330 per 1,000 orders and recall rises from 8 percent to 50 percent, at the price of many more confirmation calls (about 13 percent of orders are flagged). The threshold must be re-derived whenever either cost changes.

## DR-3: Serve the logistic regression, not the neural network or the tree ensembles

- **Context.** Five classical approaches finished within one fold standard deviation of each other on cross-validated PR-AUC, and a PyTorch network was trained as a challenger.
- **Decision.** Serve the default logistic regression, the top approach by the stated criterion (mean CV PR-AUC).
- **Consequence.** The served model is small (3.4 KB), explainable coefficient by coefficient, and needs no PyTorch at serving time; the network (test PR-AUC 0.270 against 0.328, and more expensive per 1,000 orders) is kept only as a documented experiment.

## DR-4: Default to a hosted open-weight model through Groq, keep a free local model as an alternative

- **Context.** The support assistant needs a language model for triage, answers, the injection check and the judge. A small local model was possible, but a hosted open-weight model gives better answers; the project must still be reproducible by someone without an API key.
- **Decision.** By default, use `qwen/qwen3.8-27b` through the Groq API at temperature 0, reading the key from a git-ignored `.env`. Also support the free path the brief describes: `LLM_BACKEND=local` runs `Qwen/Qwen2.5-0.5B-Instruct` on CPU with transformers and greedy decoding. Each backend stores its responses in its own cache file, and without a live backend or a cached response, deterministic stubs with the same signatures take over.
- **Consequence.** Every reported number reproduces offline from the caches, for both backends. The local model needs no key but is weaker: its zero-shot triage accuracy is 0.57 against 1.00 for the hosted model, and its injection classifier is far less precise (see `reports/partD_support_assistant_local.md`), so the hosted model stays the default. Caches must be regenerated whenever a prompt changes.

## DR-5: Refuse below a dense-similarity threshold of 0.30

- **Context.** The assistant must not invent policies for questions the help centre does not cover.
- **Decision.** Before any generation, refuse with the fixed message when the best dense cosine similarity is below 0.30, the threshold with the best combined rate over 16 golden and 8 out-of-scope questions.
- **Consequence.** All golden questions are answered and all far-domain questions are refused, but three near-domain questions pass the gate and rely on the prompt's "say you do not know" instruction.

## Risk register

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Input drift (new city, rain season, longer trips) degrades both models | Medium | High | Weekly PSI and KS checks; retraining rule in the serving report; release only through the gates | ML engineer |
| Cancellation flags lead to unfair treatment of cash-on-delivery customers | Medium | High | Only courtesy actions allowed; human review for the high band; monthly fairness review by city | Operations lead |
| Optimistic ETAs pressure riders to speed | Medium | High | Show a range padded towards the upper band; ETA is never a rider target | Product manager |
| Prompt injection or abusive input reaches the assistant | Medium | Medium | Two-level input guard, content policy, output guard; injection test set re-run on every prompt change | ML engineer |
| Assistant answers with an unrelated or invented policy | Medium | Medium | Similarity threshold, grounded prompt with citations, LLM judge and component-wise failure table | ML engineer |
| Personal data leaks into logs or answers | Low | High | No identifiers or request bodies in logs; output guard masks emails, phones and card numbers | Data protection officer |
| A tampered model file executes code when loaded | Low | High | Load only files produced by the training scripts; SHA-256 hashes recorded in the reports and model cards | ML engineer |
| Groq API unavailable or its model retired | Medium | Medium | Switch to the local model with `LLM_BACKEND=local`; response caches and stubs keep the system working; model name configurable via `GROQ_MODEL` | ML engineer |
