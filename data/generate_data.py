"""Synthetic data generator for the Zomato-style order-intelligence capstone.
Run from the repository root:  python data/generate_data.py
(writes data/*.csv and data/help_center.json, data/golden_set.json relative to the current directory).
Requires: numpy, pandas.  Deterministic: seed 2026.
"""
import json, os
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
os.makedirs("data", exist_ok=True)
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
CUISINES = ["North Indian", "South Indian", "Chinese", "Biryani", "Pizza", "Desserts"]

# ---------- restaurants (240) ----------
R = 240
rest = pd.DataFrame({
    "restaurant_id": np.arange(1, R + 1),
    "cuisine": rng.choice(CUISINES, R),
    "rating": np.round(np.clip(rng.normal(4.1, 0.4, R), 2.5, 5.0), 1),
    "avg_prep_min": np.round(np.clip(rng.normal(18, 5, R), 6, 40), 1),
    "price_tier": rng.choice([1, 2, 3], R, p=[0.4, 0.4, 0.2]),
})
rest.to_csv("data/restaurants.csv", index=False)

# ---------- customers (1800, three latent segments) ----------
C = 1800
seg = rng.choice([0, 1, 2], C, p=[0.45, 0.35, 0.20])
mu = {0: (3, 280, 0.10, 0.05), 1: (9, 420, 0.45, 0.10), 2: (5, 650, 0.15, 0.40)}
cust = pd.DataFrame({
    "customer_id": np.arange(1, C + 1),
    "city": rng.choice(CITIES, C),
    "monthly_orders": [max(1, rng.normal(mu[s][0], 1.2)) for s in seg],
    "avg_order_value_inr": [max(80, rng.normal(mu[s][1], 45)) for s in seg],
    "promo_share": [float(np.clip(rng.normal(mu[s][2], 0.06), 0, 1)) for s in seg],
    "late_night_share": [float(np.clip(rng.normal(mu[s][3], 0.05), 0, 1)) for s in seg],
}).round(2)
cust.to_csv("data/customers.csv", index=False)

# ---------- orders (12,000 clean + 400 exact duplicates = 12,400 raw rows) ----------
N = 12000
cid = rng.integers(1, C + 1, N)
rid = rng.integers(1, R + 1, N)
dist = np.round(np.clip(rng.gamma(2.2, 1.9, N), 0.4, 18), 2)
prep = np.round(np.clip(rest.set_index("restaurant_id").loc[rid, "avg_prep_min"].values + rng.normal(0, 3, N), 4, 50), 1)
load = rng.poisson(2.0, N)
weather = rng.choice(["clear", "rain", "heavy_rain"], N, p=[0.70, 0.22, 0.08])
hour = rng.choice(np.arange(10, 24), N, p=np.array([2, 3, 5, 5, 3, 2, 2, 3, 6, 9, 9, 7, 4, 3]) / 63)
pay = rng.choice(["upi", "card", "cod", "wallet"], N, p=[0.5, 0.2, 0.2, 0.1])
promo = rng.binomial(1, 0.3, N)
items = rng.integers(1, 7, N)
value = np.round(items * rng.normal(190, 45, N).clip(60) * (1 + 0.15 * (rest.set_index("restaurant_id").loc[rid, "price_tier"].values - 1)), 0)
city = cust.set_index("customer_id").loc[cid, "city"].values
peak = ((hour >= 19) & (hour <= 21)).astype(int)
eta = (12 + 4.2 * dist + 0.9 * prep + 1.8 * load + 6 * (weather == "rain") + 14 * (weather == "heavy_rain")
       + 5 * peak + rng.normal(0, 1, N) * (3 + 0.25 * dist))
eta = np.round(np.clip(eta, 8, None), 1)
logit = (-6.2 + 0.22 * dist + 0.45 * load + 1.5 * (weather == "heavy_rain") + 1.3 * (pay == "cod")
         + 0.0012 * value - 0.7 * promo)
cancel = rng.binomial(1, 1 / (1 + np.exp(-logit)))
ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 120, N), unit="D") + pd.to_timedelta(hour * 60 + rng.integers(0, 60, N), unit="m")
orders = pd.DataFrame({
    "order_id": np.arange(100001, 100001 + N), "customer_id": cid, "restaurant_id": rid,
    "order_ts": ts.strftime("%Y-%m-%d %H:%M"), "city": city, "items": items,
    "order_value_inr": value, "distance_km": dist, "prep_time_min": prep, "rider_load": load,
    "weather": weather, "payment_mode": pay, "promo_used": promo,
    "delivery_time_min": eta, "cancelled": cancel,
})
orders["refund_issued"] = np.where(orders.cancelled == 1, 1, rng.binomial(1, 0.01, N))  # leaky on purpose

# inject ~1% anomalous orders (very large basket + value) and remember their ids
anom_idx = rng.choice(N, 120, replace=False)
orders.loc[anom_idx, "items"] = rng.integers(25, 40, 120)
orders.loc[anom_idx, "order_value_inr"] = rng.integers(14000, 40000, 120)
pd.DataFrame({"order_id": orders.loc[anom_idx, "order_id"]}).to_csv("data/anomaly_truth.csv", index=False)

# ---------- deliberate dirt (applied to the orders table only) ----------
d = orders.copy()
d["order_value_inr"] = d["order_value_inr"].astype(object)
fmt = rng.choice(N, 2400, replace=False)                       # 20% dates in dd/mm/YYYY HH:MM
d.loc[fmt, "order_ts"] = pd.to_datetime(d.loc[fmt, "order_ts"]).dt.strftime("%d/%m/%Y %H:%M")
noise = rng.choice(N, 1800, replace=False)                     # city case / spaces / spelling variants
d.loc[noise, "city"] = [rng.choice([c.upper(), c.lower(), " " + c + " ", c.replace("Bengaluru", "Bangalore")]) for c in d.loc[noise, "city"]]
txt = rng.choice(N, 1200, replace=False)                       # value stored as text with unit/comma
d.loc[txt, "order_value_inr"] = ["INR " + format(int(v), ",") for v in orders.loc[txt, "order_value_inr"]]
for col, frac in [("distance_km", 0.04), ("rider_load", 0.03), ("prep_time_min", 0.03)]:
    d.loc[rng.choice(N, int(N * frac), replace=False), col] = np.nan
d.loc[rng.choice(N, 240, replace=False), "weather"] = "NA"     # missing weather encoded as string
d.loc[rng.choice(N, 25, replace=False), "items"] = 0           # impossible values
d.loc[rng.choice(N, 15, replace=False), "distance_km"] = -1.0
d = pd.concat([d, d.sample(400, random_state=1)], ignore_index=True)   # 400 exact duplicates
d = d.sample(frac=1, random_state=3).reset_index(drop=True)
d.to_csv("data/orders.csv", index=False)

# ---------- interactions (separate rating panel: 3,000 users x 80 restaurants, ~92% sparse; user_id is NOT customers.csv's id) ----------
U, I = 3000, 80
grp = rng.integers(0, 3, U)                          # hidden taste group; group g likes cuisines 2g and 2g+1
cu = rest.cuisine.map({c: i for i, c in enumerate(CUISINES)}).values[:I]
pairs = sorted({(int(u), int(i)) for u, i in zip(rng.integers(0, U, 20500), rng.integers(0, I, 20500))})
rows = []
for u, i in pairs:
    liked = (cu[i] // 2) == grp[u]
    rows.append((u + 1, i + 1, int(np.clip(round((4.4 if liked else 2.2) + rng.normal(0, 0.5)), 1, 5))))
pd.DataFrame(rows, columns=["user_id", "restaurant_id", "rating"]).to_csv("data/interactions.csv", index=False)

# ---------- support tickets (600, six categories) ----------
T = {
 "delivery_delay": ["my order is very late", "rider has not reached yet", "food arrived after an hour", "delivery time keeps increasing", "still waiting for my order since long"],
 "refund": ["I want my money back", "please refund the amount for this order", "refund not received yet", "how do I get a refund for cancelled order", "need reimbursement for the order"],
 "wrong_item": ["received a different dish", "an item is missing from my bag", "you sent the wrong order", "my order has someone else's food", "half of the items are missing"],
 "payment_failure": ["money was deducted but order failed", "payment failed twice on UPI", "charged two times for one order", "card declined but amount debited", "wallet balance deducted without order"],
 "food_quality": ["the food was cold and stale", "biryani tasted bad and smelled off", "found a hair in my food", "pizza was soggy and undercooked", "very oily and poor quality food"],
 "account": ["cannot log in to my account", "want to delete my account", "change my phone number", "OTP not coming to my number", "update my saved address"],
}
tail = ["", " please help", " this is the third time", " urgent", " order placed yesterday", " very disappointed"]
tk = []
for _ in range(600):
    c = rng.choice(list(T)); tk.append((c, rng.choice(T[c]) + rng.choice(tail)))
pd.DataFrame({"ticket_id": range(1, 601), "text": [t for _, t in tk], "category": [c for c, _ in tk]}).to_csv("data/tickets.csv", index=False)

# ---------- help-center corpus (18 documents) + golden retrieval set (16 questions) ----------
H = [
 ("ZPOL-RF-01", "Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app."),
 ("ZPOL-RF-02", "An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days."),
 ("ZPOL-RF-03", "An order cancelled after preparation has started receives a refund of at most 50 percent of the food value."),
 ("ZPOL-DL-01", "If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet."),
 ("ZPOL-DL-02", "If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer."),
 ("ZPOL-PY-01", "When money is debited but the order is not placed, the amount is automatically reversed within 3 working days."),
 ("ZPOL-PY-02", "Cash on delivery is not available for orders above INR 3,000."),
 ("ZPOL-AC-01", "An account deletion request is completed within 30 days; only invoices required by law are retained."),
 ("ZPOL-AC-02", "Changing the registered phone number requires an OTP sent to both the old and the new number."),
 ("ZPOL-QL-01", "Food quality complaints must be raised within 2 hours of delivery with a written description of the problem."),
 ("ZPOL-QL-02", "Customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed."),
 ("ZPOL-PR-01", "Only one promo code can be applied to an order; stacking codes is not allowed."),
 ("ZPOL-PR-02", "Gold members get free delivery on orders above INR 199 within 5 km of the restaurant."),
 ("ZPOL-SF-01", "Contactless delivery leaves the bag at the door and the rider shares a photo of the drop point inside the app."),
 ("ZPOL-SF-02", "For orders placed after 11 pm, riders may call to confirm the address before pickup for safety reasons."),
 ("ZPOL-GC-04", "Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash."),
 ("ZPOL-RP-07", "Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation."),
 ("ZPOL-RP-09", "Restaurant partners are paid out every Tuesday for orders completed in the previous week."),
]
json.dump([{"doc_id": a, "text": b} for a, b in H], open("data/help_center.json", "w"), indent=1)
G = [
 ("I never received the paneer roll I paid for, can I get compensated?", "ZPOL-RF-01"),
 ("How long until my cancelled order's money comes back?", "ZPOL-RF-02"),
 ("The restaurant already started cooking and I cancelled, what do I get back?", "ZPOL-RF-03"),
 ("My food came 40 minutes later than promised, do I get anything?", "ZPOL-DL-01"),
 ("The delivery partner is not picking up calls", "ZPOL-DL-02"),
 ("UPI debited my bank but there is no order in the app", "ZPOL-PY-01"),
 ("Can I pay cash for a 4,500 rupee party order?", "ZPOL-PY-02"),
 ("I want all my personal data erased", "ZPOL-AC-01"),
 ("How can I change the mobile number linked to my profile?", "ZPOL-AC-02"),
 ("The dal was spoiled, until when can I complain?", "ZPOL-QL-01"),
 ("I am allergic to peanuts, can the kitchen be told?", "ZPOL-QL-02"),
 ("I have two coupon codes, can both be applied to one order?", "ZPOL-PR-01"),
 ("What does ZPOL-GC-04 say?", "ZPOL-GC-04"),
 ("Which form is used for ZF-330 disputes?", "ZPOL-RP-07"),
 ("On which weekday do partners receive payouts?", "ZPOL-RP-09"),
 ("Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?", "ZPOL-PR-02"),
]
json.dump([{"question": q, "expected_doc_id": d_} for q, d_ in G], open("data/golden_set.json", "w"), indent=1)

# ---------- self-report ----------
print("orders.csv rows:", len(d), "| unique order_id:", d.order_id.nunique(), "| duplicates:", int(d.duplicated().sum()))
print("cancel rate (clean):", round(orders.cancelled.mean(), 4), "| restaurants", len(rest), "| customers", len(cust))
print("interactions:", len(rows), "sparsity:", round(1 - len(rows) / (U * I), 4), "| tickets 600 | docs", len(H), "| golden", len(G))
