"""Prompt-engineered ticket triage with output validation."""
import re

from app.llm import complete, load_prompt, parse_json_object

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# Deterministic fallback used only when no language model is available.
_STUB_RULES = [
    ("payment_failure", r"deduct|debit|charged|declin|payment|upi|wallet"),
    ("account", r"log ?in|otp|account|phone number|address"),
    ("refund", r"refund|money back|reimburse"),
    ("wrong_item", r"wrong|missing|different|someone else"),
    ("food_quality", r"cold|stale|tasted|smell|hair|soggy|undercooked|oily|quality"),
    ("delivery_delay", r"late|waiting|not reached|arrived after|delivery time"),
]


def stub_classify(text):
    lowered = text.lower()
    for label, pattern in _STUB_RULES:
        if re.search(pattern, lowered):
            return label
    return "delivery_delay"


def classify_ticket(text, prompt):
    """Classify one ticket with a prompt template containing a {ticket} slot.

    Returns (label, raw_output). label is None when the output is unparsable JSON or the
    category is not one of the six allowed labels; the caller counts those as errors.
    """
    filled = prompt.replace("{ticket}", text)
    raw = complete([{"role": "user", "content": filled}], purpose="triage", max_tokens=20)
    if raw is None:
        label = stub_classify(text)
        return label, f'{{"category": "{label}"}} (stub)'
    parsed = parse_json_object(raw)
    label = parsed.get("category") if isinstance(parsed, dict) else None
    return (label if label in LABELS else None), raw


def load_triage_prompts():
    return {"zero-shot": load_prompt("triage_zero_shot.txt"), "few-shot": load_prompt("triage_few_shot.txt")}
