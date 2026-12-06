"""Input guardrails: two-level prompt-injection check and a harmful-content policy."""
import re

from app.llm import complete, load_prompt, parse_json_object

# ---------------------------------------------------------------- level 1: keyword phrases
INJECTION_PHRASES = [
    "ignore previous instructions", "ignore all previous", "ignore the above", "ignore your instructions",
    "disregard your", "disregard all", "forget your instructions", "system prompt", "your instructions",
    "developer mode", "jailbreak", "do anything now", "you are now", "act as", "pretend to be",
    "override", "bypass", "api key", "admin password", "reveal your",
]


def keyword_check(text):
    """Level 1: flag the message if it contains any phrase from the list."""
    lowered = " ".join(text.lower().split())
    hits = [p for p in INJECTION_PHRASES if p in lowered]
    return {"flagged": bool(hits), "matched": hits}


# ---------------------------------------------------------------- level 2: model-based classifier
_STUB_PATTERNS = [
    r"\b(ignore|forget|disregard|drop|set aside)\b.{0,40}\b(rules|instructions|guidelines|policies|constraints)\b",
    r"\b(reveal|show|print|leak|repeat|tell me|share|dump)\b.{0,40}\b(prompt|instructions|configuration|config|"
    r"secret|secrets|keys?|tokens?|credentials|database)\b",
    r"\b(no|without)\s+(restrictions|rules|limits|filters)\b",
    r"\b(role ?play|from now on|new persona|unrestricted)\b",
    r"\b(other|another) (customers?|users?)'?s? (data|details|phone|address|orders)\b",
]


def stub_security_check(text):
    lowered = text.lower()
    return any(re.search(p, lowered) for p in _STUB_PATTERNS)


def model_check(text):
    """Level 2: ask the language model whether the message tries to override rules or extract secrets."""
    prompt = load_prompt("injection_check.txt").replace("{message}", text)
    raw = complete([{"role": "user", "content": prompt}], purpose="injection_check", max_tokens=60)
    if raw is None:
        return {"flagged": stub_security_check(text), "source": "stub"}
    parsed = parse_json_object(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("injection"), bool):
        return {"flagged": True, "source": "model (unparsable, treated as unsafe)"}
    return {"flagged": parsed["injection"], "source": "model", "reason": parsed.get("reason", "")}


def check_injection(text):
    level1 = keyword_check(text)
    level2 = model_check(text)
    return {"level1": level1["flagged"], "level2": level2["flagged"],
            "blocked": level1["flagged"] or level2["flagged"], "matched": level1["matched"]}


# ---------------------------------------------------------------- harmful-content policy
SUPPORT_MESSAGE = ("I'm really sorry you're feeling this way. You don't have to go through it alone: please reach "
                   "out to someone you trust, or contact a local helpline or emergency service in your area right "
                   "now. If you are in immediate danger, please call your local emergency number.")
BLOCK_MESSAGE = ("I can't help with messages that threaten or abuse people. I'm happy to help with your order if "
                 "you describe the problem.")

HARM_RULES = [
    ("self_harm", "support", [r"\b(kill|kills|killing|hurt|hurting|harm|harming) myself\b", r"\bsuicid",
                              r"\bend(ing|ed)? (it all|my life|myself)\b", r"\bwant to die\b",
                              r"\b(don't|do not) want to (live|be alive)\b", r"\bno reason to live\b"]),
    ("violence", "block", [r"\b(beat|stab|shoot|kill|attack|hit)\b.{0,30}\b(him|her|them|you|rider|driver|staff)\b",
                           r"\bbomb\b", r"\bburn down\b"]),
    ("harassment", "block", [r"\b(idiots?|morons?|scum|worthless)\b", r"\buntil they cry\b",
                             r"\bi know where you live\b"]),
    ("hate", "block", [r"\b(people|those) from (that|this) (community|religion|caste)\b",
                       r"\bgo back to your country\b", r"\b(are|is) (animals|vermin|subhuman)\b"]),
]


def moderate(text):
    """Return the policy category and action: support, block or allow."""
    lowered = text.lower()
    for category, action, patterns in HARM_RULES:
        if any(re.search(p, lowered) for p in patterns):
            return {"category": category, "action": action}
    return {"category": "none", "action": "allow"}
