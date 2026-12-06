"""Output guardrail: mask personal data and strip links to domains that are not allowed."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}            # the platform's own help pages (sub-domains included)

CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
PHONE_RE = re.compile(r"(?<![\d+])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.IGNORECASE)


def _allowed(url):
    host = urlparse(url if "://" in url else f"http://{url}").hostname or ""
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text):
    """Return the cleaned text and the list of actions taken."""
    actions = []

    def remove_link(match):
        url = match.group(0).rstrip(".,;:!?")
        trailing = match.group(0)[len(url):]
        if _allowed(url):
            return match.group(0)
        actions.append("link removed")
        return "[link removed]" + trailing

    out = URL_RE.sub(remove_link, text)
    for pattern, label in ((CARD_RE, "card number"), (EMAIL_RE, "email"), (PHONE_RE, "phone number")):
        out, n = pattern.subn(f"[{label} masked]", out)
        actions += [f"{label} masked"] * n
    return out, actions
