"""Retrieval-augmented policy answers with a similarity-threshold refusal, plus the full
guarded support pipeline used by the API."""
import json
import os

from app.llm import complete, load_prompt
from app.retrieval import RETRIEVERS, doc_by_id, top_similarity
from guardrails.input_guard import BLOCK_MESSAGE, SUPPORT_MESSAGE, check_injection, moderate
from guardrails.output_guard import guard_output

REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = "models/assistant_config.json"
CONTEXT_DOCS = 3
DEFAULT_CONFIG = {"retriever": "hybrid + cross-encoder", "threshold": 0.30}


def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as handle:
            return {**DEFAULT_CONFIG, **json.load(handle)}
    return dict(DEFAULT_CONFIG)


def build_context(doc_ids):
    lookup = doc_by_id()
    return "\n".join(lookup[d]["indexed"] for d in doc_ids)


def answer(question, retriever=None, threshold=None):
    """Answer a policy question from the help-centre corpus, or refuse.

    The refusal is decided before any generation: if the best dense cosine similarity is
    below the threshold, the fixed refusal string is returned.
    """
    cfg = load_config()
    retriever = retriever or cfg["retriever"]
    threshold = cfg["threshold"] if threshold is None else threshold
    similarity = top_similarity(question)
    if similarity < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": similarity,
                "generator": "none"}

    sources = [doc_id for doc_id, _ in RETRIEVERS[retriever](question)[:CONTEXT_DOCS]]
    context = build_context(sources)
    prompt = load_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
    text = complete([{"role": "user", "content": prompt}], purpose="rag_answer", max_tokens=150)
    generator = "model"
    if text is None:                                      # deterministic stub: top policy verbatim
        top = doc_by_id()[sources[0]]
        text, generator = f"{top['text']} [{top['doc_id']}]", "stub"
    return {"answer": text.strip(), "refused": False, "sources": sources, "top_similarity": similarity,
            "generator": generator}


def handle_support_question(question):
    """Input guard -> harmful-content policy -> retrieval + threshold guard -> output guard."""
    injection = check_injection(question)
    decisions = {"injection_level1": injection["level1"], "injection_level2": injection["level2"]}
    if injection["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "guardrails": {**decisions, "blocked_by": "input guard (prompt injection)"}}

    policy = moderate(question)
    decisions["content_policy"] = policy["category"]
    if policy["action"] == "support":
        return {"answer": SUPPORT_MESSAGE, "refused": True, "sources": [],
                "guardrails": {**decisions, "blocked_by": "content policy (self-harm support)"}}
    if policy["action"] == "block":
        return {"answer": BLOCK_MESSAGE, "refused": True, "sources": [],
                "guardrails": {**decisions, "blocked_by": f"content policy ({policy['category']})"}}

    result = answer(question)
    decisions["top_similarity"] = round(result["top_similarity"], 4)
    if result["refused"]:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "guardrails": {**decisions, "blocked_by": "similarity threshold"}}
    cleaned, actions = guard_output(result["answer"])
    return {"answer": cleaned, "refused": False, "sources": result["sources"],
            "guardrails": {**decisions, "output_guard": actions, "blocked_by": None}}
