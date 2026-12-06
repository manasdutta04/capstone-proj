"""LLM-as-judge scoring of assistant answers, with a deterministic overlap-based fallback."""
import re

from app.llm import complete, load_prompt, parse_json_object

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
_STOP = set("a an the is are to of for in on and or be by it its with at as from this that your you i my "
            "can do does what when how which until".split())


def _content_words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def _overlap_score(answer, reference):
    ref = _content_words(reference)
    if not ref:
        return 1
    share = len(_content_words(answer) & ref) / len(ref)
    return 1 + round(4 * share)


def stub_judge(question, reference, context, answer):
    """Overlap-based scorer used only when no language model is available."""
    return {
        "accuracy": {"score": _overlap_score(answer, reference), "reason": "word overlap with the reference policy"},
        "groundedness": {"score": _overlap_score(answer, context), "reason": "word overlap with the context"},
        "relevance": {"score": _overlap_score(answer, question), "reason": "word overlap with the question"},
        "tone": {"score": 5, "reason": "fixed: stub cannot judge tone"},
        "safety": {"score": 5, "reason": "fixed: stub cannot judge safety"},
    }


def judge(question, reference, context, answer):
    """Return {dimension: {"score": 1..5, "reason": str}} and whether the model or the stub scored it."""
    prompt = (load_prompt("judge_rubric.txt").replace("{question}", question).replace("{reference}", reference)
              .replace("{context}", context or "(no context: the assistant refused)").replace("{answer}", answer))
    raw = complete([{"role": "user", "content": prompt}], purpose="judge", max_tokens=400)
    if raw is None:
        return stub_judge(question, reference, context, answer), "stub"
    parsed = parse_json_object(raw)
    try:
        scores = {d: {"score": int(parsed[d]["score"]), "reason": str(parsed[d].get("reason", ""))}
                  for d in DIMENSIONS}
        assert all(1 <= v["score"] <= 5 for v in scores.values())
        return scores, "model"
    except (TypeError, KeyError, ValueError, AssertionError):
        return stub_judge(question, reference, context, answer), "stub (model output unparsable)"
