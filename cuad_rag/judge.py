"""LLM judges. Use a different model from the generator where possible (self-preference bias).

faithfulness : is every claim in the answer supported by the retrieved excerpts? (independent of whether it is *true*)
correctness  : does the answer agree with CUAD's expert-annotated clause text? (independent of the excerpts)
Both come from a single judge call to halve request volume (free-tier API limits).
"""
from __future__ import annotations

import json
import re

JUDGE_SYSTEM = """You are a strict legal fact-checker doing two independent checks on an ANSWER about a contract.

CHECK 1 - faithfulness to the excerpts. You get numbered context excerpts. Split the ANSWER into atomic factual claims and decide for each
whether the excerpts, read literally, support it. A claim is supported only if the excerpts state it or it follows directly; use no outside
knowledge. Mark a claim unsupported if it adds a number, duration, party, condition or scope that the excerpts do not contain.
This check ignores whether the answer is true in reality or matches the GOLD text.

CHECK 2 - correctness against GOLD. GOLD is clause text that legal experts annotated as responsive to the question (it may be "none").
If GOLD is given, give a verdict: "correct" (answer conveys what the gold clause says on the point asked, no material error or omission),
"partial" (right direction but misses or misstates a material element) or "incorrect" (contradicts the gold clause or addresses something else).
Judge substance, not wording. If GOLD is "none", set verdict to null.

Return ONLY JSON: {"claims": [{"claim": "<text>", "supported": true | false}], "verdict": "correct" | "partial" | "incorrect" | null, "reason": "<one sentence>"}"""


def _json(raw: str) -> dict:
    return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))


def judge(llm, model: str, question: str, context: str, answer: str, gold: str | None) -> dict:
    """One call returns both faithfulness (vs the excerpts) and correctness (vs CUAD's gold clause)."""
    user = (f"Question: {question}\n\nContext excerpts:\n\n{context}\n\nGOLD:\n{(gold or 'none')[:2500]}\n\nANSWER:\n{answer}")
    try:
        j = _json(llm.complete(model, JUDGE_SYSTEM, user, 900))
        claims = j.get("claims") or []
        score = (sum(bool(c.get("supported")) for c in claims) / len(claims)) if claims else None
        verdict = j.get("verdict") if gold and j.get("verdict") in ("correct", "partial", "incorrect") else None
        return {"faith": {"score": score, "claims": claims}, "correct": {"verdict": verdict, "reason": j.get("reason", "")}}
    except Exception as e:  # a judge failure is recorded, never silently scored
        return {"faith": {"score": None, "claims": [], "error": str(e)[:120]}, "correct": {"verdict": None, "reason": f"judge error: {str(e)[:100]}"}}
