"""Post-generation guardrail layer, separate from the generator (own prompt, own model, one job: audit the answer against its excerpts).

The guard never rewrites an answer from scratch and never regenerates. Decisions:
  keep    -> answer untouched (the default)
  edit    -> minimal change only for an unsupported claim, a material omission or an unreported conflict; added facts must carry a
             verbatim quote, verified deterministically, otherwise the edit is discarded and the original is kept
  abstain -> the answer only says "the excerpts do not state it": status becomes not_found
Dangling references (a schedule/section not in the excerpts) are only flagged. Everything is recorded in Result.flags / Result.guard.
"""
from __future__ import annotations

import json
import re

from .rag import load_prompt, norm


class Guard:
    def __init__(self, model: str = "gemini-3.5-flash", prompt: str = "guard_v1"):
        self.model, self.system = model, load_prompt(prompt)

    def review(self, llm, question: str, rendered: str, answer: str) -> dict:
        user = f"Question: {question}\n\nContract excerpts:\n\n{rendered}\n\nAnswer under review:\n{answer}"
        try:
            raw = llm.complete(self.model, self.system, user, max_tokens=1500)
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            d = j.get("decision")
            return {"decision": d if d in ("keep", "edit", "abstain") else "keep", "reason": str(j.get("reason", ""))[:300],
                    "dangling": [str(x) for x in (j.get("dangling") or [])][:5], "revised_answer": j.get("revised_answer") or "",
                    "added_citations": [c for c in (j.get("added_citations") or []) if isinstance(c, dict)]}
        except Exception:
            return {"decision": "keep", "reason": "guard unavailable", "dangling": [], "revised_answer": "", "added_citations": [], "error": True}
