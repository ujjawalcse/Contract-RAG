"""Clause-type query rewriting: detect which CUAD clause type a question is about and expand the query with that type's vocabulary.

Detection is the router's embedding match against the 20 clause-type descriptions (no LLM call). With the contract already resolved by the
scope filter, the company/agreement words in the question carry no retrieval signal, so one variant drops them and searches with the
clause vocabulary only.
Variants: none | append (question + description) | desc_only (description only)
"""
from __future__ import annotations

from .router import CATEGORY_DESCRIPTIONS, Router

MIN_SIM = 0.0  # below this the detected type is not trusted and the query is left alone


class Rewriter:
    def __init__(self, variant: str = "append", router: Router | None = None, min_sim: float = MIN_SIM):
        assert variant in ("none", "append", "desc_only")
        self.variant, self.min_sim = variant, min_sim
        self.router = router or Router()

    def __call__(self, question: str, category: str | None = None) -> tuple[str, str | None]:
        if self.variant == "none":
            return question, None
        if category is None:
            category, sim = self.router.category(question)
            if sim < self.min_sim:
                return question, None
        desc = f"{category}: {CATEGORY_DESCRIPTIONS[category]}"
        return (f"{question} {desc}" if self.variant == "append" else desc), category
