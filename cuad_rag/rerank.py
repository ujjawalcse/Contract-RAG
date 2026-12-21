"""Cross-encoder reranker over the hybrid candidate list (retrieval-only result: cuad_rag.rerank_eval, README)."""
from __future__ import annotations

import numpy as np

MODEL = "BAAI/bge-reranker-v2-m3"
_ce = None


class Reranker:
    def __init__(self, depth: int = 80):
        self.depth = depth
        self._memo: dict = {}

    def order(self, question: str, texts: list[str]) -> list[int]:
        """Indices into `texts`, best first. The ORIGINAL question is scored (not the rewritten query: measured slightly worse)."""
        key = (question, tuple(texts))
        if key in self._memo:  # same question reranked again (e.g. a second budget): reuse
            return self._memo[key]
        global _ce
        if _ce is None:
            from sentence_transformers import CrossEncoder
            import torch
            _ce = CrossEncoder(MODEL, max_length=512, model_kwargs={"torch_dtype": torch.float16})
        sc = _ce.predict([(question, t) for t in texts], batch_size=8, show_progress_bar=False)
        self._memo[key] = [int(i) for i in np.argsort(-sc)]
        return self._memo[key]
