"""BM25, dense and RRF-hybrid retrieval over chunk spans, with optional contract scoping."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .chunking import Chunk

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/cache"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to in and or for is are be by on with that this as at it its under any which what who how does do can".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.dl = np.zeros(len(docs))
        for i, d in enumerate(docs):
            toks = tokenize(d)
            self.dl[i] = len(toks)
            counts: dict[str, int] = defaultdict(int)
            for t in toks:
                counts[t] += 1
            for t, c in counts.items():
                self.post[t].append((i, c))
        self.n = len(docs)
        self.avgdl = self.dl.mean() if self.n else 1.0

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        for t in set(tokenize(query)):
            plist = self.post.get(t)
            if not plist:
                continue
            idf = np.log(1 + (self.n - len(plist) + 0.5) / (len(plist) + 0.5))
            idx = np.fromiter((i for i, _ in plist), int, len(plist))
            tf = np.fromiter((c for _, c in plist), float, len(plist))
            s[idx] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[idx] / self.avgdl))
        return s


_model = None


def embedder():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
        _model.max_seq_length = 512
    return _model


def embed_chunks(chunks: list[Chunk], tag: str, texts: list[str] | None = None) -> np.ndarray:
    """Embed chunk texts, cached on disk by a hash of the exact spans + model."""
    texts = texts or [c.text for c in chunks]
    key = hashlib.sha1((EMBED_MODEL + tag + "".join(f"{c.contract_id}:{c.start}:{c.end}" for c in chunks)).encode()).hexdigest()[:16]
    path = CACHE / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    vecs = embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.save(path, vecs.astype(np.float32))
    return vecs.astype(np.float32)


class Index:
    def __init__(self, chunks: list[Chunk], tag: str = "", dense: bool = True, texts: list[str] | None = None, vecs: np.ndarray | None = None):
        """`texts` lets a chunker index different text than the span it points to (e.g. header-prefixed chunks)."""
        self.chunks = chunks
        self.contract_of = np.array([c.contract_id for c in chunks])
        self.bm25 = BM25(texts or [c.text for c in chunks])
        self.vecs = vecs if vecs is not None else (embed_chunks(chunks, tag, texts) if dense else None)  # `vecs`: precomputed (incremental ingestion)

    def _rank(self, scores: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")
        return order[: int(mask.sum())] if mask is not None else order

    def search(self, query: str, k: int, mode: str = "hybrid", contracts: set[str] | None = None, depth: int = 100):
        """Return (chunk_indices, scores) of the top-k. `contracts` restricts to those contract ids."""
        mask = np.isin(self.contract_of, list(contracts)) if contracts is not None else None
        if mode == "bm25":
            sc = self.bm25.scores(query)
            order = self._rank(sc, mask)[:k]
            return order, sc[order]
        dsc = self.vecs @ embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True)
        if mode == "dense":
            order = self._rank(dsc, mask)[:k]
            return order, dsc[order]
        # hybrid: reciprocal rank fusion (k=60) of the two ranked lists
        fused: dict[int, float] = defaultdict(float)
        for sc in (self.bm25.scores(query), dsc):
            for r, i in enumerate(self._rank(sc, mask)[:depth]):
                fused[int(i)] += 1.0 / (60 + r + 1)
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return np.array([i for i, _ in top]), np.array([s for _, s in top])
