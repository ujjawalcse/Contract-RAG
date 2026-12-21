"""Retrieval-only check of context ORDER and reranking (no generator): is the gold clause near the top of what we send, and does a
cross-encoder over a deeper candidate list (then budget fill, then reading-order sort) beat the hybrid RRF order?

Run: uv run python -m cuad_rag.rerank_eval --split test
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .chunk_eval import ROOT, load
from .chunking import chunk_contract, contextual_text, headings
from .metrics import is_relevant
from .retrieval import Index
from .rewrite import Rewriter

RERANKER = "BAAI/bge-reranker-v2-m3"


def fill(chunks, order, budget):
    sel, tot = [], 0
    for i in order:
        n = chunks[i].end - chunks[i].start
        if sel and tot + n > budget:
            break
        sel.append(int(i)); tot += n
    return sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(RERANKER, max_length=512)
    contracts, qs = load(a.split)
    meta = {c["contract_id"]: c for c in contracts}
    heads = {c["contract_id"]: headings(c["text"]) for c in contracts}
    chunks = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], 400, 0)]
    hdr = [contextual_text(ch, meta[ch.contract_id], heads[ch.contract_id], True) for ch in chunks]
    index = Index(chunks, tag=f"rec-400-0-{a.split}-header:meta+section", texts=hdr)
    rw = Rewriter("append")
    rel = lambda i, q: is_relevant(chunks[i].start, chunks[i].end, q["gold_spans"])
    rows = {}

    def add(name, q, order):
        order = [int(i) for i in order]
        r = rows.setdefault(name, {"rank": [], "h3": [], "h45": [], "h6": []})
        ranks = [k + 1 for k, i in enumerate(order) if rel(i, q)]
        r["rank"].append(ranks[0] if ranks else None)
        for key, b in (("h3", 3000), ("h45", 4500), ("h6", 6000)):
            r[key].append(any(rel(i, q) for i in fill(chunks, order, b)))

    for q in qs:
        text, _ = rw(q["question"])
        idx, _s = index.search(text, 100, "hybrid", {q["contract_id"]})
        add("hybrid RRF (current)", q, idx)
        for depth in (20, 40, 80):
            cand = list(idx[:depth])
            sc = ce.predict([(q["question"], hdr[i]) for i in cand], batch_size=32, show_progress_bar=False)
            add(f"rerank top{depth} (query=question)", q, [cand[j] for j in np.argsort(-sc)])
            if depth == 40:
                sc2 = ce.predict([(text, hdr[i]) for i in cand], batch_size=32, show_progress_bar=False)
                add("rerank top40 (query=rewritten)", q, [cand[j] for j in np.argsort(-sc2)])
    out = []
    for name, r in rows.items():
        rk = r["rank"]
        row = {"split": a.split, "config": name, "n": len(qs),
               "mrr": round(float(np.mean([1 / x if x else 0 for x in rk])), 3),
               "r@3": round(float(np.mean([bool(x and x <= 3) for x in rk])), 3),
               "r@10": round(float(np.mean([bool(x and x <= 10) for x in rk])), 3),
               "hit@3000": round(float(np.mean(r["h3"])), 3), "hit@4500": round(float(np.mean(r["h45"])), 3), "hit@6000": round(float(np.mean(r["h6"])), 3)}
        out.append(row); print(json.dumps(row), flush=True)
    (ROOT / f"results/rerank_eval_{a.split}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
