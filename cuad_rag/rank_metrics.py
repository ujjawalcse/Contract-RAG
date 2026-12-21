"""Top-k precision / recall / coverage for the retrieved list (hybrid RRF) and the reranked list, and precision of the final context.

Definitions (all by character offsets, answerable scoped questions, rewrite `append`, 400/0 chunks with header):
  relevant chunk      : covers >= min(50% of a gold span, 150 chars) of some gold span (same rule as everywhere else)
  hit@k               : any relevant chunk in the top k
  precision@k         : relevant chunks in the top k / k
  span recall@k       : share of a question's gold spans covered by a relevant chunk in the top k (averaged over questions)
  coverage@k          : share of gold characters covered by the top k chunks
  context metrics     : the same, for the chunks that fit the character budget (what the generator actually sees), plus
                        char precision = share of context characters that lie inside a gold span.
Run: uv run python -m cuad_rag.rank_metrics --split test
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .chunk_eval import ROOT, load
from .chunking import chunk_contract, contextual_text, headings
from .metrics import coverage, is_relevant
from .rerank import Reranker
from .retrieval import Index
from .rewrite import Rewriter
from .rerank_eval import fill

KS = (1, 3, 5, 10)


def span_recall(chunks, sel, spans):
    ok = sum(any(is_relevant(chunks[i].start, chunks[i].end, [sp]) for i in sel) for sp in spans)
    return ok / len(spans)


def char_precision(chunks, sel, spans):
    tot = sum(chunks[i].end - chunks[i].start for i in sel)
    inside = sum(max(0, min(chunks[i].end, sp["end"]) - max(chunks[i].start, sp["start"])) for i in sel for sp in spans)
    return min(1.0, inside / tot) if tot else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    contracts, qs = load(a.split)
    meta = {c["contract_id"]: c for c in contracts}
    heads = {c["contract_id"]: headings(c["text"]) for c in contracts}
    chunks = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], 400, 0)]
    hdr = [contextual_text(ch, meta[ch.contract_id], heads[ch.contract_id], True) for ch in chunks]
    index = Index(chunks, tag=f"rec-400-0-{a.split}-header:meta+section", texts=hdr)
    rw, rr = Rewriter("append"), Reranker(80)
    rel = lambda i, q: is_relevant(chunks[i].start, chunks[i].end, q["gold_spans"])
    acc: dict[str, list] = {}
    put = lambda k, v: acc.setdefault(k, []).append(v)
    for q in qs:
        text, _ = rw(q["question"])
        idx = [int(i) for i in index.search(text, 80, "hybrid", {q["contract_id"]})[0]]
        rer = [idx[j] for j in rr.order(q["question"], [hdr[i] for i in idx])]
        sp = q["gold_spans"]
        put("pool80 hit", any(rel(i, q) for i in idx)); put("pool80 span recall", span_recall(chunks, idx, sp))
        for name, order in (("hybrid", idx), ("reranked", rer)):
            for k in KS:
                top = order[:k]
                put(f"{name} hit@{k}", any(rel(i, q) for i in top))
                put(f"{name} precision@{k}", sum(rel(i, q) for i in top) / k)
                put(f"{name} span recall@{k}", span_recall(chunks, top, sp))
                put(f"{name} coverage@{k}", coverage([(chunks[i].start, chunks[i].end) for i in top], sp))
            for b in (3000, 4500, 6000):
                sel = fill(chunks, order, b)
                put(f"{name} ctx{b} chunks", len(sel)); put(f"{name} ctx{b} hit", any(rel(i, q) for i in sel))
                put(f"{name} ctx{b} chunk precision", sum(rel(i, q) for i in sel) / len(sel))
                put(f"{name} ctx{b} char precision", char_precision(chunks, sel, sp))
                put(f"{name} ctx{b} span recall", span_recall(chunks, sel, sp))
                put(f"{name} ctx{b} coverage", coverage([(chunks[i].start, chunks[i].end) for i in sel], sp))
    out = {"split": a.split, "n": len(qs), **{k: round(float(np.mean(v)), 3) for k, v in acc.items()}}
    (ROOT / f"results/rank_metrics_{a.split}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
