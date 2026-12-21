"""Recall ceilings of the retrieval stack (no reranker, no LLM): what is the best any later stage could do?

1. Candidate-pool ceiling: hit / span recall / coverage of the top-N hybrid candidates (the reranker can only reorder these).
2. Budget ceiling: an oracle that fills the character budget with the chunks that overlap the gold spans most. Nothing downstream can beat it
   at that budget; it is limited only by gold clauses that are longer than the budget.
Run: uv run python -m cuad_rag.ceiling --split test
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from .chunk_eval import ROOT, load
from .ingest import build
from .metrics import coverage, is_relevant
from .rewrite import Rewriter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    contracts, qs = load(a.split)
    index, chunks, _ = build(contracts)
    rw = Rewriter("append")
    span_rec = lambda sel, sp: np.mean([any(is_relevant(chunks[i].start, chunks[i].end, [s]) for i in sel) for s in sp])
    cov = lambda sel, sp: coverage([(chunks[i].start, chunks[i].end) for i in sel], sp)
    pool, oracle, miss = {n: [] for n in (10, 20, 40, 80, 160)}, {b: [] for b in (3000, 4500, 6000)}, []
    for q in qs:
        sp = q["gold_spans"]
        idx = [int(i) for i in index.search(rw(q["question"])[0], 160, "hybrid", {q["contract_id"]})[0]]
        for n in pool:
            sel = idx[:n]
            pool[n].append((any(is_relevant(chunks[i].start, chunks[i].end, sp) for i in sel), span_rec(sel, sp), cov(sel, sp)))
        if not any(is_relevant(chunks[i].start, chunks[i].end, sp) for i in idx[:80]):
            miss.append((q["id"], q["category"]))
        own = [i for i, c in enumerate(chunks) if c.contract_id == q["contract_id"]]
        ov = {i: sum(max(0, min(chunks[i].end, s["end"]) - max(chunks[i].start, s["start"])) for s in sp) for i in own}
        ranked = sorted([i for i in own if ov[i] > 0], key=lambda i: -ov[i])
        glen = sum(s["end"] - s["start"] for s in sp)
        for b in oracle:
            sel, tot = [], 0
            for i in ranked:
                n = chunks[i].end - chunks[i].start
                if sel and tot + n > b:
                    break
                sel.append(i); tot += n
            oracle[b].append((any(is_relevant(chunks[i].start, chunks[i].end, sp) for i in sel), span_rec(sel, sp), cov(sel, sp), glen > b))
    m = lambda rows, k: round(float(np.mean([r[k] for r in rows])), 3)
    out = {"split": a.split, "n": len(qs),
           "pool": {n: {"hit": m(r, 0), "span_recall": m(r, 1), "coverage": m(r, 2)} for n, r in pool.items()},
           "oracle_budget": {b: {"hit": m(r, 0), "span_recall": m(r, 1), "coverage": m(r, 2), "share_with_gold_longer_than_budget": m(r, 3)} for b, r in oracle.items()},
           "misses_at_80": miss, "miss_categories": dict(Counter(c for _, c in miss))}
    (ROOT / f"results/ceiling_{a.split}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
