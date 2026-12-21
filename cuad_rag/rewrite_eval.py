"""Retrieval-only ablation (no LLM calls): query rewriting x context budget, within the resolved contract.
Index = recursive 400/0 chunks with meta+section headers (the generation pipeline's index). Hit = a selected chunk covers the gold clause.

Run: uv run python -m cuad_rag.rewrite_eval --split test
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .chunk_eval import load
from .chunking import chunk_contract, headings
from .chunking import contextual_text
from .metrics import coverage, is_relevant
from .retrieval import Index
from .rewrite import Rewriter

BUDGETS = [3000, 4500, 6000, 8000]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--mode", default="hybrid")
    a = ap.parse_args()
    contracts, qs = load(a.split)
    meta = {c["contract_id"]: c for c in contracts}
    heads = {c["contract_id"]: headings(c["text"]) for c in contracts}
    chunks = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], 400, 0)]
    hdr = [contextual_text(ch, meta[ch.contract_id], heads[ch.contract_id], True) for ch in chunks]
    index = Index(chunks, tag=f"rec-400-0-{a.split}-header:meta+section", texts=hdr)
    rows = []
    for variant, oracle in (("none", False), ("append", False), ("desc_only", False), ("append", True)):
        rw = Rewriter(variant)
        name = variant + ("+oracle_type" if oracle else "")
        ranked = []
        for q in qs:
            text, _ = rw(q["question"], q["category"] if oracle else None)
            idx, _ = index.search(text, 60, a.mode, {q["contract_id"]})
            ranked.append(idx)
        for b in BUDGETS:
            hits, covs, chars = [], [], []
            for q, idx in zip(qs, ranked):
                sel, tot = [], 0
                for i in idx:
                    n = chunks[i].end - chunks[i].start
                    if sel and tot + n > b:
                        break
                    sel.append(i); tot += n
                hits.append(any(is_relevant(chunks[i].start, chunks[i].end, q["gold_spans"]) for i in sel))
                covs.append(coverage([(chunks[i].start, chunks[i].end) for i in sel], q["gold_spans"]))
                chars.append(tot)
            r = {"split": a.split, "rewrite": name, "budget": b, "n": len(qs), "hit": round(float(np.mean(hits)), 3),
                 "coverage": round(float(np.mean(covs)), 3), "avg_chars": int(np.mean(chars))}
            rows.append(r)
            print(json.dumps(r), flush=True)
    out = load.__globals__["ROOT"] / f"results/rewrite_eval_{a.split}.json"
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
