"""Retrieval-only ablation of context-selection strategies (no LLM): hit rate and coverage of the gold clause vs characters sent.

Run: uv run python -m cuad_rag.adaptive_eval --split test
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .adaptive import select
from .chunk_eval import ROOT, load
from .chunking import chunk_contract, contextual_text, headings
from .metrics import coverage, is_relevant
from .retrieval import Index
from .rewrite import Rewriter

CONFIGS = [
    ("fixed 3000", dict(strategy="fixed", budget=3000)),
    ("fixed 4500", dict(strategy="fixed", budget=4500)),
    ("fixed 6000", dict(strategy="fixed", budget=6000)),
    ("neighbours base3000 cap6000 top3", dict(strategy="neighbours", base=3000, cap=6000, top_n=3)),
    ("neighbours base3000 cap5000 top2", dict(strategy="neighbours", base=3000, cap=5000, top_n=2)),
    ("neighbours base4000 cap7000 top3", dict(strategy="neighbours", base=4000, cap=7000, top_n=3)),
    ("category tiers 3000/5000/7500", dict(strategy="category")),
    ("category tiers + neighbours(top2)", dict(strategy="category+nbr", top_n=2)),
    ("ratio .5 floor2000 cap6000", dict(strategy="ratio", ratio=0.5, floor=2000, cap=6000)),
    ("ratio .6 floor3000 cap6000", dict(strategy="ratio", ratio=0.6, floor=3000, cap=6000)),
    ("ratio .4 floor3000 cap7000", dict(strategy="ratio", ratio=0.4, floor=3000, cap=7000)),
    ("combo .6 floor2500 cap6000 top2", dict(strategy="combo", ratio=0.6, floor=2500, cap=6000, top_n=2)),
    ("combo .5 floor3000 cap7000 top3", dict(strategy="combo", ratio=0.5, floor=3000, cap=7000, top_n=3)),
]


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
    rw = Rewriter("append")
    ranked, cats = [], []
    for q in qs:
        text, cat = rw(q["question"])
        idx, sc = index.search(text, 60, "hybrid", {q["contract_id"]})
        ranked.append((idx, sc)); cats.append(cat)
    rows = []
    for name, kw in CONFIGS:
        hits, covs, chars = [], [], []
        for q, (idx, sc), cat in zip(qs, ranked, cats):
            sel = select(chunks, idx, sc, category=cat, **kw)
            hits.append(any(is_relevant(chunks[i].start, chunks[i].end, q["gold_spans"]) for i in sel))
            covs.append(coverage([(chunks[i].start, chunks[i].end) for i in sel], q["gold_spans"]))
            chars.append(sum(chunks[i].end - chunks[i].start for i in sel))
        r = {"split": a.split, "config": name, "n": len(qs), "hit": round(float(np.mean(hits)), 3), "coverage": round(float(np.mean(covs)), 3),
             "avg_chars": int(np.mean(chars)), "p90_chars": int(np.percentile(chars, 90))}
        rows.append(r)
        print(json.dumps(r), flush=True)
    (ROOT / f"results/adaptive_eval_{a.split}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
