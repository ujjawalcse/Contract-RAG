"""Baseline chunking sweep: recursive character split, size x overlap x retriever x scope.

Run: uv run python -m cuad_rag.chunk_eval --split dev
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .chunking import chunk_contract
from .metrics import coverage, is_relevant
from .retrieval import Index

ROOT = Path(__file__).resolve().parent.parent
K = 5


def load(split: str):
    contracts = [json.loads(l) for l in (ROOT / "data/processed/corpus.jsonl").open()]
    qs = [json.loads(l) for l in (ROOT / "data/eval/eval.jsonl").open()]
    qs = [q for q in qs if q["split"] == split and q["type"] == "scoped_answerable"]
    return [c for c in contracts if c["split"] == split], qs


def take(index: Index, idx, budget: int | None) -> list[int]:
    """Top-K chunks, or (budget mode) as many top chunks as fit in `budget` characters (at least one)."""
    if budget is None:
        return list(idx[:K])
    out, tot = [], 0
    for i in idx:
        n = index.chunks[i].end - index.chunks[i].start
        if out and tot + n > budget:
            break
        out.append(i)
        tot += n
    return out


def evaluate(index: Index, qs: list[dict], mode: str, scoped, budget: int | None = None) -> dict:
    hits, prec, cov, mrr, chars = [], [], [], [], []
    for q in qs:
        scope = scoped(q) if callable(scoped) else ({q["contract_id"]} if scoped else None)
        idx, _ = index.search(q["question"], 30 if budget else 10, mode, scope)
        rel_of = lambda i: index.chunks[i].contract_id == q["contract_id"] and is_relevant(index.chunks[i].start, index.chunks[i].end, q["gold_spans"])
        sel = take(index, idx, budget)
        top = [rel_of(i) for i in sel]
        hits.append(any(top))
        prec.append(sum(top) / len(sel))
        mrr.append(next((1 / (r + 1) for r, i in enumerate(idx[:10]) if rel_of(i)), 0.0))
        cov.append(coverage([(index.chunks[i].start, index.chunks[i].end) for i in sel if index.chunks[i].contract_id == q["contract_id"]], q["gold_spans"]))
        chars.append(sum(index.chunks[i].end - index.chunks[i].start for i in sel))
    f = lambda x: round(float(np.mean(x)), 3)
    tag = "@B" if budget else "@5"
    return {f"hit{tag}": f(hits), f"P{tag}": f(prec), f"cov{tag}": f(cov), "MRR@10": f(mrr), f"chars{tag}": int(np.mean(chars))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--sizes", type=int, nargs="+", default=[400, 800, 1200, 2000])
    ap.add_argument("--overlaps", type=float, nargs="+", default=[0.0, 0.2], help="overlap as a fraction of size")
    ap.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid"])
    ap.add_argument("--budget", type=int, default=None, help="equal context budget in characters instead of fixed top-5")
    args = ap.parse_args()
    contracts, qs = load(args.split)
    print(f"split={args.split} contracts={len(contracts)} questions={len(qs)}", flush=True)
    results = []
    for size in args.sizes:
        for frac in args.overlaps:
            ov = int(size * frac)
            t0 = time.time()
            chunks = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], size, ov)]
            index = Index(chunks, tag=f"rec-{size}-{ov}-{args.split}")
            for mode in args.modes:
                for scoped in (True, False):
                    m = evaluate(index, qs, mode, scoped, args.budget)
                    row = {"split": args.split, "size": size, "overlap": ov, "mode": mode,
                           "scope": "within_contract" if scoped else "corpus_wide", "n_chunks": len(chunks), "budget": args.budget, **m}
                    results.append(row)
                    print(json.dumps(row), flush=True)
            print(f"  [{size}/{ov}] {len(chunks)} chunks in {time.time() - t0:.0f}s", flush=True)
    out = ROOT / f"results/chunking_baseline_{args.split}{f'_budget{args.budget}' if args.budget else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
