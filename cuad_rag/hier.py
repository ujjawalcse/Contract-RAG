"""Hierarchical (parent-child) chunking: search small children, return their larger parent as context.

Parents:  structure = spans between detected article/section headings (tiny sections merged forward to >= MIN_PARENT,
                      long ones split to <= parent_max)
          fixed     = plain recursive splits of parent_max characters (no structure)
Children: CHILD_SIZE-char recursive splits inside each parent (never crossing a parent boundary).
Retrieval ranks children (indexed with the contextual header); the returned context is the de-duplicated parents of the
top children, filled in rank order up to the character budget.

Run: uv run python -m cuad_rag.hier --split dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .chunk_eval import load
from .chunking import Chunk, chunk_contract, contextual_text, headings, recursive_split
from .metrics import coverage, is_relevant
from .retrieval import Index

ROOT = Path(__file__).resolve().parent.parent
CHILD_SIZE, MIN_PARENT, BUDGET = 400, 400, 3000


def parent_spans(text: str, heads: list[tuple[int, str]], parent_max: int, structure: bool) -> list[tuple[int, int]]:
    if not structure:
        return recursive_split(text, parent_max, 0)
    cuts = sorted({0, *[p for p, _ in heads], len(text)})
    spans, cur = [], cuts[0]
    for nxt in cuts[1:]:
        if nxt - cur >= MIN_PARENT or nxt == len(text):  # merge tiny sections forward
            spans.append((cur, nxt))
            cur = nxt
    if spans and spans[-1][1] != len(text):
        spans[-1] = (spans[-1][0], len(text))
    out = []
    for s, e in spans:  # cap long sections
        if e - s <= parent_max:
            out.append((s, e))
        else:
            out.extend((s + a, s + b) for a, b in recursive_split(text[s:e], parent_max, 0))
    return out


def build(contracts: list[dict], parent_max: int, structure: bool):
    """Return children (Chunk list), parent index per child, and parent spans per contract."""
    children, parent_of, parents = [], [], []
    for c in contracts:
        heads = headings(c["text"])
        for s, e in parent_spans(c["text"], heads, parent_max, structure):
            pid = len(parents)
            parents.append((c["contract_id"], s, e))
            for a, b in recursive_split(c["text"][s:e], CHILD_SIZE, 0):
                children.append(Chunk(c["contract_id"], s + a, s + b, c["text"][s + a:s + b]))
                parent_of.append(pid)
    return children, parent_of, parents


def evaluate(index: Index, parent_of, parents, qs, mode, scoped, expand: bool) -> dict:
    hits, prec, cov, mrr, chars = [], [], [], [], []
    for q in qs:
        idx, _ = index.search(q["question"], 80, mode, {q["contract_id"]} if scoped else None)
        units, seen = [], set()
        for i in idx:  # ranked retrieval units: parents (deduped) or the children themselves
            u = parent_of[i] if expand else int(i)
            if u in seen:
                continue
            seen.add(u)
            units.append(parents[u][1:] + (parents[u][0],) if expand else (index.chunks[u].start, index.chunks[u].end, index.chunks[u].contract_id))
        rel = [cid == q["contract_id"] and is_relevant(s, e, q["gold_spans"]) for s, e, cid in units]
        sel, tot = [], 0
        for k, (s, e, _) in enumerate(units):
            if sel and tot + (e - s) > BUDGET:
                break
            sel.append(k)
            tot += e - s
        top = [rel[k] for k in sel]
        hits.append(any(top))
        prec.append(sum(top) / len(sel))
        mrr.append(next((1 / (r + 1) for r, ok in enumerate(rel[:10]) if ok), 0.0))
        cov.append(coverage([units[k][:2] for k in sel if units[k][2] == q["contract_id"]], q["gold_spans"]))
        chars.append(tot)
    f = lambda x: round(float(np.mean(x)), 3)
    return {"hit@B": f(hits), "P@B": f(prec), "cov@B": f(cov), "MRR@10": f(mrr), "chars@B": int(np.mean(chars))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--parent-sizes", type=int, nargs="+", default=[1000, 1600])
    args = ap.parse_args()
    contracts, qs = load(args.split)
    meta = {c["contract_id"]: c for c in contracts}
    heads = {c["contract_id"]: headings(c["text"]) for c in contracts}
    hdr = lambda ch: contextual_text(ch, meta[ch.contract_id], heads[ch.contract_id], True)
    rows = []

    def run(name, index, parent_of, parents, expand, n_units):
        for mode in ["bm25", "dense", "hybrid"]:
            for scope_name, scoped in [("no_filter", False), ("oracle_contract", True)]:
                m = evaluate(index, parent_of, parents, qs, mode, scoped, expand)
                row = {"split": args.split, "system": name, "mode": mode, "scope": scope_name, "n_units": n_units, **m}
                rows.append(row)
                print(json.dumps(row), flush=True)

    # reference: flat 800/160 with the same header (identity "parents" = the chunk itself)
    flat = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], 800, 160)]
    idx_flat = Index(flat, tag=f"rec-800-160-{args.split}-header:meta+section", texts=[hdr(ch) for ch in flat])
    run("flat 800/160", idx_flat, None, None, False, len(flat))
    for structure in (True, False):
        for pmax in args.parent_sizes:
            name = f"{'structure' if structure else 'fixed'} parents<= {pmax}"
            children, parent_of, parents = build(contracts, pmax, structure)
            idx = Index(children, tag=f"hier-{structure}-{pmax}-{args.split}", texts=[hdr(ch) for ch in children])
            print(f"{name}: {len(parents)} parents, {len(children)} children, mean parent {np.mean([e - s for _, s, e in parents]):.0f} chars", flush=True)
            run(name, idx, parent_of, parents, True, len(parents))
            if structure and pmax == args.parent_sizes[0]:
                run("child-only 400 (no expansion)", idx, parent_of, parents, False, len(children))
    (ROOT / f"results/hier_eval_{args.split}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
