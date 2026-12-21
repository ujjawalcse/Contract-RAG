"""2x2 of {plain, contextual-header} chunks x {no filter, metadata filter}, fixed 800/160 recursive chunks.

Header variants:  meta          = company + agreement type + year
                  meta+section  = the above + nearest preceding article/section heading (regex-detected)
Metadata filter:  ScopeResolver resolves the contract named in the question; retrieval is restricted to it.
                  (If it cannot resolve a single contract the filter is not applied.)

Run: uv run python -m cuad_rag.context_eval --split dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chunk_eval import evaluate, load
from .chunking import chunk_contract, contextual_text, headings
from .retrieval import Index
from .scope import ScopeResolver

ROOT = Path(__file__).resolve().parent.parent
SIZE, OVERLAP, BUDGET = 800, 160, 3000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--control", action="store_true", help="run only the shuffled-metadata control (oracle scope)")
    args = ap.parse_args()
    contracts, qs = load(args.split)
    resolver = ScopeResolver(contracts)
    meta = {c["contract_id"]: c for c in contracts}
    heads = {c["contract_id"]: headings(c["text"]) for c in contracts}
    chunks = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], SIZE, OVERLAP)]
    with_head = sum(1 for ch in chunks if any(p <= ch.start for p, _ in heads[ch.contract_id]))
    print(f"split={args.split} contracts={len(contracts)} questions={len(qs)} chunks={len(chunks)} "
          f"| chunks with a detected section heading: {with_head / len(chunks):.0%}", flush=True)

    def metadata_filter(q):
        d = resolver.decide(q["question"])
        return {d.contract_id} if d.status == "resolved" else None

    variants = {
        "plain": None,
        "header:meta": lambda ch: contextual_text(ch, meta[ch.contract_id], heads[ch.contract_id], False),
        "header:meta+section": lambda ch: contextual_text(ch, meta[ch.contract_id], heads[ch.contract_id], True),
    }
    if args.control:
        # control: header carries ANOTHER contract's metadata. Any within-contract gain that survives is a
        # format/length artifact of adding a header, not information.
        ids = sorted(meta)
        other = {cid: meta[ids[(i + 7) % len(ids)]] for i, cid in enumerate(ids)}
        variants = {"header:shuffled-meta": lambda ch: contextual_text(ch, other[ch.contract_id], heads[ch.contract_id], False)}
    results = []
    for name, fn in variants.items():
        texts = [fn(ch) for ch in chunks] if fn else None
        index = Index(chunks, tag=f"rec-{SIZE}-{OVERLAP}-{args.split}-{name}", texts=texts)
        for mode in ["bm25", "dense", "hybrid"]:
            scopes = [("no_filter", False), ("metadata_filter", metadata_filter), ("oracle_contract", True)]
            for scope_name, scope in (scopes[2:] if args.control else scopes):
                m = evaluate(index, qs, mode, scope, BUDGET)
                row = {"split": args.split, "chunks": name, "mode": mode, "scope": scope_name, **m}
                results.append(row)
                print(json.dumps(row), flush=True)
    out = ROOT / f"results/context_{'control' if args.control else 'eval'}_{args.split}.json"
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
