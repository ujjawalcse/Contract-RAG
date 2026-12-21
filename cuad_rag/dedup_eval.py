"""Effect of the dedup pass on retrieval (no LLM): chunks and characters sent, how often something was dropped, hit / span recall / coverage.
Run: uv run python -m cuad_rag.dedup_eval --split test"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .chunk_eval import ROOT, load
from .dedup import dedup_order
from .ingest import build
from .metrics import coverage, is_relevant
from .rerank import Reranker
from .rerank_eval import fill
from .rewrite import Rewriter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    contracts, qs = load(a.split)
    index, chunks, hdr = build(contracts)
    rw, rr = Rewriter("append"), Reranker(80)
    rows: dict[str, list] = {}
    for q in qs:
        sp = q["gold_spans"]
        idx = [int(i) for i in index.search(rw(q["question"])[0], 80, "hybrid", {q["contract_id"]})[0]]
        rer = [idx[j] for j in rr.order(q["question"], [hdr[i] for i in idx])]
        for name, order in (("hybrid", idx), ("reranked", rer)):
            for dd in (False, True):
                o, dropped = dedup_order(order, {i: chunks[i].text for i in order}) if dd else (order, 0)
                for b in (3000, 4500):
                    sel = fill(chunks, o, b)
                    base = fill(chunks, order, b)
                    rec = {"hit": any(is_relevant(chunks[i].start, chunks[i].end, sp) for i in sel),
                           "span_recall": np.mean([any(is_relevant(chunks[i].start, chunks[i].end, [s]) for i in sel) for s in sp]),
                           "coverage": coverage([(chunks[i].start, chunks[i].end) for i in sel], sp),
                           "chunks": len(sel), "chars": sum(chunks[i].end - chunks[i].start for i in sel),
                           "changed": set(sel) != set(base)}
                    for k, v in rec.items():
                        rows.setdefault(f"{name} {'dedup' if dd else 'plain'} {b} {k}", []).append(float(v))
    out = {"split": a.split, "n": len(qs), **{k: round(float(np.mean(v)), 4) for k, v in rows.items()}}
    (ROOT / f"results/dedup_eval_{a.split}.json").write_text(json.dumps(out, indent=1))
    for name in ("hybrid", "reranked"):
        for b in (3000, 4500):
            for dd in ("plain", "dedup"):
                g = lambda k: out[f"{name} {dd} {b} {k}"]
                print(f"{a.split} {name:8} {b} {dd:5} hit {g('hit'):.3f} span {g('span_recall'):.3f} cov {g('coverage'):.3f} chunks {g('chunks'):.1f} chars {g('chars'):.0f} changed {g('changed'):.3f}")


if __name__ == "__main__":
    main()
