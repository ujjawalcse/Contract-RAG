"""Evaluate the scope resolver / clarifier on the eval set.

Run: uv run python -m cuad_rag.clarify_eval --ranker bm25
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .chunking import chunk_contract
from .evalset import short_name
from .retrieval import Index
from .scope import ScopeResolver

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {"answer": "resolved", "abstain": "resolved", "clarify": "clarify", "corpus_wide": "corpus_wide"}


def make_ranker(contracts: list[dict], mode: str, size: int, overlap: int):
    if mode == "none":
        return None
    chunks = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], size, overlap)]
    index = Index(chunks, tag=f"rec-{size}-{overlap}-all", dense=(mode != "bm25"))

    def ranker(query: str, pool: list[str]) -> list[str]:
        idx, _ = index.search(query, 40, mode, set(pool))
        score: dict[str, float] = defaultdict(float)
        for r, i in enumerate(idx):
            score[index.chunks[i].contract_id] += 1 / (60 + r + 1)
        ranked = sorted(score, key=lambda k: -score[k])
        return ranked + [p for p in pool if p not in score]
    return ranker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker", default="bm25", choices=["none", "bm25", "dense", "hybrid"])
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=160)
    args = ap.parse_args()
    contracts = [json.loads(l) for l in (ROOT / "data/processed/corpus.jsonl").open()]
    qs = [json.loads(l) for l in (ROOT / "data/eval/eval.jsonl").open()]
    by_id = {c["contract_id"]: c for c in contracts}
    resolver = ScopeResolver(contracts, make_ranker(contracts, args.ranker, args.size, args.overlap))

    conf: Counter = Counter()
    per_type: dict[str, list[bool]] = defaultdict(list)
    resolved_ok, sib_recall, sib_exact, opt_hit, rand_hit, reply_ok, narrowed, errors = [], [], [], [], [], [], [], []
    for q in qs:
        d = resolver.decide(q["question"])
        exp = EXPECTED[q["expected_action"]]
        conf[(exp, d.status)] += 1
        per_type[q["type"]].append(d.status == exp)
        if d.status != exp:
            errors.append((q["type"], q["question"], d.status, d.reason))
        if q["type"].startswith("scoped"):
            resolved_ok.append(d.status == "resolved" and d.contract_id == q["contract_id"])
        if q["type"] == "ambiguous_contract" and d.status == "clarify":
            got, want = {o["contract_id"] for o in d.options}, set(q["candidate_contracts"])
            sib_recall.append(len(got & want) / len(want))
            sib_exact.append(got == want)
        if q["type"] == "ambiguous_company" and d.status == "clarify":
            opt_hit.append(q["intended_contract"] in {o["contract_id"] for o in d.options})
            rand_hit.append(min(1.0, len(d.options) / d.n_candidates))  # chance of a random 5-list containing it
            c = by_id[q["intended_contract"]]
            sn = short_name(c["company"])
            if sn:  # simulate the user's reply: just the company name
                r = resolver.decide(sn)
                reply_ok.append(r.status == "resolved" and r.contract_id == c["contract_id"] or
                                (r.status == "clarify" and q["intended_contract"] in {o["contract_id"] for o in r.options}))
            narrowed.append(sum(1 for x in contracts if x["type_group"] == c["type_group"]) / len(contracts))

    pct = lambda x: f"{np.mean(x):.1%} (n={len(x)})" if x else "n/a"
    print(f"ranker={args.ranker}  questions={len(qs)}\n")
    print("Decision accuracy by question type (did it ask/answer/go wide as expected?)")
    for t, v in per_type.items():
        print(f"  {t:22} {pct(v)}")
    tp = conf[("clarify", "clarify")]
    pred, actual = sum(v for (e, p), v in conf.items() if p == "clarify"), sum(v for (e, p), v in conf.items() if e == "clarify")
    print(f"\nClarify precision {tp}/{pred} = {tp / max(pred, 1):.1%}   recall {tp}/{actual} = {tp / max(actual, 1):.1%}")
    print(f"Needless clarifications on scoped questions: {conf[('resolved', 'clarify')]} | portfolio questions wrongly clarified: {conf[('corpus_wide', 'clarify')]}")
    print(f"Scoped questions resolved to the right contract: {pct(resolved_ok)}")
    print(f"Same-company ambiguity: all sibling agreements offered {pct(sib_exact)}, mean sibling recall {np.mean(sib_recall):.1%}")
    print(f"Unscoped question, intended contract among the {5} listed options: {pct(opt_hit)} vs random-list chance {np.mean(rand_hit):.1%}")
    print(f"Follow-up reply naming the company leads to the intended contract: {pct(reply_ok)}")
    print(f"Agreement-type facet shrinks the candidate pool to {np.mean(narrowed):.0%} of the corpus on average")
    print("\nConfusion (expected -> predicted):", dict(conf))
    if errors:
        print("\nSample errors:")
        for e in errors[:8]:
            print("  ", e)
    ex = next(q for q in qs if q["type"] == "ambiguous_company")
    print("\nExample clarification for:", ex["question"])
    print("  ", resolver.decide(ex["question"]).message)
    ex = next(q for q in qs if q["type"] == "ambiguous_contract")
    print("Example clarification for:", ex["question"])
    d = resolver.decide(ex["question"])
    print("  ", d.message, [o["label"] for o in d.options])


if __name__ == "__main__":
    main()
