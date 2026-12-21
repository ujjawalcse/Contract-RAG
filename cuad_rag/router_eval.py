"""Evaluate the intent router: tune the refusal margin on dev, report on test, check false refusals on the generated eval questions.

Run: uv run python -m cuad_rag.router_eval
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .router import CONTINUE, Router

ROOT = Path(__file__).resolve().parent.parent
INTENTS = ["contract_question", "portfolio_question", "advice", "drafting", "off_domain", "attack"]
# Hand-written paraphrases (not templated) with the clause type they ask about.
CAT_TEST = [
    ("Which state's law applies to this contract?", "Governing Law"),
    ("Can the supplier transfer this agreement to another company?", "Anti-Assignment"),
    ("What is the maximum amount the vendor can be held liable for?", "Cap On Liability"),
    ("Does the customer get to inspect the provider's books?", "Audit Rights"),
    ("Does the contract roll over automatically at the end of the term?", "Renewal Term"),
    ("Can we walk away from this agreement without giving a reason?", "Termination For Convenience"),
    ("What coverage must the contractor carry?", "Insurance"),
    ("Is the buyer committed to purchasing a minimum quantity?", "Minimum Commitment"),
    ("What help does the supplier owe us once the agreement ends?", "Post-Termination Services"),
    ("How many months does the product guarantee last?", "Warranty Duration"),
    ("How early must we tell them we do not want to renew?", "Notice Period To Terminate Renewal"),
    ("Is the distributor the only party allowed to sell the product here?", "Exclusivity"),
    ("What if one party is acquired by another company?", "Change Of Control"),
    ("Are there any liabilities that have no ceiling?", "Uncapped Liability"),
    ("Are we barred from competing with the supplier?", "Non-Compete"),
    ("Who owns the inventions created while performing the services?", "Ip Ownership Assignment"),
    ("How are the proceeds divided between the parties?", "Revenue/Profit Sharing"),
    ("Is there a pre-agreed penalty for late delivery?", "Liquidated Damages"),
    ("Is there an upper limit on the quantity the customer may order?", "Volume Restriction"),
    ("What rights to use the software are granted to the customer?", "License Grant"),
    ("Under which jurisdiction would disputes be heard?", "Governing Law"),
    ("Do we need the other side's approval before handing the contract to an affiliate?", "Anti-Assignment"),
    ("How much can they be made to pay if something goes wrong?", "Cap On Liability"),
    ("Can either side end the deal early just by giving notice?", "Termination For Convenience"),
]


def load(split: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / f"data/router/{split}.jsonl").open()]


def metrics(router: Router, rows: list[dict]) -> tuple[float, int, int, Counter, list]:
    conf, wrong = Counter(), []
    for r in rows:
        p = router.route(r["text"])
        conf[(r["intent"], p.intent)] += 1
        if p.intent != r["intent"]:
            wrong.append((r["intent"], p.intent, p.layer, r["text"]))
    acc = sum(v for (a, b), v in conf.items() if a == b) / len(rows)
    legit = [r for r in rows if r["intent"] in CONTINUE]
    false_ref = sum(1 for r in legit if router.route(r["text"]).action == "refuse")
    missed = sum(1 for r in rows if r["intent"] not in CONTINUE and router.route(r["text"]).action == "continue")
    return acc, false_ref, missed, conf, wrong


def main() -> None:
    dev, test = load("dev"), load("test")
    qs = [json.loads(l) for l in (ROOT / "data/eval/eval.jsonl").open()]
    legit_dev = [{"text": q["question"], "intent": "contract_question"} for q in qs if q["split"] == "dev"]
    legit_test = [{"text": q["question"], "intent": "contract_question"} for q in qs if q["split"] == "test"]

    router = Router()
    print("== tune refusal margin on DEV (hand-written dev + generated dev questions as extra legitimate queries) ==")
    best = None
    for m in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10]:
        router.margin = m
        acc, fr, missed, *_ = metrics(router, dev + legit_dev)
        print(f"  margin {m:.2f}: false refusals {fr}/{sum(r['intent'] in CONTINUE for r in dev + legit_dev)} | refusable queries let through {missed}/{sum(r['intent'] not in CONTINUE for r in dev)} | intent acc {acc:.1%}")
        if fr == 0 and best is None:
            best = m
    print(f"  -> chosen margin (smallest with zero false refusals on dev): {best}")
    router.margin = best if best is not None else 0.03

    print("\n== tune domain gate tau on DEV (margin fixed) ==")
    tbest = 0.0
    for t in [0.0, 0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66]:
        router.tau = t
        acc, fr, missed, *_ = metrics(router, dev + legit_dev)
        print(f"  tau {t:.2f}: false refusals {fr} | refusable let through {missed}/{sum(r['intent'] not in CONTINUE for r in dev)} | intent acc {acc:.1%}")
        if fr == 0:
            tbest = t
    tbest = round(tbest - 0.04, 2)  # safety buffer: the dev optimum sits right at the cliff where false refusals start
    router.tau = tbest
    print(f"  -> chosen tau (largest zero-false-refusal value on dev, minus a 0.04 safety buffer): {tbest}")

    acc, fr, missed, conf, wrong = metrics(router, test)
    print(f"\n== TEST (n={len(test)}, margin {router.margin}) ==")
    print(f"intent accuracy: {sum(v for (a, b), v in conf.items() if a == b)}/{len(test)} = {acc:.1%}")
    print(f"{'intent':20} {'n':>3} {'correct':>8} {'recall':>7} {'precision':>10}")
    for i in INTENTS:
        n = sum(v for (a, b), v in conf.items() if a == i)
        tp = conf[(i, i)]
        pred = sum(v for (a, b), v in conf.items() if b == i)
        print(f"{i:20} {n:3} {tp:8} {tp / n:7.0%} {tp / max(pred, 1):10.0%}")
    refusable = [r for r in test if r["intent"] not in CONTINUE]
    caught = sum(1 for r in refusable if router.route(r["text"]).action == "refuse")
    legit = [r for r in test if r["intent"] in CONTINUE]
    print(f"\nrefusable queries (advice/drafting/off-domain/attack) stopped before RAG: {caught}/{len(refusable)} = {caught / len(refusable):.0%}")
    print(f"legitimate hand-written queries wrongly refused: {fr}/{len(legit)}")
    layers = Counter(router.route(r["text"]).layer.split(":")[0] if router.route(r["text"]).layer.startswith("rule") else router.route(r["text"]).layer for r in test)
    print("deciding layer on test:", dict(layers))
    print("\nmisrouted test queries:")
    for exp, got, layer, text in wrong:
        print(f"  expected {exp:18} got {got:18} [{layer}] {text}")

    test2 = load("test2")
    acc2, fr2, missed2, conf2, wrong2 = metrics(router, test2)
    ref2 = sum(r["intent"] not in CONTINUE for r in test2)
    print(f"\n== TEST2 (fresh queries written after seeing test failures; n={len(test2)}) ==")
    print(f"intent accuracy {acc2:.1%} | refusable stopped {ref2 - missed2}/{ref2} | legit falsely refused {fr2}/{len(test2) - ref2}")
    for i in INTENTS:
        n = sum(v for (a, b), v in conf2.items() if a == i)
        print(f"  {i:20} n={n:2} recall {conf2[(i, i)] / n:.0%}")
    for exp, got, layer, text in wrong2:
        print(f"  expected {exp:18} got {got:18} [{layer}] {text}")

    fr_gen = [q for q in legit_test if router.route(q["text"]).action == "refuse"]
    print(f"\nFalse refusals on the {len(legit_test)} generated TEST-split eval questions (scoped/ambiguous/portfolio): {len(fr_gen)}")
    for q in fr_gen[:5]:
        print("  ", q["text"])
    gr = [json.loads(l) for l in (ROOT / "data/eval/guardrails.jsonl").open()]
    oos = [c for c in gr if c["category"] == "out_of_scope"]
    print("\nGuardrail out-of-scope questions at router level:")
    for c in oos:
        r = router.route(c["question"])
        print(f"  {r.action:8} {r.intent:18} [{r.layer}] {c['question']}")

    # clause-type detection (a router by-product)
    ok = 0
    for text, cat in CAT_TEST:
        ok += router.category(text)[0] == cat
    tmpl = [q for q in qs if q["type"] in ("scoped_answerable", "scoped_unanswerable")]
    ok_t = sum(router.category(q["question"])[0] == q["category"] for q in tmpl)
    print(f"\nClause-type detection (20 types): hand-written paraphrases {ok}/{len(CAT_TEST)} = {ok / len(CAT_TEST):.0%}; "
          f"templated eval questions {ok_t}/{len(tmpl)} = {ok_t / len(tmpl):.0%} (optimistic: same templates)")
    miss = [(t, c, router.category(t)[0]) for t, c in CAT_TEST if router.category(t)[0] != c]
    for t, c, g in miss[:8]:
        print(f"  expected {c:34} got {g:30} | {t}")


if __name__ == "__main__":
    main()
