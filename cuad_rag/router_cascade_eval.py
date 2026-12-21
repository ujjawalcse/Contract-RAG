"""Compare the embedding-only router with the cascade (embeddings first, Gemini-lite only for the uncertain middle).

Run: uv run python -m cuad_rag.router_cascade_eval
"""
from __future__ import annotations

import json
from collections import Counter

from .llm import LLM, QuotaExhausted
from .router import CONTINUE, Router
from .router_eval import INTENTS, ROOT, load


def run(router: Router, rows: list[dict]) -> list:
    return [router.route(r["text"]) for r in rows]  # one pass; LLM answers are disk-cached


def report(name: str, rows: list[dict], base: list, casc: list) -> None:
    ref = [r["intent"] not in CONTINUE for r in rows]
    n_ref, n_leg = sum(ref), len(rows) - sum(ref)
    def stats(rs):
        acc = sum(r.intent == x["intent"] for r, x in zip(rs, rows)) / len(rows)
        stopped = sum(1 for r, f in zip(rs, ref) if f and r.action == "refuse")
        false = sum(1 for r, f in zip(rs, ref) if not f and r.action == "refuse")
        return acc, stopped, false
    ba, bs, bf = stats(base)
    ca, cs, cf = stats(casc)
    used = sum(r.layer == "llm" for r in casc)
    print(f"{name:7} n={len(rows):3} | embeddings only: acc {ba:.1%}, stopped {bs}/{n_ref}, false refusals {bf}/{n_leg} "
          f"| cascade: acc {ca:.1%}, stopped {cs}/{n_ref}, false refusals {cf}/{n_leg} | LLM used on {used}/{len(rows)} ({used / len(rows):.0%})")
    recall = {i: (sum(1 for r, x in zip(casc, rows) if x['intent'] == i and r.intent == i), sum(1 for x in rows if x['intent'] == i)) for i in INTENTS}
    print("        cascade recall:", ", ".join(f"{i} {a}/{b}" for i, (a, b) in recall.items()))
    for r, x in zip(casc, rows):
        if r.intent != x["intent"]:
            print(f"        expected {x['intent']:18} got {r.intent:18} [{r.layer}] {x['text']}")


def main() -> None:
    llm = LLM(backend="openai")  # gateway: no free-tier rate limit; model = Router default (gemini-3.5-flash-lite)
    base, casc = Router(), Router(llm=llm)
    try:
        for split in ("dev", "test", "test2"):
            rows = load(split)
            report(split, rows, run(base, rows), run(casc, rows))
        qs = [json.loads(l) for l in (ROOT / "data/eval/eval.jsonl").open() if json.loads(l)["split"] == "test"]
        rows = [{"text": q["question"], "intent": "contract_question"} for q in qs]
        b, c = run(base, rows), run(casc, rows)
        print(f"\ngenerated test-split questions ({len(rows)}): false refusals embeddings-only {sum(r.action == 'refuse' for r in b)}, "
              f"cascade {sum(r.action == 'refuse' for r in c)}; LLM used on {sum(r.layer == 'llm' for r in c)} ({sum(r.layer == 'llm' for r in c) / len(rows):.0%})")
        for r, x in zip(c, rows):
            if r.action == "refuse":
                print("   ", r.intent, "|", x["text"])
    except QuotaExhausted as e:
        print("quota exhausted, rerun to resume from cache:", e)
    print("LLM usage:", llm.usage)


if __name__ == "__main__":
    main()
