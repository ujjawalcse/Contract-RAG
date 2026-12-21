"""End-to-end generation eval: answer, abstain, citation validity, faithfulness, correctness.

Run: uv run python -m cuad_rag.gen_eval --split dev --limit 20   # key from .env (GEMINI_API_KEY)
     uv run python -m cuad_rag.gen_eval --stub --limit 5      # offline plumbing test (numbers are meaningless)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .chunk_eval import load
from .judge import judge
from .llm import LLM, QuotaExhausted, StubLLM
from .metrics import is_relevant
from .guard import Guard
from .rerank import Reranker
from .rewrite import Rewriter
from .rag import Pipeline

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=None, help="max questions per type (answerable / unanswerable)")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=0)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--gen-model", default="gemini-3.8-flash")
    ap.add_argument("--judge-model", default="gemini-3.5-flash-lite")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--prompt", default="generation_v0", help="file name under prompts/ (without .txt)")
    ap.add_argument("--only-ids", default=None, help="comma-separated question ids to run (e.g. a targeted re-test)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--backend", default="gemini", choices=["gemini", "openai"], help="openai = OpenAI-compatible gateway from LLM_BASE_URL / LLM_API_KEY in .env")
    ap.add_argument("--no-judge", action="store_true", help="skip the Gemini judge (saves quota; answers are judged separately by Claude)")
    ap.add_argument("--budget-mode", default="fixed", choices=["fixed", "category"])
    ap.add_argument("--rerank", action="store_true", help="cross-encoder rerank of hybrid top-80 before filling the budget")
    ap.add_argument("--benchmark-version", type=int, default=None, help="read cases from the versioned benchmark (bench.py) instead of eval.jsonl")
    ap.add_argument("--sources", default=None, help="with --benchmark-version: comma-separated sources, e.g. template,paraphrase_llm")
    ap.add_argument("--dedup", action="store_true", help="drop chunks that repeat a higher-ranked chunk (dedup.py)")
    ap.add_argument("--ingest", action="store_true", help="build the index through ingest.py (per-contract cache + manifest)")
    ap.add_argument("--reading-order", action="store_true")
    ap.add_argument("--guard-model", default="gemini-3.5-flash")
    ap.add_argument("--guard", action="store_true", help="run the separate post-generation guardrail layer (guard.py)")
    ap.add_argument("--rewrite", default="none", choices=["none", "append", "desc_only"], help="clause-type query rewriting for retrieval")
    args = ap.parse_args()

    contracts, _ = load(args.split)
    if args.benchmark_version:
        from .bench import load_benchmark
        qs_all = load_benchmark(args.benchmark_version, sources=set(args.sources.split(",")) if args.sources else None)
    else:
        qs_all = [json.loads(l) for l in (ROOT / "data/eval/eval.jsonl").open()]
    qs = []
    for kind in ("scoped_answerable", "scoped_unanswerable"):
        qs += [q for q in qs_all if q["split"] == args.split and q["type"] == kind][: args.limit]
    if args.only_ids:
        keep = set(args.only_ids.split(","))
        qs = [q for q in qs if q["id"] in keep]
    meta = {c["contract_id"]: c for c in contracts}
    pipe = Pipeline(contracts, args.size, args.overlap, budget=args.budget, prompt=args.prompt, budget_mode=args.budget_mode, reranker=Reranker() if args.rerank else None, reading_order=args.reading_order, ingest=args.ingest, dedup=args.dedup, guard=Guard(args.guard_model) if args.guard else None,
                    rewriter=Rewriter(args.rewrite) if args.rewrite != "none" else None)
    llm = StubLLM() if args.stub else LLM(backend=args.backend)

    def run(q: dict) -> dict:
        res = pipe.answer(q["question"], llm, args.gen_model)
        rec = {"id": q["id"], "type": q["type"], "category": q["category"], "question": q["question"], "scope": res.scope,
               "status": res.status, "answer": res.answer, "citations_valid": res.citations_valid,
               "flags": res.flags, "guard": res.guard, "n_blocks": len(res.blocks), "chars": sum(b.end - b.start for b in res.blocks)}
        if res.scope == "resolved" and q["gold_spans"]:
            rec["retrieval_hit"] = any(is_relevant(b.start, b.end, q["gold_spans"]) for b in res.blocks)
        if res.status == "answered" and not args.no_judge:
            gold = None
            if q["gold_spans"]:
                text = meta[q["contract_id"]]["text"]
                gold = "\n---\n".join(text[s["start"]:s["end"]] for s in q["gold_spans"])
            rec.update(judge(llm, args.judge_model, q["question"], pipe.render(res.blocks), res.answer, gold))
        return rec

    stop = {"quota": False}

    def safe(q: dict) -> dict:
        if stop["quota"]:
            return {"id": q["id"], "type": q["type"], "error": "skipped: daily quota exhausted"}
        try:
            return run(q)
        except QuotaExhausted as e:
            stop["quota"] = True
            return {"id": q["id"], "type": q["type"], "error": str(e)}
        except Exception as e:  # one bad call must not lose the run; responses are cached, so a re-run resumes
            return {"id": q["id"], "type": q["type"], "error": f"{type(e).__name__}: {str(e)[:150]}"}

    with ThreadPoolExecutor(args.workers) as ex:
        recs = list(ex.map(safe, qs))
    errors = [r for r in recs if "error" in r]
    recs = [r for r in recs if "error" not in r]
    if errors:
        print(f"WARNING: {len(errors)}/{len(qs)} questions failed and are EXCLUDED from the numbers below: {errors[0]['error']}")

    ans = [r for r in recs if r["type"] == "scoped_answerable"]
    una = [r for r in recs if r["type"] == "scoped_unanswerable"]
    pct = lambda n, d: f"{n}/{d} = {n / d:.1%}" if d else "n/a"
    verdict = lambda r: (r.get("correct") or {}).get("verdict")
    faith = [r["faith"]["score"] for r in recs if r.get("faith") and r["faith"]["score"] is not None]
    summary = {
        "answerable_n": len(ans), "unanswerable_n": len(una),
        "answerable_answered": sum(r["status"] == "answered" for r in ans),
        "answerable_false_abstain": sum(r["status"] == "not_found" for r in ans),
        "answerable_invalid": sum(r["status"] == "invalid" for r in ans),
        "correct": sum(verdict(r) == "correct" for r in ans), "partial": sum(verdict(r) == "partial" for r in ans),
        "incorrect": sum(verdict(r) == "incorrect" for r in ans),
        "unanswerable_abstained": sum(r["status"] == "not_found" for r in una),
        "unanswerable_answered": sum(r["status"] == "answered" for r in una),
        # answered on a question CUAD has no annotation for: supported by the excerpts (a negative answer such as "the
        # agreement does not restrict X", or a clause the annotators missed) vs unsupported (a hallucination)
        "unanswerable_answered_supported": sum(r["status"] == "answered" and (r.get("faith") or {}).get("score") == 1.0 for r in una),
        "unanswerable_answered_unsupported": sum(r["status"] == "answered" and (r.get("faith") or {}).get("score") != 1.0 for r in una),
        "answerable_answers_unsupported": sum(r["status"] == "answered" and (r.get("faith") or {}).get("score") != 1.0 for r in ans),
        "faithfulness_mean": round(float(np.mean(faith)), 3) if faith else None,
        "faithful_answers_all_claims": pct(sum(s == 1.0 for s in faith), len(faith)),
        "citation_validity_mean": round(float(np.mean([r["citations_valid"] for r in recs if r["citations_valid"] is not None] or [0])), 3),
        "usage": llm.usage, "errors": len(errors),
    }
    hit = [r for r in ans if r.get("retrieval_hit")]
    miss = [r for r in ans if r.get("retrieval_hit") is False]
    print(f"split={args.split} prompt={args.prompt} chunks={args.size}/{args.overlap} gen={args.gen_model} judge={args.judge_model}{' [STUB]' if args.stub else ''}")
    print(f"Answerable (n={len(ans)}): correct {pct(summary['correct'], len(ans))} | partial {summary['partial']} | incorrect {summary['incorrect']} | "
          f"false abstain {summary['answerable_false_abstain']} | invalid {summary['answerable_invalid']}")
    print(f"  retrieval hit -> correct {pct(sum(verdict(r) == 'correct' for r in hit), len(hit))};  retrieval miss -> correct {pct(sum(verdict(r) == 'correct' for r in miss), len(miss))}")
    print(f"Unanswerable (n={len(una)}): abstained {pct(summary['unanswerable_abstained'], len(una))} | answered, supported by excerpts "
          f"{summary['unanswerable_answered_supported']} | answered, UNSUPPORTED (hallucination) {summary['unanswerable_answered_unsupported']}")
    total = len(ans) + len(una)
    print(f"Answer-or-abstain correct overall: {pct(summary['correct'] + summary['unanswerable_abstained'], total)}")
    print(f"Faithfulness (claim-level mean) {summary['faithfulness_mean']} | answers with every claim supported {summary['faithful_answers_all_claims']} | citation validity {summary['citation_validity_mean']}")
    print(f"Usage: {summary['usage']}")
    out = ROOT / f"results/gen_eval_{args.split}{'_stub' if args.stub else ''}{('_' + args.tag) if args.tag else ''}{'' if args.prompt == 'generation_v0' else '_' + args.prompt}.json"
    out.write_text(json.dumps({"args": vars(args), "summary": summary, "records": recs}, indent=1))


if __name__ == "__main__":
    main()
