"""Scoring layer for end-to-end runs: deterministic metrics, an LLM judge that is calibrated against human/Claude labels, and a regression gate.

  score      uv run python -m cuad_rag.eval_suite score --run results/gen_eval_test_X.json [--judge gemini-3.5-flash] [--baseline results/eval_suite_Y.json]
  calibrate  uv run python -m cuad_rag.eval_suite calibrate --run results/gen_eval_test_X.json --labels data/judge/claude_verdicts_rr4500.json --judge-model M

Deterministic metrics (no model, reproducible): status vs expected action, abstention on unanswerable, citation validity (from the run), key-number
recall (numbers/amounts/periods in the gold clause that the answer states), qualifier recall (heuristic cue words such as unless / except / subject to),
and unsupported numbers (numbers in the answer that appear nowhere in the contract: a cheap hallucination check).
LLM judge: correctness vs the full gold clause (prompts/judge_correctness_v1.txt). It must be calibrated first (agreement and Cohen's kappa against
labelled verdicts) and should be a different model from the generator. The gate compares a run with a stored baseline and exits 1 on a regression.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .bench import load_benchmark
from .llm import LLM
from .rag import load_prompt

ROOT = Path(__file__).resolve().parent.parent
NUM_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
QUALIFIERS = ["unless", "except", "subject to", "provided that", "provided, however", "only if", "sole discretion", "not to be unreasonably",
              "notwithstanding", "in no event", "at its option"]


def numbers(text: str) -> set[str]:
    out = set()
    for m in NUM_RE.findall(text):
        t = m.replace(",", "").replace("$", "").rstrip(".")
        if t and t not in {"0", "1"}:  # single digits are too common to carry signal
            out.add(t)
    return out


def deterministic(rec: dict, case: dict, contract_text: str) -> dict:
    out = {"status": rec["status"]}
    ans = rec.get("answer") or ""
    if case["type"] == "scoped_answerable":
        out["abstained"] = rec["status"] == "not_found"
        gold = "\n".join(contract_text[s["start"]:s["end"]] for s in case["gold_spans"])
        g = numbers(gold)
        if rec["status"] == "answered" and g:
            a = numbers(ans)
            out["key_number_recall"] = len(g & a) / len(g)
        cues = [q for q in QUALIFIERS if q in gold.lower()]
        if rec["status"] == "answered" and cues:
            out["qualifier_recall"] = sum(q in ans.lower() for q in cues) / len(cues)
    else:
        out["abstained"] = rec["status"] in ("not_found", "refused")
    if rec["status"] == "answered":
        ct = contract_text.replace(",", "")
        bad = [n for n in numbers(ans) if n not in ct]
        out["unsupported_numbers"] = len(bad)
    return out


def judge_one(llm, model: str, system: str, q: str, gold: str, answer: str) -> dict:
    raw = llm.complete(model, system, f"Question: {q}\n\nGOLD clause:\n{gold}\n\nANSWER:\n{answer}", max_tokens=400)
    try:
        j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        return {"verdict": j.get("verdict") if j.get("verdict") in ("correct", "partial", "incorrect") else None, "missing": j.get("missing", []), "reason": j.get("reason", "")}
    except Exception:
        return {"verdict": None, "missing": [], "reason": "unparseable"}


def load_run(path: str):
    run = json.loads(Path(path).read_text())
    return run, {r["id"]: r for r in run["records"]}


def case_index(version=None):
    return {c["id"]: c for c in load_benchmark(version)}


def contracts():
    return {c["contract_id"]: c["text"] for c in (json.loads(l) for l in (ROOT / "data/processed/corpus.jsonl").open())}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def calibrate(run_path: str, labels_path: str, model: str, backend: str) -> dict:
    """Agreement between the LLM judge and labelled verdicts (letters c/p/x per question id)."""
    _, recs = load_run(run_path)
    cases, text = case_index(), contracts()
    labels = json.loads(Path(labels_path).read_text())
    ids = [i for i in labels if i in recs and recs[i]["status"] == "answered" and i in cases]
    llm, system = LLM(backend=backend), load_prompt("judge_correctness_v1")
    gold = lambda c: "\n---\n".join(text[c["contract_id"]][s["start"]:s["end"]] for s in c["gold_spans"])
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda i: judge_one(llm, model, system, cases[i]["question"], gold(cases[i]), recs[i]["answer"]), ids))
    m = {"correct": "c", "partial": "p", "incorrect": "x"}
    pairs = [(labels[i], m.get(r["verdict"])) for i, r in zip(ids, res) if m.get(r["verdict"])]
    h, j = [p[0] for p in pairs], [p[1] for p in pairs]
    conf = Counter(pairs)
    out = {"judge_model": model, "n": len(pairs), "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3), "kappa": round(cohen_kappa(h, j), 3),
           "confusion_label_vs_judge": {f"{a}->{b}": n for (a, b), n in sorted(conf.items())},
           "judge_stricter_than_label": sum(1 for a, b in pairs if "cpx".index(b) > "cpx".index(a)), "judge_more_lenient": sum(1 for a, b in pairs if "cpx".index(b) < "cpx".index(a))}
    print(json.dumps(out, indent=1))
    return out


def summarise(rows: list[dict], judged: bool) -> dict:
    ans = [r for r in rows if r["type"] == "scoped_answerable"]
    una = [r for r in rows if r["type"] == "scoped_unanswerable"]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    s = {"n_answerable": len(ans), "n_unanswerable": len(una),
         "false_abstain_rate": mean([r["det"]["abstained"] for r in ans]),
         "unanswerable_abstain_rate": mean([r["det"]["abstained"] for r in una]),
         "invalid_rate": mean([r["status"] == "invalid" for r in ans]),
         "citation_validity": mean([r["citations_valid"] for r in rows if r.get("citations_valid") is not None]),
         "retrieval_hit": mean([r["retrieval_hit"] for r in ans if r.get("retrieval_hit") is not None]),
         "key_number_recall": mean([r["det"]["key_number_recall"] for r in ans if "key_number_recall" in r["det"]]),
         "qualifier_recall": mean([r["det"]["qualifier_recall"] for r in ans if "qualifier_recall" in r["det"]]),
         "answers_with_unsupported_numbers": mean([r["det"].get("unsupported_numbers", 0) > 0 for r in rows if r["status"] == "answered"])}
    if judged:
        v = Counter((r.get("judge") or {}).get("verdict") for r in ans)
        s.update({"correct_rate": round(v["correct"] / len(ans), 3), "partial_rate": round(v["partial"] / len(ans), 3), "incorrect_rate": round(v["incorrect"] / len(ans), 3)})
    return s


# metric -> (direction, tolerance in absolute points): "up" = higher is better
GATE = {"correct_rate": ("up", 0.03), "false_abstain_rate": ("down", 0.03), "unanswerable_abstain_rate": ("up", 0.05), "citation_validity": ("up", 0.02),
        "retrieval_hit": ("up", 0.03), "key_number_recall": ("up", 0.05), "invalid_rate": ("down", 0.02)}


def gate(new: dict, base: dict) -> list[str]:
    fails = []
    for m, (d, tol) in GATE.items():
        if new.get(m) is None or base.get(m) is None:
            continue
        delta = new[m] - base[m]
        if (d == "up" and delta < -tol) or (d == "down" and delta > tol):
            fails.append(f"{m}: {base[m]} -> {new[m]} (allowed change {tol})")
    return fails


def score(run_path: str, judge_model: str | None, backend: str, baseline: str | None, version: int | None) -> None:
    run, recs = load_run(run_path)
    cases, text = case_index(version), contracts()
    rows = []
    for rid, r in recs.items():
        c = cases.get(rid)
        if c:
            rows.append({**r, "type": c["type"], "source": c["source"], "det": deterministic(r, c, text[c["contract_id"]])})
    if judge_model:
        llm, system = LLM(backend=backend), load_prompt("judge_correctness_v1")
        todo = [r for r in rows if r["type"] == "scoped_answerable" and r["status"] == "answered"]
        gold = lambda c: "\n---\n".join(text[c["contract_id"]][s["start"]:s["end"]] for s in c["gold_spans"])
        with ThreadPoolExecutor(8) as ex:
            for r, j in zip(todo, ex.map(lambda r: judge_one(llm, judge_model, system, r["question"], gold(cases[r["id"]]), r["answer"]), todo)):
                r["judge"] = j
    summ = {"run": run_path, "benchmark_version": version, "judge_model": judge_model, "overall": summarise(rows, bool(judge_model)),
            "by_source": {s: summarise([r for r in rows if r["source"] == s], bool(judge_model)) for s in sorted({r["source"] for r in rows})},
            "by_category": {c: summarise([r for r in rows if cases[r["id"]]["category"] == c], bool(judge_model)) for c in sorted({cases[r["id"]]["category"] for r in rows if cases[r["id"]]["category"]})}}
    out = ROOT / "results" / ("eval_suite_" + Path(run_path).stem.replace("gen_eval_", "") + ".json")
    out.write_text(json.dumps({**summ, "records": rows}, indent=1))
    print(json.dumps({"overall": summ["overall"], "by_source": summ["by_source"]}, indent=1))
    if baseline:
        fails = gate(summ["overall"], json.loads(Path(baseline).read_text())["overall"])
        print("GATE:", "FAIL" if fails else "pass", *fails, sep="\n  ")
        if fails:
            sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--run", required=True); s.add_argument("--judge"); s.add_argument("--baseline"); s.add_argument("--version", type=int)
    s.add_argument("--backend", default="openai")
    c = sub.add_parser("calibrate"); c.add_argument("--run", required=True); c.add_argument("--labels", required=True); c.add_argument("--judge-model", default="gemini-3.5-flash")
    c.add_argument("--backend", default="openai")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.run, a.judge, a.backend, a.baseline, a.version)
    else:
        calibrate(a.run, a.labels, a.judge_model, a.backend)


if __name__ == "__main__":
    main()
