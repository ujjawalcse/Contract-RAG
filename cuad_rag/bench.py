"""Versioned, growing benchmark. Cases are append-only; a version is a frozen snapshot with a content hash, so a reported number can always be
tied to the exact question set. Every case records where it came from and which version of the contract its gold offsets refer to.

  data/benchmark/cases.jsonl     one case per line (never edited in place; a changed case is retired and re-added)
  data/benchmark/versions.json   [{version, created, n_cases, sha1, counts_by_source, notes}]

case = {id, split, type, category, question, contract_id, contract_fingerprint, gold_spans, expected_action,
        source: template | paraphrase_llm | freeform_human | production_feedback, added_in, status: active | retired, parent_id}

Commands (uv run python -m cuad_rag.bench <command>):
  init                                  import the 318 templated questions as v1
  paraphrase --split test [--limit N]   LLM paraphrases of answerable questions (same gold, different wording): reduces template bias
  add --contract ID --question Q --gold "verbatim clause text" [--type scoped_answerable|scoped_unanswerable] [--source freeform_human]
  freeze --notes "..."                  snapshot the active cases as the next version
  stale                                 cases whose contract changed or disappeared since they were written (re-annotate before trusting them)
  status                                versions and counts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .ingest import fingerprint
from .llm import LLM

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data/benchmark"
CASES, VERSIONS = DIR / "cases.jsonl", DIR / "versions.json"


def corpus() -> dict[str, dict]:
    return {c["contract_id"]: c for c in (json.loads(l) for l in (ROOT / "data/processed/corpus.jsonl").open())}


def read_cases() -> list[dict]:
    return [json.loads(l) for l in CASES.open()] if CASES.exists() else []


def write_cases(cases: list[dict]) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    CASES.write_text("".join(json.dumps(c) + "\n" for c in cases))


def versions() -> list[dict]:
    return json.loads(VERSIONS.read_text()) if VERSIONS.exists() else []


def load_benchmark(version: int | None = None, split: str | None = None, sources: set[str] | None = None, types: set[str] | None = None) -> list[dict]:
    """Active cases as of `version` (default: latest frozen)."""
    vs = versions()
    v = version if version is not None else (vs[-1]["version"] if vs else 0)
    out = [c for c in read_cases() if c["added_in"] <= v and (c["status"] == "active" or c.get("retired_in", 10**9) > v)]
    return [c for c in out if (split is None or c["split"] == split) and (not sources or c["source"] in sources) and (not types or c["type"] in types)]


def _next_id(cases: list[dict], prefix: str) -> str:
    n = max([int(c["id"][len(prefix):]) for c in cases if c["id"].startswith(prefix) and c["id"][len(prefix):].isdigit()] or [0])
    return f"{prefix}{n + 1:04d}"


def init() -> None:
    if read_cases():
        print("benchmark already initialised"); return
    corp = corpus()
    cases = []
    for l in (ROOT / "data/eval/eval.jsonl").open():
        q = json.loads(l)
        c = corp.get(q["contract_id"]) if q.get("contract_id") else None
        cases.append({**q, "contract_fingerprint": fingerprint(c) if c else None, "source": "template", "added_in": 1, "status": "active", "parent_id": None})
    write_cases(cases)
    freeze("imported the 318 templated CUAD questions")


def freeze(notes: str = "") -> None:
    vs = versions()
    n = (vs[-1]["version"] + 1) if vs else 1
    cases = read_cases()
    for c in cases:
        if c["added_in"] == 0:  # pending additions get the new version number
            c["added_in"] = n
    write_cases(cases)
    act = [c for c in cases if c["status"] == "active"]
    sha = hashlib.sha1(json.dumps(sorted((c["id"], c["question"], repr(c.get("gold_spans")), c["contract_fingerprint"] or "") for c in act)).encode()).hexdigest()[:12]
    by: dict[str, int] = {}
    for c in act:
        by[c["source"]] = by.get(c["source"], 0) + 1
    vs.append({"version": n, "created": time.strftime("%Y-%m-%d"), "n_cases": len(act), "sha1": sha, "counts_by_source": by, "notes": notes})
    VERSIONS.write_text(json.dumps(vs, indent=1))
    print(f"frozen v{n}: {len(act)} active cases, sha1 {sha}, {by}")


def paraphrase(split: str, limit: int | None, model: str) -> None:
    cases = read_cases()
    done = {c["parent_id"] for c in cases if c["source"] == "paraphrase_llm"}
    src = [c for c in cases if c["source"] == "template" and c["split"] == split and c["type"] == "scoped_answerable" and c["id"] not in done][:limit]
    llm = LLM(backend="openai")
    system = ("You rewrite one question about a commercial contract the way a busy colleague would type it into a search box: informal, "
              "shorter or longer than the original, different wording and word order. Keep the company name exactly as given so the contract "
              "can be identified, keep the meaning identical, add no new constraints, and do not mention a clause number. "
              'Return only JSON: {"question": "<rewrite>"}')

    def one(c):
        raw = llm.complete(model, system, f"Original question: {c['question']}", max_tokens=120)
        q = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))["question"].strip()
        return c, q
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, src))
    new = []
    for c, q in res:
        if not q or q.lower() == c["question"].lower():
            continue
        new.append({**c, "id": _next_id(cases + new, "p"), "question": q, "source": "paraphrase_llm", "added_in": 0, "parent_id": c["id"]})
    write_cases(cases + new)
    print(f"added {len(new)} paraphrases for split={split} (pending; run `freeze`)")


def add(contract: str, question: str, gold: str, qtype: str, source: str, split: str | None, category: str) -> None:
    corp = corpus()
    c = corp[contract]
    spans = []
    if qtype == "scoped_answerable":
        norm = lambda s: re.sub(r"\s+", " ", s)
        text, flat, mp = c["text"], [], []  # whitespace-collapsed text with a map back to original offsets
        prev_space = False
        for i, ch in enumerate(text):
            if ch.isspace():
                if prev_space: continue
                flat.append(" "); mp.append(i); prev_space = True
            else:
                flat.append(ch); mp.append(i); prev_space = False
        flat_s = "".join(flat)
        k = flat_s.find(norm(gold).strip())
        if k < 0:
            raise SystemExit("gold text not found verbatim (whitespace-insensitive) in the contract")
        end = k + len(norm(gold).strip()) - 1
        spans = [{"start": mp[k], "end": mp[end] + 1}]
    cases = read_cases()
    cases.append({"id": _next_id(cases, "f"), "split": split or c["split"], "type": qtype, "category": category, "question": question,
                  "contract_id": contract, "expected_action": "answer" if qtype == "scoped_answerable" else "abstain", "gold_spans": spans,
                  "contract_fingerprint": fingerprint(c), "source": source, "added_in": 0, "status": "active", "parent_id": None})
    write_cases(cases)
    print("added", cases[-1]["id"], "(pending; run `freeze`)", spans)


def stale() -> list[dict]:
    corp = corpus()
    out = [c for c in read_cases() if c["status"] == "active" and c.get("contract_id") and c.get("contract_fingerprint")
           and (c["contract_id"] not in corp or fingerprint(corp[c["contract_id"]]) != c["contract_fingerprint"])]
    print(f"{len(out)} stale cases (contract changed or removed)", [c["id"] for c in out[:10]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init"); sub.add_parser("status"); sub.add_parser("stale")
    f = sub.add_parser("freeze"); f.add_argument("--notes", default="")
    p = sub.add_parser("paraphrase"); p.add_argument("--split", default="test"); p.add_argument("--limit", type=int); p.add_argument("--model", default="gemini-3.8-flash")
    a = sub.add_parser("add"); a.add_argument("--contract", required=True); a.add_argument("--question", required=True); a.add_argument("--gold", default="")
    a.add_argument("--type", default="scoped_answerable"); a.add_argument("--source", default="freeform_human"); a.add_argument("--split"); a.add_argument("--category", default="")
    x = ap.parse_args()
    if x.cmd == "init": init()
    elif x.cmd == "freeze": freeze(x.notes)
    elif x.cmd == "paraphrase": paraphrase(x.split, x.limit, x.model)
    elif x.cmd == "add": add(x.contract, x.question, x.gold, x.type, x.source, x.split, x.category)
    elif x.cmd == "stale": stale()
    else:
        for v in versions():
            print(v)
        print("pending (unfrozen):", sum(c["added_in"] == 0 for c in read_cases()))


if __name__ == "__main__":
    main()
