"""Per-query tracing and a monitoring summary.

Tracer.log writes one JSON line per question to logs/traces.jsonl: what was decided at every stage, what it cost and how long it took.
By default the question text is NOT stored (a hash and its length are), because contract questions can be sensitive; pass store_text=True
for a dev environment. `python -m cuad_rag.trace summary logs/traces.jsonl` turns a trace file into rates and latency percentiles and prints
warnings when a rate leaves its expected band.

Token usage is taken from the LLM client's counters, so it is exact only when queries run one at a time (the production service should read the
usage field of each API response instead). Prices are configurable below; they are the ones supplied for this project.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRICES = {"gemini-3.8-flash": (0.75, 3.75), "gemini-3.5-flash-lite": (0.30, 2.50)}  # USD per million tokens (input, output)
# expected bands from the test set; outside them is worth a look (a drift signal, not proof of a bug)
BANDS = {"refusal_rate": (0.0, 0.25), "clarify_rate": (0.0, 0.40), "abstain_rate": (0.0, 0.30), "invalid_rate": (0.0, 0.03),
         "citation_validity": (0.97, 1.0), "guard_edit_rate": (0.0, 0.10)}


class Tracer:
    def __init__(self, path: Path | str = ROOT / "logs/traces.jsonl", store_text: bool = False):
        self.path, self.store_text = Path(path), store_text
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, pipe, res) -> None:
        q = res.question
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "q_hash": hashlib.sha1(q.encode()).hexdigest()[:12], "q_len": len(q),
               "scope": res.scope, "route_layer": res.route_layer, "contract_id": res.contract_id, "status": res.status,
               "citations_valid": res.citations_valid, "n_blocks": len(res.blocks), "context_chars": sum(b.end - b.start for b in res.blocks),
               "flags": res.flags, "timings": {k: round(v, 4) for k, v in res.timings.items()}, "usage": res.usage,
               "prompt": pipe.prompt_name, "guard": bool(pipe.guard), "rerank": bool(pipe.reranker), "budget": pipe.budget}
        if self.store_text:
            rec["question"] = q
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0.0


def summary(path: str, gen_model: str = "gemini-3.8-flash") -> dict:
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    st = Counter(r["status"] for r in rows)
    resolved = [r for r in rows if r["scope"] == "resolved"]
    cv = [r["citations_valid"] for r in rows if r["citations_valid"] is not None]
    lat = {k: [r["timings"][k] for r in rows if k in r["timings"]] for k in ("router", "scope", "retrieve_rerank", "generate", "guard", "total")}
    pin, pout = PRICES[gen_model]
    cost = sum(r["usage"].get("input_tokens", 0) * pin + r["usage"].get("output_tokens", 0) * pout for r in rows) / 1e6
    s = {"queries": n, "refusal_rate": round(st["refused"] / n, 3), "clarify_rate": round(sum(r["scope"] in ("clarify", "corpus_wide") for r in rows) / n, 3),
         "abstain_rate": round(st["not_found"] / max(1, len(resolved)), 3), "invalid_rate": round(st["invalid"] / max(1, len(resolved)), 3),
         "citation_validity": round(sum(cv) / len(cv), 3) if cv else None,
         "guard_edit_rate": round(sum("edited" in r["flags"] for r in rows) / max(1, st["answered"]), 3),
         "dangling_reference_rate": round(sum("dangling_reference" in r["flags"] for r in rows) / max(1, st["answered"]), 3),
         "latency_s": {k: {"p50": round(pct(v, 0.5), 3), "p95": round(pct(v, 0.95), 3)} for k, v in lat.items() if v},
         "tokens": {"in": sum(r["usage"].get("input_tokens", 0) for r in rows), "out": sum(r["usage"].get("output_tokens", 0) for r in rows)},
         "approx_cost_usd": round(cost, 4), "approx_cost_per_query_usd": round(cost / n, 5)}
    s["warnings"] = [f"{k} = {s[k]} outside expected {lo}-{hi}" for k, (lo, hi) in BANDS.items() if s.get(k) is not None and not lo <= s[k] <= hi]
    return s


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "summary":
        print(json.dumps(summary(sys.argv[2]), indent=1))
    else:
        print(__doc__)
