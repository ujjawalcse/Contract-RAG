"""Hand-written probe queries for the clarifier: messy phrasing, traps, and known limitations.

Unlike the template-generated eval set, these were NOT used to build the resolver, so they say more about
generalisation. Expected outcomes are (status, company-key substring the resolved contract must contain).

Run: uv run python -m cuad_rag.clarify_probe
"""
from __future__ import annotations

import json
from pathlib import Path

from .scope import ScopeResolver

ROOT = Path(__file__).resolve().parent.parent
R, C, W = "resolved", "clarify", "corpus_wide"
PROBES = [
    ("What's the termination notice in Sonos' manufacturing contract?", R, "sonos"),
    ("Does the Vapotherm deal have an exclusivity clause?", R, "vapotherm"),
    ("Under Electrameccanica Vehicles Corp's agreement, who pays for insurance?", R, "electrameccanica"),
    ("lime energy distributor agreement governing law", R, "limeenergy"),
    ("ATN International maintenance agreement renewal", R, "atninternational"),
    ("Apollo Endosurgery warranty period?", R, "apolloendosurgery"),
    ("Reynolds supply agreement insurance requirements", R, "reynolds"),
    ("Azul maintenance agreement no. 2 renewal term", R, "azul"),
    ("What's the notice period?", C, None),
    ("Can they terminate early?", C, None),
    ("Who is liable if the supplier delivers late?", C, None),
    ("What is the liability cap under this contract?", C, None),
    ("Is the company allowed to assign the agreement?", C, None),
    ("Which Cardlytics maintenance agreement allows audits?", C, None),
    ("What is the governing law in the Scansource distributor agreement?", C, None),
    ("Bellring Brands agreement warranty terms", C, None),
    ("Reynolds Consumer Products - what insurance is required?", C, None),
    ("Which contracts in our portfolio contain non-compete clauses?", W, None),
    ("Show me all of our supply agreements with uncapped liability", W, None),  # likely miss: phrase not covered
    ("Compare Sonos and Vapotherm on termination for convenience", C, None),  # multi-company
    ("Electromeccanica insurance requirements", R, "electrameccanica"),  # typo: no fuzzy matching yet
]


def main() -> None:
    contracts = [json.loads(l) for l in (ROOT / "data/processed/corpus.jsonl").open()]
    resolver = ScopeResolver(contracts)
    ok = 0
    for q, status, key in PROBES:
        d = resolver.decide(q)
        good = d.status == status and (key is None or (d.contract_id or "").lower().replace(" ", "").replace("_", "").startswith("") and key in (resolver.contracts[d.contract_id]["company_key"] if d.contract_id else ""))
        ok += good
        got = d.status + (f" -> {resolver.contracts[d.contract_id]['company']}" if d.contract_id else f" ({d.reason}, {d.n_candidates} cand.)" if d.reason else "")
        print(f"{'PASS' if good else 'FAIL'}  expected {status:11} got {got:60} | {q}")
    print(f"\n{ok}/{len(PROBES)} probes behave as intended")


if __name__ == "__main__":
    main()
