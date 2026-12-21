"""Query scoping: decide whether a question names a contract, and if not, ask a *useful* clarifying question.

Outcomes:
  resolved        exactly one contract identified -> retrieve inside it (metadata filter)
  corpus_wide     the user explicitly asks about the whole portfolio -> no clarification
  clarify         question is ambiguous. The clarification is query-aware:
                    * company unknown   -> likely contracts (ranked by whether they actually contain the clause)
                                           plus agreement-type facets so the user can narrow instead of scrolling
                    * company has several agreements of the named type -> list them (type, date, variant)

The resolver is deterministic and cheap (no LLM call); `ranker` plugs in retrieval for the ranking step.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable

from .corpus import SUFFIX_RE
from .evalset import short_name

TYPE_WORDS = {
    "supply": ["supply", "supplier"],
    "maintenance": ["maintenance", "support"],
    "service": ["service", "services"],
    "distribution": ["distributor", "distribution"],
    "manufacturing": ["manufacturing", "manufacture"],
    "outsourcing": ["outsourcing", "outsource"],
}
WIDE_RE = re.compile(r"\b(across (all|every|the)|in the portfolio|which (of (our|the) )?(contracts|agreements)|"
                     r"all (of )?(our|the)( \w+){0,2} (contracts|agreements)|every (contract|agreement))\b", re.I)
MAX_LISTED = 5
SUFFIX_TOKENS = "inc incorporated corp corporation co company ltd llc lp plc sa holdings holding group the".split()


def compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def aliases(company: str) -> set[str]:
    """Letters-only aliases for a company: full name, name without legal suffix, short display name."""
    out = {compact(company)}
    sn = short_name(company)
    if sn:
        out.add(compact(sn))
    base = compact(company)
    for suf in SUFFIX_TOKENS:  # LIMEENERGYCO -> limeenergy ; "Acme Inc" -> acme
        if base.endswith(suf) and len(base) - len(suf) >= 4:
            out.add(base[: -len(suf)])
    return {a for a in out if len(a) >= 4}


@dataclass
class Decision:
    status: str  # resolved | corpus_wide | clarify
    contract_id: str | None = None
    reason: str | None = None
    message: str | None = None
    options: list[dict] = field(default_factory=list)  # contracts offered to the user
    facets: dict[str, int] = field(default_factory=dict)  # agreement-type -> count
    n_candidates: int = 0


class ScopeResolver:
    def __init__(self, contracts: list[dict], ranker: Callable[[str, list[str]], list[str]] | None = None):
        self.contracts = {c["contract_id"]: c for c in contracts}
        self.ranker = ranker
        self.alias_to_key: dict[str, str] = {}
        self.by_company: dict[str, list[dict]] = defaultdict(list)
        for c in contracts:
            self.by_company[c["company_key"]].append(c)
            for a in aliases(c["company"]):
                self.alias_to_key.setdefault(a, c["company_key"])
        owners: dict[str, set[str]] = defaultdict(set)
        for c in contracts:
            words = (short_name(c["company"]) or "").split()
            for n in range(1, len(words)):
                a = compact("".join(words[:n]))
                if len(a) >= 5:
                    owners[a].add(c["company_key"])
        for a, keys in owners.items():  # only unambiguous prefixes, and never override a full alias
            if len(keys) == 1:
                self.alias_to_key.setdefault(a, next(iter(keys)))

    # -- parsing ---------------------------------------------------------------------------------
    def _companies(self, query: str) -> set[str]:
        # match aliases against runs of consecutive query tokens, so "Lime Energy" == "limeenergy" but
        # the alias "ability" cannot fire inside the word "liability"
        toks = re.findall(r"[a-z0-9]+", query.lower())
        hits = []
        for i in range(len(toks)):
            acc = ""
            for j in range(i, min(i + 6, len(toks))):
                acc += toks[j]
                if acc in self.alias_to_key:
                    hits.append((len(acc), self.alias_to_key[acc]))
        return {k for _, k in hits}  # prefix/full aliases of one company collapse to one key

    @staticmethod
    def _types(query: str) -> set[str]:
        q = query.lower()
        return {g for g, words in TYPE_WORDS.items() if any(re.search(rf"\b{w}\b", q) for w in words)}

    @staticmethod
    def _label(c: dict) -> str:
        bits = [c["company"], c["agreement_type"]]
        if c.get("variant"):
            bits.append(f"no. {c['variant']}" if c["variant"].isdigit() else c["variant"])
        if c.get("date"):
            bits.append(c["date"][:4])
        return " · ".join(bits)

    @staticmethod
    def _opt(c: dict) -> dict:
        return {"contract_id": c["contract_id"], "label": ScopeResolver._label(c), "company": c["company"],
                "agreement_type": c["agreement_type"], "date": c["date"], "variant": c.get("variant")}

    # -- main entry --------------------------------------------------------------------------------
    def decide(self, query: str) -> Decision:
        if WIDE_RE.search(query):
            return Decision("corpus_wide", reason="portfolio_wide_question")
        types = self._types(query)
        year = re.search(r"\b(19|20)\d{2}\b", query)
        variant = re.search(r"\bno\.?\s*(\d+)\b", query, re.I)  # "(no. 3)"; text variants like "(Part1)" matched below
        companies = self._companies(query)
        if len(companies) > 1:  # "Compare Sonos and Vapotherm ..." -> one contract at a time
            opts = [self._opt(self.by_company[k][0]) for k in sorted(companies)]
            return Decision("clarify", reason="multiple_companies", options=opts, n_candidates=len(opts),
                            message="That question mentions more than one company (" + ", ".join(o["company"] for o in opts)
                            + "). I answer about one contract at a time. Which one should I start with?")
        company = next(iter(companies), None)

        if company:
            pool = self.by_company[company]
            narrowed = [c for c in pool if not types or c["type_group"] in types] or pool
            if year:
                narrowed = [c for c in narrowed if c["date"] and c["date"].startswith(year.group(0))] or narrowed
            cq = compact(query)
            by_var = [c for c in narrowed if c.get("variant") and (
                (variant and c["variant"] == variant.group(1)) or (not c["variant"].isdigit() and compact(c["variant"]) in cq))]
            narrowed = by_var or narrowed
            if len(narrowed) == 1:
                return Decision("resolved", narrowed[0]["contract_id"], reason="company_matched")
            same_type = Counter(c["agreement_type"] for c in narrowed)
            if len(same_type) > 1 and not types:  # different agreement kinds: ask which kind
                reason, ask = "company_has_multiple_agreements", "Which agreement do you mean?"
            else:
                reason, ask = "several_agreements_of_same_type", "Which of these agreements do you mean?"
            name = short_name(narrowed[0]["company"]) or narrowed[0]["company"]
            return Decision("clarify", reason=reason, n_candidates=len(narrowed), options=[self._opt(c) for c in narrowed],
                            message=f"{name} has {len(narrowed)} matching agreements. {ask}")

        # no company: narrow by whatever the user did say (type / year), then rank by relevance
        pool = [c for c in self.contracts.values() if not types or c["type_group"] in types]
        if year:
            pool = [c for c in pool if c["date"] and c["date"].startswith(year.group(0))] or pool
        order = self.ranker(query, [c["contract_id"] for c in pool]) if self.ranker else [c["contract_id"] for c in pool]
        top = [self.contracts[i] for i in order[:MAX_LISTED]]
        facets = dict(Counter(c["type_group"] for c in pool).most_common())
        kind = f"{'/'.join(sorted(types))} " if types else ""
        msg = (f"Your question doesn't say which {kind}contract it is about, and {len(pool)} contracts are in scope. "
               f"Which company (or agreement) do you mean? Most likely matches: "
               + "; ".join(self._label(c) for c in top) + ".")
        if not types and len(facets) > 1:
            msg += " You can also narrow by agreement type: " + ", ".join(f"{k} ({v})" for k, v in facets.items()) + "."
        return Decision("clarify", reason="no_contract_specified", message=msg, options=[self._opt(c) for c in top],
                        facets=facets, n_candidates=len(pool))
