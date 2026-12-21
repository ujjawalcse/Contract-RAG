"""Retrieval + grounded generation with verifiable citations and abstention.

Pipeline: scope the question (clarify / corpus-wide / resolved) -> retrieve inside the resolved contract with the best
chunking found so far -> build a numbered, budget-limited context -> LLM answers ONLY from it, quoting verbatim ->
deterministic check that every quote really occurs in the cited chunk.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_contract, contextual_text, headings
from .retrieval import Index
from .scope import ScopeResolver

ROOT = Path(__file__).resolve().parent.parent

STATUSES = ("answered", "not_found", "refused")  # v0 prompt only emits the first two


from .adaptive import category_budget
from .ingest import build as build_index


def load_prompt(name: str) -> str:
    """Prompts live only in prompts/<name>.txt; a new prompt version is a new file."""
    return (ROOT / "prompts" / f"{name}.txt").read_text().strip()


@dataclass
class Block:
    id: int
    contract_id: str
    start: int
    end: int
    text: str
    label: str


@dataclass
class Result:
    question: str
    scope: str  # resolved | clarify | corpus_wide
    clarification: str | None = None
    contract_id: str | None = None
    blocks: list[Block] = field(default_factory=list)
    status: str | None = None  # answered | not_found | refused | invalid
    answer: str | None = None
    citations: list[dict] = field(default_factory=list)
    citations_valid: float | None = None  # share of citations whose quote occurs verbatim in the cited excerpt
    raw: str | None = None
    flags: list[str] = field(default_factory=list)  # guard layer notes: hedge_to_abstain, regenerated, unsupported_after_guard, ...
    guard: list[dict] = field(default_factory=list)  # reviewer outputs, in order
    timings: dict = field(default_factory=dict)  # seconds per stage, set by Pipeline.answer
    usage: dict = field(default_factory=dict)  # LLM calls / tokens used for this answer (shared client: exact only for sequential use)
    route_layer: str | None = None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


class Pipeline:
    def __init__(self, contracts: list[dict], size: int = 400, overlap: int = 0, mode: str = "hybrid", budget: int = 3000,
                 prompt: str = "generation_v0", router=None, rewriter=None, budget_mode: str = "fixed", guard=None, reranker=None, reading_order: bool = False, ingest: bool = False, tracer=None, dedup: bool = False):
        self.dedup = dedup  # drop chunks whose text repeats a higher-ranked one before filling the budget (dedup.py)
        self.tracer = tracer  # optional trace.Tracer: one JSONL line per answered question (monitoring)
        self.last_route = None
        self.reranker, self.reading_order = reranker, reading_order  # optional cross-encoder over hybrid top-N; reading_order sorts the chosen excerpts by position in the contract
        self.guard = guard  # optional cuad_rag.guard.Guard
        self.budget_mode = budget_mode  # fixed | category (budget by detected clause type, see adaptive.py)
        self.rewriter = rewriter  # optional cuad_rag.rewrite.Rewriter: clause-type query expansion for retrieval (generation still sees the original question)
        self.router = router  # optional cuad_rag.router.Router; refusal intents never reach retrieval or the LLM
        self.mode, self.budget, self.prompt_name, self.system = mode, budget, prompt, load_prompt(prompt)
        self.meta = {c["contract_id"]: c for c in contracts}
        self.resolver = ScopeResolver(contracts)
        heads = {c["contract_id"]: headings(c["text"]) for c in contracts}
        chunks = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], size, overlap)]
        hdr = [contextual_text(ch, self.meta[ch.contract_id], heads[ch.contract_id], True) for ch in chunks]
        self.hdr = hdr  # contextual text per chunk, also what the reranker reads
        split = contracts[0]["split"] if len({c["split"] for c in contracts}) == 1 else "all"
        if ingest:  # per-contract cache + manifest (ingest.py): only new or changed contracts are embedded
            assert (size, overlap) == (400, 0), "ingest.py is configured for the final 400/0 chunking"
            self.index, chunks, hdr = build_index(contracts)
            self.hdr = hdr
        else:
            self.index = Index(chunks, tag=f"rec-{size}-{overlap}-{split}-header:meta+section", texts=hdr)

    def context(self, question: str, contract_id: str) -> list[Block]:
        query, cat = self.rewriter(question) if self.rewriter else (question, None)
        idx, _ = self.index.search(query, self.reranker.depth if self.reranker else 40, self.mode, {contract_id})
        if self.reranker:
            idx = [idx[j] for j in self.reranker.order(question, [self.hdr[i] for i in idx])]
        if self.dedup:
            from .dedup import dedup_order
            idx, _ = dedup_order([int(i) for i in idx], {int(i): self.index.chunks[i].text for i in idx})
        budget = category_budget(cat, self.budget) if self.budget_mode == "category" else self.budget
        blocks, tot = [], 0
        for i in idx:
            ch = self.index.chunks[i]
            n = ch.end - ch.start
            if blocks and tot + n > budget:
                break
            blocks.append(Block(len(blocks) + 1, ch.contract_id, ch.start, ch.end, ch.text, ""))
            tot += n
        if self.reading_order:
            blocks.sort(key=lambda b: b.start)
            for k, b in enumerate(blocks):
                b.id = k + 1
        c = self.meta[contract_id]
        for b in blocks:
            b.label = f"{c['company']} - {c['agreement_type']}, chars {b.start}-{b.end}"
        return blocks

    @staticmethod
    def render(blocks: list[Block]) -> str:
        return "\n\n".join(f"[{b.id}] ({b.label})\n{b.text.strip()}" for b in blocks)

    def answer(self, question: str, llm, model: str) -> Result:
        """Router -> scope -> retrieve (+rerank) -> generate -> optional guard. Records stage timings and token use on the Result."""
        tm: dict[str, float] = {}
        u0 = dict(getattr(llm, "usage", {}))
        clock = time.perf_counter
        t0 = clock()

        def finish(res: Result) -> Result:
            res.timings = {**tm, "total": clock() - t0}
            u1 = getattr(llm, "usage", {})
            res.usage = {k: u1.get(k, 0) - u0.get(k, 0) for k in ("calls", "input_tokens", "output_tokens")}
            if self.tracer:
                self.tracer.log(self, res)
            return res

        if self.router is not None:
            t = clock(); r = self.router.route(question); tm["router"] = clock() - t
            self.last_route = r
            if r.action == "refuse":
                return finish(Result(question, f"routed:{r.intent}", clarification=r.message, status="refused", route_layer=r.layer))
        t = clock(); d = self.resolver.decide(question); tm["scope"] = clock() - t
        if d.status != "resolved":
            return finish(Result(question, d.status, clarification=d.message))
        t = clock(); blocks = self.context(question, d.contract_id); tm["retrieve_rerank"] = clock() - t
        t = clock(); res = self.generate(question, blocks, llm, model, d.contract_id); tm["generate"] = clock() - t
        if self.guard:
            t = clock(); res = self.apply_guard(res, llm, model); tm["guard"] = clock() - t
        return finish(res)

    def apply_guard(self, res: Result, llm, model: str) -> Result:
        """Audit an answered result; keep it intact unless the guard finds a failing check (see guard.py)."""
        if res.status != "answered":
            return res
        rev = self.guard.review(llm, res.question, self.render(res.blocks), res.answer)
        res.guard.append(rev)
        if rev.get("error"):
            res.flags.append("guard_unavailable")
        if rev["dangling"]:
            res.flags.append("dangling_reference")
        if rev["decision"] == "abstain":
            res.flags.append("hedge_to_abstain")
            res.status = "not_found"
        elif rev["decision"] == "edit" and rev["revised_answer"].strip():
            by_id = {b.id: b for b in res.blocks}
            extra = [c for c in rev["added_citations"] if c.get("id") in by_id and len(norm(str(c.get("quote", "")))) >= 8]
            if all(norm(str(c["quote"])) in norm(by_id[c["id"]].text) for c in extra):
                res.flags.append("edited")
                res.answer, res.citations = rev["revised_answer"], res.citations + extra
            else:
                res.flags.append("edit_rejected_unverifiable_quote")
        return res

    def generate(self, question: str, blocks: list[Block], llm, model: str, contract_id: str | None = None) -> Result:
        """Call the model on given excerpts, parse the JSON and verify the citations. Also used with handcrafted excerpts."""
        raw = llm.complete(model, self.system, f"Question: {question}\n\nContext excerpts:\n\n{self.render(blocks)}")
        res = Result(question, "resolved", contract_id=contract_id, blocks=blocks, raw=raw)
        try:
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            res.status = j["status"] if j.get("status") in STATUSES else "invalid"
            res.answer, res.citations = j.get("answer", ""), j.get("citations", []) or []
        except Exception:
            res.status = "invalid"
            return res
        by_id = {b.id: b for b in blocks}
        ok = [isinstance(c, dict) and c.get("id") in by_id and norm(str(c.get("quote", ""))) in norm(by_id[c["id"]].text)
              and len(norm(str(c.get("quote", "")))) >= 8 for c in res.citations]
        res.citations_valid = sum(ok) / len(ok) if ok else None
        if res.status == "answered" and not any(ok):  # an answer with no verifiable citation is not accepted
            res.status = "invalid"
        return res
