"""Build the evaluation question set from CUAD gold labels.

Question types (each carries the *expected system behaviour*):
  scoped_answerable    names the contract; gold = CUAD evidence spans          -> answer
  scoped_unanswerable  names the contract; CUAD has no annotation for it       -> abstain
  ambiguous_company    no contract named ("What is the notice period?")        -> clarify (which company/agreement?)
  ambiguous_contract   names a company that has several agreements, no variant -> clarify (which agreement?)
  corpus_wide          explicitly portfolio-wide ("across all agreements")     -> answer over the whole corpus (no clarification)

Run: uv run python -m cuad_rag.evalset
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .corpus import SUFFIX_RE

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data/processed/corpus.jsonl"
OUT = ROOT / "data/eval/eval.jsonl"
SEED = 7

# CUAD category -> natural-language question. {ref} is how the user refers to the contract.
TEMPLATES = {
    "Governing Law": "Which law governs {ref}?",
    "Anti-Assignment": "Can either party assign {ref} to a third party without consent?",
    "Cap On Liability": "Is there a cap on liability under {ref}, and what is it?",
    "Audit Rights": "What audit or inspection rights are provided in {ref}?",
    "Renewal Term": "What is the renewal term of {ref}?",
    "Termination For Convenience": "Can a party terminate {ref} without cause?",
    "Insurance": "What insurance must be maintained under {ref}?",
    "Minimum Commitment": "What minimum purchase or volume commitment applies under {ref}?",
    "Post-Termination Services": "What must the parties do after {ref} ends (transition or wind-down duties)?",
    "Warranty Duration": "How long do the warranties last under {ref}?",
    "Notice Period To Terminate Renewal": "How much notice is needed to stop {ref} from renewing?",
    "Exclusivity": "Does {ref} impose any exclusivity obligations?",
    "Change Of Control": "What happens under {ref} if a party undergoes a change of control?",
    "Uncapped Liability": "Are there liabilities under {ref} that are not subject to any cap?",
    "Non-Compete": "Does {ref} restrict a party from competing?",
    "Ip Ownership Assignment": "Who owns the intellectual property developed under {ref}?",
    "Revenue/Profit Sharing": "How are revenues or profits shared under {ref}?",
    "Liquidated Damages": "Does {ref} specify liquidated damages?",
    "Volume Restriction": "Are there volume restrictions in {ref}?",
    "License Grant": "What license rights are granted under {ref}?",
}
UNSCOPED_REFS = ["the agreement", "the contract", "our agreement", "this contract"]
PER_CATEGORY = {  # (answerable, unanswerable, ambiguous_company, corpus_wide)
    "dev": (3, 1, 1, 0),
    "test": (6, 2, 2, 1),
}


def short_name(company: str) -> str | None:
    """Human way to name the company in a question, or None if the stored name is unusable."""
    name = re.sub(r"\s+", " ", SUFFIX_RE.sub(" ", company)).strip(" ,.-")
    if " " not in name and len(name) > 14:  # run-together names (NYLIACVARIABLEANNUITY...) nobody would type
        return None
    if name.isupper() or name.islower():
        name = name.title()
    return name or None


def contract_ref(c: dict, with_variant: bool) -> str | None:
    name = short_name(c["company"])
    if not name:
        return None
    ref = f"the {name} {c['agreement_type'].lower()}"
    if with_variant and c["variant"]:
        ref += f" (no. {c['variant']})" if c["variant"].isdigit() else f" ({c['variant']})"
    return ref


def merge_spans(answers: list[dict]) -> list[dict]:
    spans = sorted((a["start"], a["start"] + len(a["text"])) for a in answers)
    out: list[list[int]] = []
    for s, e in spans:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [{"start": s, "end": e} for s, e in out]


def build() -> list[dict]:
    rng = random.Random(SEED)
    contracts = [json.loads(l) for l in CORPUS.open()]
    by_company = defaultdict(list)
    for c in contracts:
        by_company[c["company_key"]].append(c)
    multi = {k: v for k, v in by_company.items() if len(v) > 1}
    rows: list[dict] = []

    def add(kind, split, c, cat, question, action, **extra):
        rows.append({"id": f"q{len(rows):04d}", "split": split, "type": kind, "category": cat,
                     "question": question, "contract_id": c["contract_id"] if c else None,
                     "expected_action": action, **extra})

    for split, (n_ans, n_unans, n_amb, n_wide) in PER_CATEGORY.items():
        pool = [c for c in contracts if c["split"] == split and contract_ref(c, True)]
        for cat, tpl in TEMPLATES.items():
            has = [c for c in pool if c["answers"].get(cat)]
            lacks = [c for c in pool if not c["answers"].get(cat)]
            rng.shuffle(has), rng.shuffle(lacks)
            for c in has[:n_ans]:
                # same-company siblings need the variant in the ref, otherwise the question is ambiguous
                add("scoped_answerable", split, c, cat, tpl.format(ref=contract_ref(c, True)), "answer",
                    gold_spans=merge_spans(c["answers"][cat]))
            for c in lacks[:n_unans]:
                add("scoped_unanswerable", split, c, cat, tpl.format(ref=contract_ref(c, True)), "abstain", gold_spans=[])
            # ambiguous_company: same intent, company dropped; keep the hidden intended contract for follow-up eval
            for c in has[n_ans:n_ans + n_amb]:
                add("ambiguous_company", split, c, cat, tpl.format(ref=rng.choice(UNSCOPED_REFS)), "clarify",
                    gold_spans=merge_spans(c["answers"][cat]), intended_contract=c["contract_id"])
            for c in has[n_ans + n_amb:n_ans + n_amb + n_wide]:
                add("corpus_wide", split, None, cat,
                    "Across all agreements in the portfolio: " + tpl.format(ref="each agreement"), "corpus_wide",
                    gold_contracts=[x["contract_id"] for x in contracts if x["answers"].get(cat)])

    # same company, several agreements, no variant given -> must ask which agreement
    cats = list(TEMPLATES)
    for key, group in sorted(multi.items()):
        # ambiguous only if several agreements of the *same type* exist (the type is named in the question)
        same = defaultdict(list)
        for g in group:
            same[g["agreement_type"]].append(g)
        group = max(same.values(), key=len)
        c0 = group[0]
        ref = contract_ref(c0, with_variant=False)
        if not ref or len(group) < 2:
            continue
        split = "dev" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 5 < 2 else "test"
        for cat in rng.sample(cats, 2):
            add("ambiguous_contract", split, None, cat, TEMPLATES[cat].format(ref=ref), "clarify",
                candidate_contracts=[g["contract_id"] for g in group])
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    from collections import Counter
    print(f"{len(rows)} questions -> {OUT.relative_to(ROOT)}")
    for (split, kind), n in sorted(Counter((r["split"], r["type"]) for r in rows).items()):
        print(f"  {split:4} {kind:20} {n}")
    for kind in ["scoped_answerable", "scoped_unanswerable", "ambiguous_company", "ambiguous_contract", "corpus_wide"]:
        ex = next(r for r in rows if r["type"] == kind)
        print(f"  e.g. [{kind}] {ex['question']}")


if __name__ == "__main__":
    main()
