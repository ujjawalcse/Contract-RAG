"""Adaptive context selection: how many characters of a contract to show the generator depends on the query, not a fixed 3,000/6,000.

Inputs are the ranked chunk indices and their RRF scores for one query inside one contract. Chunks tile the contract, so index i+-1 are
the text immediately before/after chunk i (same contract). Strategies:
  fixed      : top chunks until `budget` characters (the previous behaviour)
  neighbours : fixed(base), then add the +-hood neighbours of the top_n ranked chunks up to `cap` (repairs clauses cut at a chunk edge)
  ratio      : chunks whose score >= ratio * top score, between `floor` and `cap` characters (confident query -> small context)
  combo      : ratio selection, then neighbours of the top_n chunks, capped
"""
from __future__ import annotations

import numpy as np


# Clause types differ in how long their text is (CUAD gold spans: governing law ~200 chars, insurance / IP ownership / revenue sharing
# 1,000+). Tiers were set from the dev split's gold-span lengths plus general contract knowledge, not from the test split.
TIER_BUDGET = {"short": 3000, "medium": 5000, "long": 7500}
CATEGORY_TIER = {
    "Governing Law": "short", "Renewal Term": "short", "Notice Period To Terminate Renewal": "short", "Termination For Convenience": "short",
    "Anti-Assignment": "short", "Change Of Control": "short", "Non-Compete": "short", "Volume Restriction": "short",
    "Audit Rights": "medium", "Exclusivity": "medium", "Warranty Duration": "medium", "Minimum Commitment": "medium", "License Grant": "medium",
    "Insurance": "long", "Cap On Liability": "long", "Uncapped Liability": "long", "Liquidated Damages": "long",
    "Ip Ownership Assignment": "long", "Post-Termination Services": "long", "Revenue/Profit Sharing": "long",
}


def category_budget(category: str | None, default: int = 5000) -> int:
    return TIER_BUDGET[CATEGORY_TIER[category]] if category in CATEGORY_TIER else default


def _size(chunks, i: int) -> int:
    return chunks[i].end - chunks[i].start


def _fill(chunks, idx, budget: int) -> list[int]:
    out, tot = [], 0
    for i in idx:
        n = _size(chunks, i)
        if out and tot + n > budget:
            break
        out.append(int(i)); tot += n
    return out


def _add_neighbours(chunks, idx, chosen: list[int], top_n: int, hood: int, cap: int) -> list[int]:
    chosen = list(chosen)
    have, tot = set(chosen), sum(_size(chunks, i) for i in chosen)
    for r in range(min(top_n, len(idx))):
        c = int(idx[r])
        for d in range(1, hood + 1):
            for j in (c - d, c + d):
                if 0 <= j < len(chunks) and j not in have and chunks[j].contract_id == chunks[c].contract_id:
                    n = _size(chunks, j)
                    if tot + n <= cap:
                        chosen.append(j); have.add(j); tot += n
    return chosen


def select(chunks, idx, scores, strategy: str = "fixed", budget: int = 3000, base: int = 3000, cap: int = 6000, top_n: int = 3,
           hood: int = 1, ratio: float = 0.5, floor: int = 2000, category: str | None = None) -> list[int]:
    if strategy == "fixed":
        return _fill(chunks, idx, budget)
    if strategy == "category":  # budget set by the detected clause type
        return _fill(chunks, idx, category_budget(category))
    if strategy == "category+nbr":
        return _add_neighbours(chunks, idx, _fill(chunks, idx, category_budget(category)), top_n, hood, cap=category_budget(category) + 1500)
    if strategy == "neighbours":
        return _add_neighbours(chunks, idx, _fill(chunks, idx, base), top_n, hood, cap)
    sc = np.asarray(scores, dtype=float)
    keep = [int(i) for i, s in zip(idx, sc) if s >= ratio * sc[0]]
    sel = _fill(chunks, keep, cap)
    if sum(_size(chunks, i) for i in sel) < floor:
        sel = _fill(chunks, idx, floor)
    if strategy == "ratio":
        return sel
    if strategy == "combo":
        return _add_neighbours(chunks, idx, sel, top_n, hood, cap)
    raise ValueError(strategy)


def merge(chunks, chosen: list[int]) -> list[tuple[int, int, int]]:
    """Reading-order spans (start, end, rank_of_first_chunk): contiguous chunks are joined into one excerpt."""
    order = sorted(set(chosen), key=lambda i: (chunks[i].contract_id, chunks[i].start))
    spans: list[list[int]] = []
    for i in order:
        c = chunks[i]
        if spans and spans[-1][3] == c.start and spans[-1][4] == c.contract_id:
            spans[-1][3] = c.end
        else:
            spans.append([i, c.start, c.end, c.end, c.contract_id])
    return [(s[1], s[3], s[0]) for s in spans]
