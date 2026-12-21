"""Drop retrieved chunks whose text repeats a higher-ranked chunk (a clause restated in an exhibit, repeated boilerplate), so the freed
character budget goes to the next-best chunk. Exact match after normalisation, or 5-gram Jaccard above `threshold` for chunks of at least
`min_chars` normalised characters (shorter chunks are only removed on an exact match, since short texts overlap by chance)."""
from __future__ import annotations

import re


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def shingles(n: str, k: int = 5) -> set[str]:
    w = n.split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def dedup_order(order: list[int], texts: dict[int, str], threshold: float = 0.6, min_chars: int = 80) -> tuple[list[int], int]:
    """Keep rank order, drop repeats. Returns (kept chunk ids, number dropped)."""
    kept, kn, ks, dropped = [], [], [], 0
    for i in order:
        n = norm(texts[i])
        sh = shingles(n) if len(n) >= min_chars else None
        dup = any(n == m or (sh is not None and s is not None and len(sh & s) / len(sh | s) > threshold) for m, s in zip(kn, ks))
        if dup:
            dropped += 1
            continue
        kept.append(i); kn.append(n); ks.append(sh)
    return kept, dropped
