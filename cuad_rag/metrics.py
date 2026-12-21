"""Chunk-level retrieval metrics that are comparable across chunkers (all judged by character offsets)."""
from __future__ import annotations


def is_relevant(c_start: int, c_end: int, spans: list[dict]) -> bool:
    """A chunk is relevant if it covers >= min(50% of a gold span, 150 chars) of that span.

    The 150-char floor stops tiny chunks being punished for long clauses; the 50% cap stops a
    chunk that merely touches a span's edge counting as a hit.
    """
    for sp in spans:
        ov = min(c_end, sp["end"]) - max(c_start, sp["start"])
        if ov >= min(0.5 * (sp["end"] - sp["start"]), 150):
            return True
    return False


def coverage(retrieved: list[tuple[int, int]], spans: list[dict]) -> float:
    """Fraction of gold characters covered by the union of retrieved chunks."""
    total = sum(sp["end"] - sp["start"] for sp in spans)
    if not total:
        return 0.0
    cov = 0
    for sp in spans:
        merged: list[list[int]] = []
        for s, e in sorted((max(s, sp["start"]), min(e, sp["end"])) for s, e in retrieved if min(e, sp["end"]) > max(s, sp["start"])):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        cov += sum(e - s for s, e in merged)
    return cov / total
