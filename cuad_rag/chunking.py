"""Chunkers that keep character offsets into the source text.

Every chunk is a (start, end) span of the original contract text, so relevance can be
judged against CUAD's gold answer offsets independent of how the text was split.
"""
from __future__ import annotations

from dataclasses import dataclass

SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]


@dataclass(frozen=True)
class Chunk:
    contract_id: str
    start: int
    end: int
    text: str


def _atoms(text: str, s: int, e: int, seps: list[str], size: int) -> list[tuple[int, int]]:
    """Recursively split text[s:e] at the coarsest separator until every piece fits `size`.

    The separator stays attached to the piece before it, so spans tile the text with no gaps.
    """
    if e - s <= size:
        return [(s, e)]
    if not seps:  # no separator left: hard cut
        return [(i, min(i + size, e)) for i in range(s, e, size)]
    sep, rest = seps[0], seps[1:]
    out, pos = [], s
    while pos < e:
        j = text.find(sep, pos, e)
        cut = e if j == -1 else j + len(sep)
        out.extend(_atoms(text, pos, cut, rest, size) if cut - pos > size else [(pos, cut)])
        pos = cut
    return out


def recursive_split(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """LangChain-style recursive character splitting with overlap, returning offset spans."""
    assert 0 <= overlap < size
    atoms = _atoms(text, 0, len(text), SEPARATORS, size)
    spans, i = [], 0
    while i < len(atoms):
        j, start = i, atoms[i][0]
        while j < len(atoms) and atoms[j][1] - start <= size:
            j += 1
        j = max(j, i + 1)
        spans.append((start, atoms[j - 1][1]))
        if j >= len(atoms):
            break
        # next chunk starts with trailing atoms of this one totalling <= overlap chars
        k = j
        while k - 1 > i and atoms[j - 1][1] - atoms[k - 1][0] <= overlap:
            k -= 1
        i = k if k > i else j
    return spans


def chunk_contract(contract_id: str, text: str, size: int, overlap: int) -> list[Chunk]:
    return [Chunk(contract_id, s, e, text[s:e]) for s, e in recursive_split(text, size, overlap)]


# --- contextual headers -----------------------------------------------------------------------------
import re  # noqa: E402

HEAD_RE = re.compile(
    r"^[ \t]*(?:(?:ARTICLE|Article|SECTION|Section)[ \t]+[0-9IVXivx]+[.:)]?[ \t]*[-:.]?[ \t]*[^\n]{0,70}"
    r"|\d{1,2}(?:\.\d{1,2})?[.)]?[ \t]+[A-Z][A-Za-z ,;&/'-]{2,60}\.?)[ \t]*$",
    re.M,
)


def headings(text: str) -> list[tuple[int, str]]:
    """(position, heading) pairs found by a regex over article/section-style lines."""
    return [(m.start(), re.sub(r"\s+", " ", m.group(0)).strip()) for m in HEAD_RE.finditer(text)]


def contextual_text(chunk: Chunk, meta: dict, heads: list[tuple[int, str]], with_section: bool) -> str:
    """Text that is *indexed* for a chunk: a short header followed by the chunk. The span is unchanged."""
    year = (meta.get("date") or "")[:4]
    h = f"Contract: {meta['company']} - {meta['agreement_type']}" + (f" ({year})" if year else "")
    if with_section:
        cur = None
        for pos, name in heads:
            if pos > chunk.start:
                break
            cur = name
        if cur:
            h += f" | Section: {cur[:80]}"
    return h + "\n" + chunk.text
