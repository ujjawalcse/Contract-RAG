"""Semantic chunking: break where adjacent sentence windows are least similar.

1. legal-aware sentence split (offset-preserving; protects Inc./No./Sec./initials and "5." numbering)
2. embed every sentence (bge-small); distance_i = 1 - cos(mean of sentences i-1..i, mean of i+1..i+2)
3. break after sentence i if distance_i is in the top (100-pct)% of that contract's distances, subject to
   min_chars (no tiny chunks) and max_chars (forced break)

Run: uv run python -m cuad_rag.semantic --split dev
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .chunk_eval import evaluate, load
from .chunking import Chunk, chunk_contract, contextual_text, headings, recursive_split
from .retrieval import CACHE, Index, embedder

ROOT = Path(__file__).resolve().parent.parent
ABBR = set("inc corp co ltd llc lp no nos sec art fig mr mrs dr st vs etc al approx dept ref para cl pp vol".split())
BOUNDARY = re.compile(r"([.;?!])\s+(?=[A-Z(\"\[0-9])|\n\s*\n")
MIN_SENT = 40
BUDGET = 3000


def sentences(text: str) -> list[tuple[int, int]]:
    cuts, pos = [], 0
    for m in BOUNDARY.finditer(text):
        if m.group(1) == ".":
            word = re.findall(r"[A-Za-z0-9.]+$", text[pos:m.start()] + ".")[-1].rstrip(".").lower()
            if word in ABBR or len(word) == 1 or re.fullmatch(r"\d+(\.\d+)*", word):  # abbreviation / initial / "5."
                continue
        cuts.append(m.end())
    cuts.append(len(text))
    spans, s = [], 0
    for c in cuts:
        if c <= s:
            continue
        if spans and c - s < MIN_SENT:  # merge fragments into the previous sentence
            spans[-1] = (spans[-1][0], c)
        else:
            spans.append((s, c))
        s = c
    return spans


def sentence_embeddings(contracts: list[dict], atoms: dict[str, list[tuple[int, int]]], tag: str) -> dict[str, np.ndarray]:
    key = hashlib.sha1((tag + "".join(sorted(atoms))).encode()).hexdigest()[:16]
    path = CACHE / f"sent_{key}.npz"
    if path.exists():
        z = np.load(path)
        return {c["contract_id"]: z[str(i)] for i, c in enumerate(contracts)}
    flat = [c["text"][s:e] for c in contracts for s, e in atoms[c["contract_id"]]]
    vecs = embedder().encode(flat, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    out, k = {}, 0
    for c in contracts:
        n = len(atoms[c["contract_id"]])
        out[c["contract_id"]] = vecs[k:k + n]
        k += n
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{str(i): out[c["contract_id"]] for i, c in enumerate(contracts)})
    return out


def semantic_split(text: str, atoms: list[tuple[int, int]], embs: np.ndarray, pct: float, min_chars: int, max_chars: int):
    n = len(atoms)
    if n < 3:
        return [(0, len(text))]
    def mean(a, b):
        v = embs[a:b].mean(0)
        return v / (np.linalg.norm(v) + 1e-9)
    dist = np.array([1 - mean(max(0, i - 1), i + 1) @ mean(i + 1, min(n, i + 3)) for i in range(n - 1)])
    thr = np.percentile(dist, pct)
    spans, start, size = [], atoms[0][0], 0
    for i, (s, e) in enumerate(atoms):
        if size and size + (e - s) > max_chars:  # forced break before this sentence
            spans.append((start, s))
            start, size = s, 0
        size += e - s
        if size >= min_chars and i < n - 1 and dist[i] >= thr:
            spans.append((start, e))
            start, size = e, 0
    if start < len(text):
        spans.append((start, len(text)))
    out = []  # a single sentence longer than max_chars is split recursively
    for s, e in spans:
        out.extend([(s, e)] if e - s <= max_chars else [(s + a, s + b) for a, b in recursive_split(text[s:e], max_chars, 0)])
    return out


def integrity(chunks: list[Chunk], qs: list[dict], max_len: int = 800) -> float:
    """Share of gold evidence spans (<= max_len chars) that sit wholly inside a single chunk."""
    by = {}
    for ch in chunks:
        by.setdefault(ch.contract_id, []).append(ch)
    ok = n = 0
    for q in qs:
        cs = by[q["contract_id"]]
        starts = [c.start for c in cs]
        for sp in q["gold_spans"]:
            if sp["end"] - sp["start"] > max_len:
                continue
            n += 1
            j = bisect.bisect_right(starts, sp["start"])
            ok += any(cs[k].start <= sp["start"] and cs[k].end >= sp["end"] for k in range(max(0, j - 3), min(len(cs), j + 1)))
    return ok / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--pcts", type=float, nargs="+", default=[60, 75, 90])
    ap.add_argument("--min-chars", type=int, default=150)
    ap.add_argument("--max-chars", type=int, default=1200)
    args = ap.parse_args()
    contracts, qs = load(args.split)
    meta = {c["contract_id"]: c for c in contracts}
    heads = {c["contract_id"]: headings(c["text"]) for c in contracts}
    hdr = lambda ch: contextual_text(ch, meta[ch.contract_id], heads[ch.contract_id], True)
    atoms = {c["contract_id"]: sentences(c["text"]) for c in contracts}
    n_sent = sum(len(v) for v in atoms.values())
    print(f"split={args.split} sentences={n_sent} mean sentence {sum(c['n_chars'] for c in contracts) / n_sent:.0f} chars", flush=True)
    embs = sentence_embeddings(contracts, atoms, f"{args.split}")

    systems = {}
    for size in (400, 800):
        systems[f"recursive {size}/0"] = [ch for c in contracts for ch in chunk_contract(c["contract_id"], c["text"], size, 0)]
    for pct in args.pcts:
        ch = []
        for c in contracts:
            cid = c["contract_id"]
            ch += [Chunk(cid, s, e, c["text"][s:e]) for s, e in semantic_split(c["text"], atoms[cid], embs[cid], pct, args.min_chars, args.max_chars)]
        systems[f"semantic p{int(pct)} (min{args.min_chars}/max{args.max_chars})"] = ch

    rows = []
    for name, chunks in systems.items():
        sizes = [c.end - c.start for c in chunks]
        integ = integrity(chunks, qs)
        index = Index(chunks, tag=f"sem-{name}-{args.split}", texts=[hdr(c) for c in chunks])
        print(f"{name}: {len(chunks)} chunks, mean {np.mean(sizes):.0f} / median {np.median(sizes):.0f} chars, gold spans intact {integ:.1%}", flush=True)
        for mode in ["bm25", "dense", "hybrid"]:
            for scope_name, scoped in [("no_filter", False), ("oracle_contract", True)]:
                m = evaluate(index, qs, mode, scoped, BUDGET)
                row = {"split": args.split, "system": name, "mode": mode, "scope": scope_name, "n_chunks": len(chunks),
                       "mean_chars": int(np.mean(sizes)), "gold_intact": round(integ, 3), **m}
                rows.append(row)
                print(json.dumps(row), flush=True)
    (ROOT / f"results/semantic_eval_{args.split}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
