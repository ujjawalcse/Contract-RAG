"""Incremental document ingestion: chunk + header + embed each contract once, cache the result per contract, keep a manifest.

Why: the evaluation code embeds the whole corpus under one cache key, so adding or editing one contract re-embedded everything. Here the unit
is the contract. A contract is (re)processed only if its fingerprint (text + the metadata that goes into the chunk header) or the chunking /
embedding configuration changed; removed contracts drop out of the index and their vectors are deleted. BM25 is rebuilt from the text on
load (seconds for thousands of chunks), the dense vectors are loaded from the per-contract cache.

  manifest   data/index/manifest.json   {config, contracts: {contract_id: {fingerprint, n_chunks, ingested_at, ingest_version}}, history: [...]}
  vectors    data/index/vec/<contract_id>.<fingerprint16>.<config8>.npy

CLI:  uv run python -m cuad_rag.ingest --split test            # sync the manifest to the corpus (dry run with --dry-run)
      uv run python -m cuad_rag.ingest --demo                   # remove one contract, re-add it, show only that contract is re-embedded
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from .chunking import chunk_contract, contextual_text, headings
from .retrieval import EMBED_MODEL, Index, embedder

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data/index"
CONFIG = {"size": 400, "overlap": 0, "header": "meta+section", "embed_model": EMBED_MODEL}
CONFIG_HASH = hashlib.sha1(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:8]


def fingerprint(c: dict) -> str:
    """Changes when the text or anything that is written into the indexed header changes."""
    key = json.dumps([c["text"], c["company"], c["agreement_type"], (c.get("date") or "")[:4]])
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _safe(cid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", cid)


def _vec_path(cid: str, fp: str) -> Path:
    return INDEX_DIR / "vec" / f"{_safe(cid)}.{fp}.{CONFIG_HASH}.npy"


def prepare(c: dict):
    """Chunks and indexed texts for one contract."""
    heads = headings(c["text"])
    chunks = chunk_contract(c["contract_id"], c["text"], CONFIG["size"], CONFIG["overlap"])
    return chunks, [contextual_text(ch, c, heads, True) for ch in chunks]


def load_manifest() -> dict:
    p = INDEX_DIR / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {"config": CONFIG, "contracts": {}, "history": []}


def sync(contracts: list[dict], dry_run: bool = False) -> dict:
    """Bring the manifest and vector cache in line with `contracts`. Returns {added, updated, removed, unchanged, embedded_chunks}."""
    man = load_manifest()
    cfg_changed = man.get("config") != CONFIG
    old = {} if cfg_changed else man["contracts"]
    now = {c["contract_id"]: c for c in contracts}
    rep = {"added": [], "updated": [], "removed": [], "unchanged": 0, "embedded_chunks": 0, "config_changed": cfg_changed}
    for cid, c in now.items():
        fp = fingerprint(c)
        if cid in old and old[cid]["fingerprint"] == fp and _vec_path(cid, fp).exists():
            rep["unchanged"] += 1
            continue
        rep["updated" if cid in old else "added"].append(cid)
        if dry_run:
            continue
        chunks, texts = prepare(c)
        vecs = embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        (INDEX_DIR / "vec").mkdir(parents=True, exist_ok=True)
        for stale in (INDEX_DIR / "vec").glob(f"{_safe(cid)}.*.npy"):  # old versions of this contract
            stale.unlink()
        np.save(_vec_path(cid, fp), vecs)
        rep["embedded_chunks"] += len(chunks)
        old[cid] = {"fingerprint": fp, "n_chunks": len(chunks), "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "ingest_version": int(man.get("history", [{}])[-1].get("version", 0)) + 1 if man.get("history") else 1}
    for cid in [k for k in old if k not in now]:
        rep["removed"].append(cid)
        if not dry_run:
            for stale in (INDEX_DIR / "vec").glob(f"{_safe(cid)}.*.npy"):
                stale.unlink()
            del old[cid]
    if not dry_run and (rep["added"] or rep["updated"] or rep["removed"] or cfg_changed):
        ver = (man["history"][-1]["version"] + 1) if man.get("history") else 1
        man = {"config": CONFIG, "contracts": old,
               "history": man.get("history", []) + [{"version": ver, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "added": len(rep["added"]),
                                                    "updated": len(rep["updated"]), "removed": len(rep["removed"])}]}
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        (INDEX_DIR / "manifest.json").write_text(json.dumps(man, indent=1))
    return rep


def build(contracts: list[dict]):
    """Return (Index, chunks, indexed_texts) for `contracts`, embedding only contracts that are not cached yet."""
    sync(contracts)
    chunks, texts, vecs = [], [], []
    for c in contracts:
        ch, tx = prepare(c)
        chunks += ch
        texts += tx
        vecs.append(np.load(_vec_path(c["contract_id"], fingerprint(c))))
    return Index(chunks, texts=texts, vecs=np.vstack(vecs)), chunks, texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    contracts = [json.loads(l) for l in (ROOT / "data/processed/corpus.jsonl").open()]
    contracts = [c for c in contracts if a.split == "all" or c["split"] == a.split]
    if a.demo:
        t = time.time(); r = sync(contracts); print("initial sync:", {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}, f"{time.time() - t:.1f}s")
        r = sync(contracts); print("no change:   ", {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()})
        sub = contracts[1:]
        r = sync(sub); print("one removed: ", {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()})
        t = time.time(); r = sync(contracts); print("re-added:    ", {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}, f"{time.time() - t:.1f}s")
        edited = [dict(c) for c in contracts]; edited[0]["text"] = edited[0]["text"] + "\n\nAmendment No. 1 text."
        t = time.time(); r = sync(edited); print("one edited:  ", {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}, f"{time.time() - t:.1f}s")
        sync(contracts)
        return
    r = sync(contracts, a.dry_run)
    print({k: (v if not isinstance(v, list) else f"{len(v)} {v[:5]}") for k, v in r.items()})


if __name__ == "__main__":
    main()
