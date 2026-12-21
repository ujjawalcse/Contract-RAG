"""Build the filtered corpus from CUAD v1.

Keeps commercial agreements relevant to an industrial manufacturer's
procurement/compliance teams (supply, maintenance, service, distribution,
manufacturing, outsourcing) and writes data/processed/corpus.jsonl.

Run: uv run python -m cuad_rag.corpus
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/extracted/CUAD_v1/CUAD_v1.json"
OUT = ROOT / "data/processed/corpus.jsonl"

# Agreement-type keywords, matched against the type segment of the title.
KEEP = {
    "supply": ["SUPPLY", "SUPPLIER"],
    "maintenance": ["MAINTENANCE"],
    "service": ["SERVICE"],
    "distribution": ["DISTRIBUTOR", "DISTRIBUTION"],
    "manufacturing": ["MANUFACTUR"],
    "outsourcing": ["OUTSOURC"],
}
# Types that match a keyword but are a different kind of agreement.
EXCLUDE = ["EMPLOYMENT", "CONSULTING", "LICENSE AGREEMENT", "LICENSING","SPONSORSHIP", "INDEMNITY", "INVESTMENT",
           "ADVISORY", "STRATEGIC ALLIANCE", "RESELLER", "FRANCHISE"]
DEV_FRACTION = 0.4  # split by contract (stable hash) so no contract leaks across splits

TITLE_A = re.compile(r"^(?P<company>.+?)_(?P<m>\d{2})_(?P<d>\d{2})_(?P<y>\d{4})-(?P<rest>.*)$")
TITLE_B = re.compile(r"^(?P<company>[^_]+)_(?P<ymd>\d{8})_(?P<form>.+?)_\d{6,8}_(?P<ex>EX[^_]*)_(?P<rest>[A-Za-z].*)$")
TITLE_C = re.compile(r"^(?P<company>.+?)\s+-\s+(?P<rest>.+)$")
TITLE_D = re.compile(r"^(?P<company>.+?[a-z.,])(?P<rest>[A-Z][A-Z ,&]{6,})$")
SUFFIX_RE = re.compile(r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LLC|LP|PLC|SA|HOLDINGS?|GROUP|THE)\b\.?", re.I)
AMEND_RE = re.compile(r"AMEND|SECONDAMENDMENT|POWEROF", re.I)


def parse_title(title: str) -> dict:
    """Return company_raw, date (ISO or None), agreement_type, variant, is_amendment.

    CUAD titles come in four shapes:
      A  ACME_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT
      B  AcmeInc_20191209_F-1_EX-10.16_11917878_EX-10.16_Supply Agreement2   (EDGAR style)
      C  Acme, Inc. - MANUFACTURING AGREEMENT
      D  XACCT Technologies, Inc.SUPPORT AND MAINTENANCE AGREEMENT
    """
    date, variant = None, None
    if m := TITLE_A.match(title):
        company, rest = m["company"], m["rest"]
        date = f"{m['y']}-{m['m']}-{m['d']}"
        rest = re.sub(r"^(EX|EXHIBIT)-[^-]+-", "", rest, flags=re.I)
    elif m := TITLE_B.match(title):
        company, rest = m["company"], m["rest"]
        d = m["ymd"]
        date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
        company = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", company)  # AcmeInc -> Acme Inc
    elif m := TITLE_C.match(title):
        company, rest = m["company"], m["rest"]
    elif m := TITLE_D.match(title):
        company, rest = m["company"], m["rest"]
    else:
        company, rest = title, title
    atype = rest.replace("_ ", " / ").strip(" -_")
    if mv := re.search(r"_([A-Za-z]+\d*)$", atype):  # trailing _Part1 / _New
        variant, atype = mv.group(1), atype[: mv.start()]
    if mv := re.search(r"(?<=[a-z])(\d)$", atype):  # Agreement2
        variant, atype = mv.group(1), atype[:-1]
    return {
        "company_raw": company.strip(),
        "date": date,
        "agreement_type": atype.strip(),
        "variant": variant,
        "is_amendment": bool(AMEND_RE.search(title)),
    }


def display_company(raw: str) -> str:
    s = raw.replace("_", " ").replace(",", ", ").replace("  ", " ").strip()
    return s


def company_key(raw: str) -> str:
    """Normalised key used for alias matching (drops legal suffixes and punctuation)."""
    s = SUFFIX_RE.sub(" ", raw.replace("_", " "))
    return re.sub(r"[^a-z0-9]+", "", s.lower())  # letters/digits only: BELLRINGBRANDS,INC == Bellring Brands Inc


def categorize(agreement_type: str) -> str | None:
    t = agreement_type.upper()
    if any(x in t for x in EXCLUDE):
        return None
    for cat, kws in KEEP.items():
        if any(k in t for k in kws):
            return cat
    return None


def split_of(title: str) -> str:
    h = int(hashlib.sha1(title.encode()).hexdigest(), 16) % 1000
    return "dev" if h < DEV_FRACTION * 1000 else "test"


def build() -> list[dict]:
    data = json.loads(RAW.read_text())["data"]
    rows = []
    for c in data:
        meta = parse_title(c["title"])
        cat = categorize(meta["agreement_type"])
        if cat is None or meta["is_amendment"]:  # amendments are fragments with sparse labels
            continue
        para = c["paragraphs"][0]
        answers = {}
        for q in para["qas"]:
            category = q["id"].rsplit("__", 1)[-1]
            answers[category] = [{"start": a["answer_start"], "text": a["text"]} for a in q["answers"]]
        rows.append({
            "contract_id": c["title"],
            "company": display_company(meta["company_raw"]),
            "company_key": company_key(meta["company_raw"]),
            "date": meta["date"],
            "variant": meta["variant"],
            "agreement_type": meta["agreement_type"].title(),
            "type_group": cat,
            "split": split_of(c["title"]),
            "n_chars": len(para["context"]),
            "text": para["context"],
            "answers": answers,  # category -> gold spans ([] means unanswerable)
        })
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"kept {len(rows)} contracts -> {OUT.relative_to(ROOT)}")
    print("by type group:", dict(Counter(r["type_group"] for r in rows)))
    print("by split:", dict(Counter(r["split"] for r in rows)))
    comp = Counter(r["company_key"] for r in rows)
    print("distinct companies:", len(comp), "| companies with >1 contract:", sum(v > 1 for v in comp.values()))
    chars = sorted(r["n_chars"] for r in rows)
    print("chars min/median/max:", chars[0], chars[len(chars) // 2], chars[-1], "| total", sum(chars))


if __name__ == "__main__":
    main()
