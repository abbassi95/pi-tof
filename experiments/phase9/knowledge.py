"""Passages from the project documentation and a BM25 search over them.

The documents are the README and the reports of Phases 0 to 8. Each is split at its headings; long sections are
split into groups of paragraphs of at most about 150 words. Code blocks and image lines are left out.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_WORDS = 150
K1, B = 1.5, 0.75
SKIP_SECTIONS = {"Files", "Installation", "License", "Related work"}


def documents():
    docs = [ROOT / "README.md"]
    docs += sorted(d for d in (ROOT / "experiments").glob("phase*/PHASE*.md") if d.name != "PHASE9.md")
    return docs


def split(path):
    """Passages of one markdown file: dicts with source, section and text."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    out, section, paras, cur = [], "", [], []
    rel = path.relative_to(ROOT).as_posix()

    def flush():
        if cur:
            paras.append(" ".join(cur))
            cur.clear()

    def emit():
        flush()
        group = []
        for p in paras:
            if group and len(" ".join(group + [p]).split()) > MAX_WORDS:
                out.append({"source": rel, "section": section, "text": " ".join(group)})
                group = []
            group.append(p)
        if group:
            out.append({"source": rel, "section": section, "text": " ".join(group)})
        paras.clear()

    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            emit()
            section = s.lstrip("#").strip()
        elif not s or s.startswith("!["):
            flush()
        else:
            cur.append(s)
    emit()
    return [p for p in out if len(p["text"].split()) >= 12 and p["section"] not in SKIP_SECTIONS]


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Index:
    def __init__(self, passages):
        self.passages = passages
        self.docs = [Counter(tokens(p["section"] + " " + p["text"])) for p in passages]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query, k=3):
        q = tokens(query)
        scores = []
        for i, (d, ln) in enumerate(zip(self.docs, self.len)):
            s = 0.0
            for t in q:
                if t in d:
                    f = d[t]
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * ln / self.avg))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [i for s, i in scores[:k] if s > 0]


def build():
    passages = [p for d in documents() for p in split(d)]
    return Index(passages)


if __name__ == "__main__":
    idx = build()
    print(len(idx.passages), "passages from", len(documents()), "documents")
    for q in ("posterior 90 % region calibration temperature", "edge reflections left plate edge D4 D17"):
        print("\n" + q)
        for i in idx.search(q):
            p = idx.passages[i]
            print(f"  {p['source']} / {p['section']}: {p['text'][:110]}")
