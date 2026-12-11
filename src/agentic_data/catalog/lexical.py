"""Lexical retrieval: exact identifier matches plus BM25 over normalized tokens."""

from __future__ import annotations

import math
import re
from collections import Counter

from agentic_data.catalog.documents import CatalogDoc
from agentic_data.catalog.embed import split_identifier

_STOP = frozenset(
    "a an the of in on for to by with and or is are was were be what which who whom how many much "
    "list show give find all each per from that this these those as at than more most least does "
    "do did their its it there have has had any among between please return name names number".split()
)

_QUOTED_RE = re.compile(r"`([^`]+)`|\"([^\"]+)\"|'([^']+)'")


def normalize_tokens(text: str) -> list[str]:
    toks = []
    for t in split_identifier(text):
        if t in _STOP or len(t) < 2:
            continue
        toks.append(_stem(t))
    return toks


def _stem(t: str) -> str:
    for suf in ("ies", "es", "s"):
        if len(t) > 4 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def quoted_literals(question: str) -> list[str]:
    """Quoted spans are preserved verbatim (possible identifiers or values)."""
    return [next(g for g in m.groups() if g) for m in _QUOTED_RE.finditer(question)]


class LexicalIndex:
    def __init__(self, docs: list[CatalogDoc], k1: float = 1.2, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.doc_tokens: list[list[str]] = []
        for d in docs:
            name_part = f"{d.table} {d.column or ''}"
            # identifier tokens weighted double
            self.doc_tokens.append(normalize_tokens(name_part) * 2 + normalize_tokens(d.description or ""))
        self.avgdl = sum(map(len, self.doc_tokens)) / max(1, len(self.doc_tokens))
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(toks) for toks in self.doc_tokens]

    def search(self, question: str, k: int) -> list[tuple[CatalogDoc, float]]:
        q = normalize_tokens(question)
        literals = {lit.lower() for lit in quoted_literals(question)}
        qlow = question.lower()
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            dl = len(self.doc_tokens[i]) or 1
            for t in set(q):
                f = self.tf[i].get(t, 0)
                if f:
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            # exact identifier mention (case-insensitive, whole identifier)
            ident = (d.column or d.table).lower()
            if ident in literals:
                s += 10.0
            elif len(ident) > 2 and re.search(rf"(?<![a-z0-9_]){re.escape(ident)}(?![a-z0-9_])", qlow):
                s += 3.0
            if s > 0:
                scored.append((d, s))
        scored.sort(key=lambda x: (-round(x[1], 6), x[0].doc_id))
        return scored[:k]
