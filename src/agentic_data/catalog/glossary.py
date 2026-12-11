"""Per-dataset business glossary (explicitly authorized definitions only)."""

from __future__ import annotations

from pathlib import Path

import yaml

from agentic_data.types import GlossaryTerm


def load_glossary(path: Path) -> list[GlossaryTerm]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    terms = []
    for item in raw.get("terms", []):
        terms.append(
            GlossaryTerm(
                term=item["term"],
                definition=item["definition"],
                synonyms=tuple(item.get("synonyms", [])),
                tables=tuple(item.get("tables", [])),
                sql_hint=item.get("sql_hint"),
            )
        )
    return terms


def load_descriptions(path: Path | None) -> dict[str, dict[str, str]]:
    """Table/column descriptions: {table: {"__table__": desc, column: desc}}."""
    if path is None or not Path(path).exists():
        return {}
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return raw.get("descriptions", {})


def match_terms(terms: list[GlossaryTerm] | tuple[GlossaryTerm, ...], question: str) -> list[GlossaryTerm]:
    q = question.lower()
    hits = []
    for t in terms:
        names = (t.term, *t.synonyms)
        if any(n.lower() in q for n in names):
            hits.append(t)
    return hits
