"""Table- and column-level catalog documents for retrieval. Contain schema metadata only."""

from __future__ import annotations

from pydantic import BaseModel

from agentic_data.types import SchemaSnapshot


class CatalogDoc(BaseModel):
    doc_id: str  # "table" or "table.column"
    db_id: str
    schema_id: str
    table: str
    column: str | None
    type: str | None
    description: str | None
    pk: bool = False
    fk: str | None = None
    text: str  # text that gets embedded / lexically indexed


def build_documents(snapshot: SchemaSnapshot) -> list[CatalogDoc]:
    fk_map: dict[tuple[str, str], str] = {}
    for fk in snapshot.foreign_keys:
        for c, rc in zip(fk.columns, fk.ref_columns):
            fk_map[(fk.table.lower(), c.lower())] = f"{fk.ref_table}.{rc}"
    docs: list[CatalogDoc] = []
    for t in snapshot.tables:
        col_names = ", ".join(c.name for c in t.columns[:40])
        docs.append(CatalogDoc(
            doc_id=t.name, db_id=snapshot.db_id, schema_id=snapshot.schema_id, table=t.name,
            column=None, type=None, description=t.description,
            text=f"table {t.name}. {t.description or ''} columns: {col_names}",
        ))
        for c in t.columns:
            fk = fk_map.get((t.name.lower(), c.name.lower()))
            docs.append(CatalogDoc(
                doc_id=f"{t.name}.{c.name}", db_id=snapshot.db_id, schema_id=snapshot.schema_id,
                table=t.name, column=c.name, type=c.type, description=c.description, pk=c.pk, fk=fk,
                text=f"column {c.name} in table {t.name} ({c.type}). {c.description or ''}",
            ))
    return docs
