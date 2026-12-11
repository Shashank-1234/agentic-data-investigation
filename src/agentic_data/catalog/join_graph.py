"""FK join graph and shortest-path closure between selected tables."""

from __future__ import annotations

from collections import deque

from agentic_data.types import SchemaSnapshot


class JoinGraph:
    def __init__(self, snapshot: SchemaSnapshot, include_inferred: bool = False):
        self.adj: dict[str, set[str]] = {t.name: set() for t in snapshot.tables}
        self.edges: dict[frozenset[str], list[tuple[str, tuple[str, ...], str, tuple[str, ...]]]] = {}
        for fk in snapshot.foreign_keys:
            if fk.inferred and not include_inferred:
                continue
            if fk.table not in self.adj or fk.ref_table not in self.adj or fk.table == fk.ref_table:
                continue
            self.adj[fk.table].add(fk.ref_table)
            self.adj[fk.ref_table].add(fk.table)
            self.edges.setdefault(frozenset((fk.table, fk.ref_table)), []).append(
                (fk.table, fk.columns, fk.ref_table, fk.ref_columns))

    def shortest_path(self, a: str, b: str, max_hops: int = 3) -> list[str] | None:
        if a == b:
            return [a]
        prev: dict[str, str | None] = {a: None}
        q = deque([(a, 0)])
        while q:
            node, d = q.popleft()
            if d >= max_hops:
                continue
            for nb in sorted(self.adj.get(node, ())):
                if nb in prev:
                    continue
                prev[nb] = node
                if nb == b:
                    path = [b]
                    while prev[path[-1]] is not None:
                        path.append(prev[path[-1]])  # type: ignore[arg-type]
                    return path[::-1]
                q.append((nb, d + 1))
        return None

    def closure(self, tables: list[str], max_hops: int = 4, max_added: int = 4) -> tuple[list[str], list[tuple[str, str]]]:
        """Add bridge tables on shortest FK paths between selected tables.

        Returns (tables_in_order, unconnected_pairs). Original order is kept; bridges appended.
        """
        selected = [t for t in tables if t in self.adj]
        result = list(selected)
        added = 0
        unconnected: list[tuple[str, str]] = []
        for i, a in enumerate(selected):
            for b in selected[i + 1:]:
                path = self.shortest_path(a, b, max_hops)
                if path is None:
                    unconnected.append((a, b))
                    continue
                for node in path[1:-1]:
                    if node not in result and added < max_added:
                        result.append(node)
                        added += 1
        return result, unconnected
