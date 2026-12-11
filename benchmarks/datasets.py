"""BIRD Mini-Dev releases and where their files live.

``original`` (primary, per spec): the 500 SELECT-only questions shipped in the official
minidev.zip (MINIDEV/mini_dev_sqlite.json). ``2026``: the HF birdsql/bird_mini_dev revision
with upstream annotation fixes (secondary). Both use the same zip databases.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RELEASE = "original"


@dataclass(frozen=True)
class Release:
    name: str
    label: str
    questions: Path   # agent-visible
    gold: Path        # evaluator-only
    manifest: Path
    splits: Path
    registry: Path = ROOT / "data/bird/registry.yaml"  # shared databases


RELEASES = {
    "original": Release(
        "original", "BIRD Mini-Dev SQLite 500 SELECT-only (original release, minidev.zip)",
        ROOT / "data/bird_original/questions.jsonl", ROOT / "data/evaluator/bird_original/gold.jsonl",
        ROOT / "benchmarks/manifests/bird_minidev_sqlite_original.json",
        ROOT / "benchmarks/manifests/bird_splits_original.json"),
    "2026": Release(
        "2026", "BIRD Mini-Dev SQLite 500 (2026 update, HF revision)",
        ROOT / "data/bird/questions.jsonl", ROOT / "data/evaluator/bird/gold.jsonl",
        ROOT / "benchmarks/manifests/bird_minidev_sqlite.json",
        ROOT / "benchmarks/manifests/bird_splits.json"),
}


def get(name: str | None) -> Release:
    return RELEASES[name or DEFAULT_RELEASE]
