"""Architectural boundaries: the agent package never touches evaluator code or gold data."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src/agentic_data"


def test_agent_never_imports_evaluator_or_reads_gold():
    for py in SRC.rglob("*.py"):
        text = py.read_text()
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("benchmarks"), f"{py} imports {node.module}"
            if isinstance(node, ast.Import):
                for n in node.names:
                    assert not n.name.startswith("benchmarks"), f"{py} imports {n.name}"
        assert "evaluator/bird" not in text and "gold.jsonl" not in text and "demo_expected" not in text, py
