"""Model-facing schemas must survive the SDK's structured-output transform intact."""

import pytest
from anthropic.lib._parse._transform import transform_schema

from agentic_data.agent import schemas
from agentic_data.agent.schemas import CellRef

MODEL_FACING = [schemas.SqlGeneration, schemas.Synthesis, schemas.PlannerDecision,
                schemas.IntentResolution, schemas.FixedPlan]


def _closed_empty_objects(node, path="$"):
    """Objects that allow no keys at all: an open dict the transform collapsed."""
    found = []
    if isinstance(node, dict):
        if node.get("type") == "object" and not node.get("properties") and node.get("additionalProperties") is False:
            found.append(path)
        for k, v in node.items():
            found += _closed_empty_objects(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            found += _closed_empty_objects(v, f"{path}[{i}]")
    return found


@pytest.mark.parametrize("model", MODEL_FACING, ids=lambda m: m.__name__)
def test_no_field_collapses_to_an_unfillable_object(model):
    assert _closed_empty_objects(transform_schema(model)) == []


def test_row_key_accepts_pairs_and_dict_shorthand():
    a = CellRef(evidence_id="q", column="v", row_key=[{"column": "region", "value": "West"}])
    b = CellRef(evidence_id="q", column="v", row_key={"region": "West"})
    assert a.row_filter() == b.row_filter() == {"region": "West"}
