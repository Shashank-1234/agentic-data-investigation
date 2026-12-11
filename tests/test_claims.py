from agentic_data.agent.schemas import CellRef, ChartRequest, ClaimSpec
from agentic_data.analysis.charts import build_chart
from agentic_data.analysis.claims import render_text, verify_claim
from agentic_data.analysis.evidence import EvidenceRegistry
from agentic_data.types import Dialect, QueryResult


def qr(qid, cols, rows, truncated=False, snap="s1"):
    return QueryResult(query_id=qid, db_id="d", dialect=Dialect.SQLITE, sql="SELECT 1", sql_hash="h",
                       columns=cols, rows=rows, row_count=None if truncated else len(rows),
                       truncated=truncated, snapshot_id=snap)


def registry():
    reg = EvidenceRegistry()
    reg.add(qr("q1", ["month", "net_revenue", "orders"], [["2025-10", 308849.08, 864], ["2025-11", "267626.37", 759]]), "monthly")
    reg.add(qr("q2", ["region", "delta"], [["West", -36765.47], ["South", -8916.81], ["East", -84.61]]), "by region")
    reg.add(qr("q3", ["total"], [[None]]), "null")
    reg.add(qr("q4", ["x"], [[1], [2]], truncated=True), "trunc")
    reg.add(qr("q5", ["v"], [[0]]), "zero")
    reg.add(qr("q6", ["v"], [[5]], snap="other"), "other snapshot")
    return reg


def cell(e, c, key=None, agg="none"):
    return CellRef(evidence_id=e, column=c, row_key=key, aggregate=agg)


def test_value_difference_pct_change_exact_decimal():
    reg = registry()
    oct_ = cell("q1", "net_revenue", {"month": "2025-10"})
    nov = cell("q1", "net_revenue", {"month": "2025-11"})
    d = verify_claim(ClaimSpec(claim_id="d", label="change", expression="difference", operands=[nov, oct_], unit="USD"), reg)
    assert d.verified and d.value == "-41222.71" and d.display == "-$41,222.71"
    p = verify_claim(ClaimSpec(claim_id="p", label="pct", expression="pct_change", operands=[nov, oct_]), reg)
    assert p.verified and p.value == "-13.3" and p.display == "-13.3%"
    r = verify_claim(ClaimSpec(claim_id="r", label="aov", expression="ratio",
                               operands=[nov, cell("q1", "orders", {"month": "2025-11"})]), reg)
    assert r.verified and r.value == "352.6039"


def test_sum_column_reconciles_segments():
    reg = registry()
    s = verify_claim(ClaimSpec(claim_id="s", label="sum", expression="value",
                               operands=[cell("q2", "delta", agg="sum_column")], unit="USD"), reg)
    assert s.verified and s.value == "-45766.89"


def test_rejections():
    reg = registry()
    cases = [
        ClaimSpec(claim_id="a", label="", expression="value", operands=[cell("q3", "total")]),          # null
        ClaimSpec(claim_id="b", label="", expression="value", operands=[cell("q4", "x", agg="sum_column")]),  # truncated
        ClaimSpec(claim_id="c", label="", expression="ratio", operands=[cell("q1", "orders", {"month": "2025-10"}), cell("q5", "v")]),
        ClaimSpec(claim_id="d", label="", expression="value", operands=[cell("q1", "net_revenue")]),   # ambiguous row
        ClaimSpec(claim_id="e", label="", expression="value", operands=[cell("qX", "v")]),             # unknown evidence
        ClaimSpec(claim_id="f", label="", expression="value", operands=[cell("q1", "profit", {"month": "2025-10"})]),
        ClaimSpec(claim_id="g", label="", expression="difference", operands=[cell("q5", "v"), cell("q6", "v")]),  # snapshots
        ClaimSpec(claim_id="h", label="", expression="difference", operands=[cell("q5", "v")]),        # arity
        ClaimSpec(claim_id="i", label="", expression="value", operands=[cell("q2", "region", {"region": "West"})]),  # non-numeric
    ]
    for c in cases:
        v = verify_claim(c, reg)
        assert not v.verified and v.reason, c.claim_id


def test_render_substitutes_verified_and_strips_bare_numbers():
    reg = registry()
    claims = {"d": verify_claim(ClaimSpec(claim_id="d", label="", expression="difference", unit="USD",
                                          operands=[cell("q1", "net_revenue", {"month": "2025-11"}),
                                                    cell("q1", "net_revenue", {"month": "2025-10"})]), reg)}
    text, missing, stripped = render_text(
        "Net revenue changed by {d} in November 2025 versus October; West fell about $37,000 and {zz}.", claims)
    assert "-$41,222.71" in text and "2025" in text
    assert "$37,000" not in text and stripped == ["$37,000"]
    assert missing == ["zz"] and "[unverified]" in text


def test_render_drops_duplicate_unit_symbols():
    reg = registry()
    ops = [cell("q1", "net_revenue", {"month": "2025-11"}), cell("q1", "net_revenue", {"month": "2025-10"})]
    claims = {"p": verify_claim(ClaimSpec(claim_id="p", label="", expression="pct_change", operands=ops), reg),
              "d": verify_claim(ClaimSpec(claim_id="d", label="", expression="difference", unit="USD",
                                          operands=ops), reg)}
    text, _, _ = render_text("Revenue moved {p}% (${d}).", claims)
    assert "%%" not in text and "$-$" not in text and "$$" not in text
    assert text.count("%") == 1 and text.endswith("-$41,222.71).")


def test_chart_from_evidence_only():
    reg = registry()
    spec, err = build_chart(ChartRequest(evidence_id="q2", mark="bar", x="region", y="delta", title="Change"), reg)
    assert err is None and spec.data[0] == {"x": "West", "y": -36765.47}
    _, err = build_chart(ChartRequest(evidence_id="q2", mark="bar", x="region", y="region", title="t"), reg)
    assert err
    _, err = build_chart(ChartRequest(evidence_id="q2", mark="bar", x="region", y="nope", title="t"), reg)
    assert err


def test_evidence_immutable():
    reg = registry()
    import pytest
    with pytest.raises(ValueError):
        reg.add(qr("q1", ["a"], [[1]]), "dup")
