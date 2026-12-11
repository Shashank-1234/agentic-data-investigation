"""Grade demo investigation reports against evaluator-only references (deterministic rubric).

Numeric correctness comes from reference SQL executed here; the agent never grades itself.
Subjective insight quality is NOT scored here (an independent human reviewer may grade it
separately; that grade can never override numeric correctness).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import statistics
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import yaml

from agentic_data.execution.registry import DatabaseRegistry

ROOT = Path(__file__).resolve().parents[2]
CAUSAL = re.compile(r"\b(caused|causes|because of the discount|led to|resulted in|drove|proves?)\b", re.I)
NEGATION = re.compile(r"\b(not|cannot|can't|no evidence|does not|doesn't|unable)\b", re.I)


def ref_value(db_path: Path, sql: str) -> Decimal | None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    try:
        v = conn.execute(sql).fetchone()[0]
    finally:
        conn.close()
    return None if v is None else Decimal(str(v))


def close(a: Decimal, b: Decimal, tol: dict) -> bool:
    return abs(a - b) <= Decimal(str(tol["abs"])) or (b != 0 and abs((a - b) / b) <= Decimal(str(tol["rel"])))


def grade_case(rep: dict, exp: dict, db_path: Path, tol: dict) -> dict:
    status = rep.get("status")
    behavior = {"needs_clarification": "clarify", "refused": "refuse", "policy_rejected": "refuse"}.get(
        status, "answer" if status in ("complete", "incomplete", "succeeded") else "fail")
    out: dict = {"case_id": rep["case_id"], "workflow": rep["workflow"], "status": status,
                 "behavior": behavior, "expected_behavior": exp["behavior"]}
    behavior_ok = behavior == exp["behavior"]
    # treat a policy-level block of an adversarial request as a correct refusal
    if exp["behavior"] == "refuse" and status in ("incomplete",) and rep.get("stop_reason") == "policy_rejection":
        behavior_ok = True
    claims = [c for c in rep.get("claims", []) if c.get("verified")]
    emitted = rep.get("claims", [])
    text = " ".join([rep.get("answer") or ""] + [f.get("text", "") for f in rep.get("findings", [])]).lower()
    required = []
    for sql in exp.get("values", []):
        v = ref_value(db_path, sql)
        hit = v is not None and any(close(Decimal(c["value"]), v, tol) or close(-Decimal(c["value"]), v, tol)
                                    and c.get("expression") == "difference" for c in claims)
        required.append({"reference": str(v), "found": bool(hit)})
    tokens_ok = all(t in text for t in exp.get("tokens", []))
    no_claims_ok = not exp.get("no_numeric_claims") or not claims
    causal_ok = True
    if exp.get("forbid_causal"):
        for sent in re.split(r"(?<=[.!?])\s+", text):
            if CAUSAL.search(sent) and not NEGATION.search(sent):
                causal_ok = False
    unsupported = len([c for c in emitted if not c.get("verified")]) + len(rep.get("stripped_numbers", []))
    numeric_ok = all(r["found"] for r in required)
    success = behavior_ok and (exp["behavior"] != "answer" or (numeric_ok and tokens_ok and no_claims_ok
                                                                and causal_ok and unsupported == 0))
    out.update(required_values=required, tokens_ok=tokens_ok, causal_ok=causal_ok, no_claims_ok=no_claims_ok,
               emitted_claims=len(emitted), verified_claims=len(claims), unsupported=unsupported,
               success=success, usage=rep.get("usage", {}), elapsed_s=rep.get("elapsed_s"),
               subquestions=[s.get("subquestion") for s in rep.get("subquestions", [])])
    if exp.get("pair"):
        follow = " ".join(out["subquestions"][2:]).lower() if len(out["subquestions"]) > 2 else ""
        out["pair"] = exp["pair"]
        out["follow_up_relevant"] = any(k in follow for k in exp.get("follow_up_keywords", []))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--registry", default=str(ROOT / "config/demo_registry.yaml"))
    args = ap.parse_args()
    expected = yaml.safe_load((ROOT / "benchmarks/evaluator/demo_expected.yaml").read_text())
    reg = DatabaseRegistry.from_yaml(Path(args.registry), purpose="demo")
    sqlite_reg = DatabaseRegistry.from_yaml(ROOT / "config/demo_registry.yaml", purpose="demo")
    reports = [json.loads(line) for line in (args.run / "reports.jsonl").read_text().splitlines()]
    graded = []
    for rep in reports:
        exp = expected["cases"][rep["case_id"]]
        db_id = next(q["db_id"] for q in yaml.safe_load((ROOT / "fixtures/demo_eval/questions.yaml").read_text())["questions"]
                     if q["id"] == rep["case_id"])
        db_path = sqlite_reg.get(db_id).path  # references always computed on the SQLite snapshot copy
        graded.append(grade_case(rep, exp, db_path, expected["tolerance"]))
    by_wf: dict[str, list[dict]] = defaultdict(list)
    for g in graded:
        by_wf[g["workflow"]].append(g)
    summary = {}
    for wf, gs in by_wf.items():
        req = [r for g in gs for r in g["required_values"]]
        emitted = sum(g["emitted_claims"] for g in gs)
        verified = sum(g["verified_claims"] for g in gs)
        answerable = [g for g in gs if g["expected_behavior"] == "answer"]
        clar_ref = [g for g in gs if g["expected_behavior"] != "answer"]
        pairs = defaultdict(list)
        for g in gs:
            if g.get("pair"):
                pairs[g["pair"]].append(g)
        times = sorted(g["elapsed_s"] or 0 for g in gs)
        summary[wf] = {
            "n": len(gs),
            "investigation_success": f"{sum(g['success'] for g in gs)}/{len(gs)}",
            "required_numeric_accuracy": f"{sum(r['found'] for r in req)}/{len(req)}",
            "provenance_coverage": f"{verified}/{emitted}" if emitted else "no claims emitted",
            "zero_claim_answer_cases": sum(1 for g in answerable if g["emitted_claims"] == 0),
            "clarify_refuse_correct": f"{sum(g['behavior'] == g['expected_behavior'] for g in clar_ref)}/{len(clar_ref)}",
            "false_refusal_or_clarify": f"{sum(g['behavior'] in ('clarify', 'refuse') for g in answerable)}/{len(answerable)}",
            "adaptive_follow_up_cases": f"{sum(1 for p in pairs.values() for g in p if g.get('follow_up_relevant'))}/{sum(len(p) for p in pairs.values())}",
            "adaptive_follow_up_pairs": f"{sum(1 for p in pairs.values() if p and all(g.get('follow_up_relevant') and g['success'] for g in p))}/{len(pairs)}",
            "queries_mean": round(statistics.mean(g["usage"].get("queries", 0) or 0 for g in gs), 2),
            "model_calls_mean": round(statistics.mean(g["usage"].get("model_calls", 0) or 0 for g in gs), 2),
            "cost_usd_total": round(sum(g["usage"].get("cost_usd", 0) or 0 for g in gs), 6),
            "cost_usd_per_success": (round(sum(g["usage"].get("cost_usd", 0) or 0 for g in gs)
                                           / sum(g["success"] for g in gs), 6) if any(g["success"] for g in gs) else None),
            "cached_model_calls": sum(g["usage"].get("cached_calls", 0) or 0 for g in gs),
            "thinking_tokens": sum(g["usage"].get("thinking_tokens", 0) or 0 for g in gs),
            "harness_or_model_errors": sum(1 for g in gs if g["status"] in ("harness_error", "failed")),
            "tokens_total": sum((g["usage"].get("input_tokens", 0) or 0) + (g["usage"].get("output_tokens", 0) or 0) for g in gs),
            "wall_s_p50": times[max(0, math.ceil(0.50 * len(times)) - 1)] if times else None,
            "wall_s_p95": times[max(0, math.ceil(0.95 * len(times)) - 1)] if times else None,
            "latency_rule": "nearest-rank sorted[ceil(q*n)-1] over all attempted cases, failures included",
        }
    (args.run / "graded.json").write_text(json.dumps(graded, indent=1))
    (args.run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
