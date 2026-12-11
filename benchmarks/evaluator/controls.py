"""Scorer validation controls (evaluator-only).

  gold_self:   predictions = gold SQL            -> expect 100% EX
  shifted:     prediction i = gold of i+1 (same db only; otherwise constant) -> expect ~0%
  constant:    predictions = 'SELECT 1'          -> expect ~0% (only coincidental matches)
  empty:       predictions = ''                  -> expect 0%
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.evaluator.score import ROOT, load_gold


def make_run(name: str, ids: list[int], preds: dict[int, str]) -> Path:
    d = ROOT / "runs" / "controls" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"run_id": f"control-{name}", "arm": "control",
                                                 "split": "all", "question_ids": ids,
                                                 "model": {"provider": "none"}}))
    with open(d / "predictions.jsonl", "w") as f:
        for q in ids:
            f.write(json.dumps({"question_id": q, "final_sql": preds.get(q, "")}) + "\n")
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=None)
    ap.add_argument("--controls", nargs="*", default=["gold_self", "shifted", "constant", "empty"])
    args = ap.parse_args()
    gold = load_gold(args.release)
    ids = sorted(gold)
    summary = {}
    for name in args.controls:
        if name == "gold_self":
            preds = {q: gold[q]["SQL"] for q in ids}
        elif name == "shifted":
            preds = {}
            for i, q in enumerate(ids):
                nxt = ids[(i + 1) % len(ids)]
                preds[q] = gold[nxt]["SQL"] if gold[nxt]["db_id"] == gold[q]["db_id"] else "SELECT 1"
        elif name == "constant":
            preds = {q: "SELECT 1" for q in ids}
        else:
            preds = {}
        d = make_run(name, ids, preds)
        subprocess.run([sys.executable, "-m", "benchmarks.evaluator.score", "--run", str(d), "--release", args.release or "original"],
                       check=True, capture_output=True, cwd=ROOT)
        rep = json.loads((d / "score.json").read_text())
        summary[name] = {"per_case_ex_pct": rep["per_case_ex_pct"],
                         "official_ex_pct": (rep["official"] or {}).get("ex_total_pct"),
                         "reconciled": (rep["official"] or {}).get("reconciled"),
                         "gold_flattening_mismatches": (rep["official"] or {}).get("gold_flattening_mismatches")}
        print(name, summary[name], flush=True)
    out = ROOT / ("benchmarks/results/scorer_controls.json" if args.release == "2026" else f"benchmarks/results/scorer_controls_{args.release or 'original'}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
