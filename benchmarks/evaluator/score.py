"""Evaluator-only scoring. Has gold access; never imported by the agent (src/agentic_data).

Two outputs per run:
  1. Official EX: the pinned upstream BIRD Mini-Dev ``evaluation_ex.py`` is invoked unchanged in a
     separate process; its raw stdout is retained. This is the headline number.
  2. Per-case EX for error analysis, computed with the same semantics as the official script
     (``set(predicted_rows) == set(gold_rows)``, 30 s meta timeout, failures count as 0). Totals
     are reconciled against the official output and any mismatch is reported.

Run: python -m benchmarks.evaluator.score --run runs/<run_id>
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "data/fixtures/bird"
OFFICIAL_REPO = ROOT / "data/raw/mini_dev_repo"
OFFICIAL_COMMIT = "1c49a375e76c471e218564da3f4617513d33e371"
DELIM = "\t----- bird -----\t"
META_TIMEOUT = 30.0
# The official scorer runs in an isolated interpreter; its bundled SQLite decides query plans and so
# timeouts. Per-case scoring runs in the same pinned interpreter so the two stay reconciled.
OFFICIAL_PYTHON = "3.11.15"
OFFICIAL_ENV = ["uv", "run", "--isolated", "--no-project", "--python", OFFICIAL_PYTHON,
                "--with", "func_timeout==4.3.5", "--with", "psycopg2-binary==2.9.10", "--with", "pymysql==1.1.1"]


def load_gold(release: str | None = None) -> dict[int, dict]:
    from benchmarks.datasets import get

    return {r["question_id"]: r for r in map(json.loads, get(release).gold.read_text().splitlines())}


def per_case(preds: dict[int, str], ids: list[int], gold: dict[int, dict], workers: int = 8,
             env_info: dict | None = None) -> dict:
    jobs = []
    for qid in ids:
        g = gold[qid]
        db = g["db_id"]
        jobs.append((preds.get(qid) or "", g["SQL"], str(FIXTURES / db / f"{db}.sqlite")))
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(jobs, f)
    proc = subprocess.run([*OFFICIAL_ENV, "python", str(Path(__file__).with_name("per_case_exec.py")), f.name,
                           str(META_TIMEOUT), str(workers)], capture_output=True, text=True, timeout=7200)
    Path(f.name).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise SystemExit(f"per-case scoring failed: {proc.stderr[-2000:]}")
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    if env_info is not None:
        env_info.update(sqlite_version=out["sqlite_version"], python=out["python"])
    return {qid: {"ex": r[0], "status": r[1], "difficulty": gold[qid]["difficulty"],
                  "db_id": gold[qid]["db_id"]} for qid, r in zip(ids, out["results"])}


def write_official_inputs(run_dir: Path, preds: dict[int, str], ids: list[int], gold: dict) -> Path:
    d = run_dir / "official_inputs"
    d.mkdir(parents=True, exist_ok=True)
    pred_json = {str(i): f"{' '.join((preds.get(q) or '').split())}{DELIM}{gold[q]['db_id']}"
                 for i, q in enumerate(ids)}
    (d / "predict.json").write_text(json.dumps(pred_json, indent=1))
    with open(d / "gold.sql", "w") as f:
        for q in ids:
            f.write(" ".join(gold[q]["SQL"].split()) + "\t" + gold[q]["db_id"] + "\n")
    with open(d / "diff.jsonl", "w") as f:
        for q in ids:
            f.write(json.dumps({"question_id": q, "difficulty": gold[q]["difficulty"]}) + "\n")
    return d


def check_gold_flattening(ids: list[int], gold: dict) -> list[int]:
    """Whitespace-flattened gold (required by the one-line gold format) must give identical rows."""
    bad = []
    for q in ids:
        sql = gold[q]["SQL"]
        if "\n" not in sql:
            continue
        db = FIXTURES / gold[q]["db_id"] / f"{gold[q]['db_id']}.sqlite"
        conn = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
        a = conn.execute(sql).fetchall()
        b = conn.execute(" ".join(sql.split())).fetchall()
        conn.close()
        if a != b:
            bad.append(q)
    return bad


def run_official(run_dir: Path, inputs: Path, n_cpus: int = 8) -> str:
    commit = subprocess.run(["git", "-C", str(OFFICIAL_REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if commit != OFFICIAL_COMMIT:
        raise SystemExit(f"official scorer repo at {commit}, expected {OFFICIAL_COMMIT}")
    # Official layout expects db_root_path + db + '/' + db + '.sqlite'.
    cmd = [
        *OFFICIAL_ENV,
        "python", "-u", "evaluation_ex.py",
        "--db_root_path", str(FIXTURES) + "/",
        "--predicted_sql_path", str(inputs / "predict.json"),
        "--ground_truth_path", str(inputs / "gold.sql"),
        "--num_cpus", str(n_cpus),
        "--output_log_path", str(run_dir / "official_ex.log"),
        "--diff_json_path", str(inputs / "diff.jsonl"),
        "--meta_time_out", str(META_TIMEOUT),
        "--sql_dialect", "SQLite",
    ]
    proc = subprocess.run(cmd, cwd=OFFICIAL_REPO / "evaluation", capture_output=True, text=True,
                          timeout=3600)
    out = proc.stdout + ("\n[stderr]\n" + proc.stderr[-4000:] if proc.returncode else "")
    (run_dir / "official_ex_stdout.txt").write_text(out)
    return out


def parse_official_total(stdout: str) -> tuple[float | None, list[int] | None]:
    total, counts = None, None
    for line in stdout.splitlines():
        parts = line.split()
        if parts[:1] == ["count"]:
            counts = [int(x) for x in parts[1:5]]
        if parts[:1] == ["EX"] and len(parts) >= 5:
            total = float(parts[4])
    return total, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release", default=None, help="default: the run manifest's release")
    args = ap.parse_args()
    run_dir = args.run.resolve()  # the official scorer runs from its own directory
    manifest = json.loads((run_dir / "manifest.json").read_text())
    listed = manifest["question_ids"]
    # The original Mini-Dev release repeats two entries verbatim (question_id 137 and 138: same
    # question, same gold). Score each distinct question once, in both scorers.
    ids = list(dict.fromkeys(listed))
    duplicates = sorted({q for q in listed if listed.count(q) > 1})
    preds_rows = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines()]
    preds = {r["question_id"]: (r.get("final_sql") or "") for r in preds_rows}
    missing = [q for q in ids if q not in preds]
    release = args.release
    if release is None and (args.run / "manifest.json").exists():
        release = json.loads((args.run / "manifest.json").read_text()).get("release", "2026")
    gold = load_gold(release)

    env_info: dict = {}
    cases = per_case(preds, ids, gold, args.workers, env_info)
    n = len(ids)
    correct = sum(c["ex"] for c in cases.values())
    by_diff: dict[str, list[int]] = {}
    for c in cases.values():
        by_diff.setdefault(c["difficulty"], []).append(c["ex"])
    report = {
        "run_id": manifest.get("run_id"), "arm": manifest.get("arm"), "split": manifest.get("split"),
        "provider": manifest.get("model", {}).get("provider"),
        "n_cases": n, "n_listed": len(listed), "duplicate_ids_scored_once": duplicates,
        "missing_predictions": missing,
        "per_case_ex_correct": correct, "per_case_ex_pct": round(100 * correct / n, 2) if n else None,
        "by_difficulty": {k: {"n": len(v), "ex_pct": round(100 * sum(v) / len(v), 2)}
                          for k, v in sorted(by_diff.items())},
        "official": None,
        "scoring_env": {**env_info, "meta_timeout_s": META_TIMEOUT,
                        "note": "per-case and official scoring share this interpreter and SQLite build"},
    }
    if not args.skip_official:
        bad = check_gold_flattening(ids, gold)
        inputs = write_official_inputs(run_dir, preds, ids, gold)
        stdout = run_official(run_dir, inputs, args.workers)
        total, counts = parse_official_total(stdout)
        report["official"] = {"scorer": f"bird-bench/mini_dev@{OFFICIAL_COMMIT}:evaluation/evaluation_ex.py",
                              "ex_total_pct": total, "counts": counts,
                              "gold_flattening_mismatches": bad,
                              "reconciled": (total is not None and n > 0
                                             and abs(total - 100 * correct / n) < 0.01)}
    (run_dir / "per_case.json").write_text(json.dumps(cases, indent=1))
    (run_dir / "score.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
