"""Prepare BIRD Mini-Dev (SQLite, 500 SELECT-only) from official artifacts.

Inputs (downloaded per official instructions, kept out of git under data/raw/):
  * questions + gold: HF dataset birdsql/bird_mini_dev at a pinned revision (data/mini_dev_sqlite.jsonl)
  * databases: official minidev.zip (dev_databases/<db>/<db>.sqlite + database_description/*.csv)

Outputs:
  * data/fixtures/bird/<db>/<db>.sqlite        read-only immutable copies (chmod 0444)
  * data/bird/questions.jsonl                   agent-visible: id, db_id, question, evidence, difficulty
  * data/evaluator/bird/gold.jsonl              evaluator-only: id, db_id, SQL
  * data/bird/descriptions/<db>.yaml            catalog descriptions from database_description CSVs
  * data/bird/registry.yaml                     benchmark-purpose database registry
  * benchmarks/manifests/bird_minidev_sqlite.json  committed manifest (checksums, ids, provenance)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import stat
import sqlite3
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "birdsql/bird_mini_dev"
HF_REVISION = "5b256b5a9c17478f06ed6912612e9a14d17065c8"
EXPECTED_JSONL_SHA256 = "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606"
ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def read_csv_any(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return list(csv.DictReader(io.StringIO(text)))


def descriptions_for(db_dir: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    ddir = db_dir / "database_description"
    if not ddir.exists():
        return out
    for csv_path in sorted(ddir.glob("*.csv")):
        table = csv_path.stem
        cols: dict[str, str] = {}
        for row in read_csv_any(csv_path):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            name = row.get("original_column_name", "")
            if not name:
                continue
            parts = []
            friendly = row.get("column_name", "")
            if friendly and friendly.lower() != name.lower():
                parts.append(friendly)
            desc = row.get("column_description", "")
            if desc and desc.lower() not in (name.lower(), friendly.lower()):
                parts.append(desc)
            vd = " ".join(row.get("value_description", "").split())
            if vd and vd.lower() not in ("", "commonsense evidence:"):
                parts.append(f"values: {vd[:200]}")
            if parts:
                cols[name] = "; ".join(parts)
        out[table] = cols
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, default=ROOT / "data/raw/bird_hf")
    ap.add_argument("--zip-dir", type=Path,
                    default=ROOT / "data/raw/minidev_zip/extracted/minidev/MINIDEV")
    ap.add_argument("--zip-file", type=Path, default=ROOT / "data/raw/minidev_zip/minidev.zip")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    jsonl = args.hf_dir / "data/mini_dev_sqlite.jsonl"
    got = sha256(jsonl)
    if got != EXPECTED_JSONL_SHA256:
        raise SystemExit(f"questions checksum mismatch: {got}")
    rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    assert len(rows) == 500, len(rows)

    fixtures = args.out / "fixtures/bird"
    bird_dir = args.out / "bird"
    eval_dir = args.out / "evaluator/bird"
    for d in (fixtures, bird_dir / "descriptions", eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    db_ids = sorted({r["db_id"] for r in rows})
    db_meta = {}
    registry = {"databases": []}
    for db in db_ids:
        src = args.zip_dir / "dev_databases" / db / f"{db}.sqlite"
        dst = fixtures / db / f"{db}.sqlite"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            os.chmod(dst, stat.S_IRUSR | stat.S_IWUSR)
        shutil.copyfile(src, dst)
        os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        digest = sha256(dst)
        desc = descriptions_for(args.zip_dir / "dev_databases" / db)
        (bird_dir / "descriptions" / f"{db}.yaml").write_text(
            yaml.safe_dump({"descriptions": desc}, sort_keys=True, allow_unicode=True))
        db_meta[db] = {"sha256": digest, "bytes": dst.stat().st_size}
        registry["databases"].append({
            "db_id": db, "dialect": "sqlite", "purpose": "benchmark",
            "path": f"../fixtures/bird/{db}/{db}.sqlite", "snapshot_id": digest[:16],
            "descriptions": f"descriptions/{db}.yaml",
        })
    (bird_dir / "registry.yaml").write_text(yaml.safe_dump(registry, sort_keys=False))

    with open(bird_dir / "questions.jsonl", "w") as qf, open(eval_dir / "gold.jsonl", "w") as gf:
        for r in rows:
            qf.write(json.dumps({k: r[k] for k in ("question_id", "db_id", "question", "evidence",
                                                   "difficulty")}) + "\n")
            gf.write(json.dumps({"question_id": r["question_id"], "db_id": r["db_id"],
                                 "SQL": r["SQL"], "difficulty": r["difficulty"]}) + "\n")

    # Gold self-check: every gold query must execute on the pinned databases.
    errors, empty = [], []
    for r in rows:
        path = fixtures / r["db_id"] / f"{r['db_id']}.sqlite"
        conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        try:
            res = conn.execute(r["SQL"]).fetchall()
            if not res:
                empty.append(r["question_id"])
        except sqlite3.Error as e:
            errors.append({"question_id": r["question_id"], "error": str(e)[:200]})
        finally:
            conn.close()

    difficulty = {}
    for r in rows:
        difficulty[r["difficulty"]] = difficulty.get(r["difficulty"], 0) + 1
    manifest = {
        "dataset": "BIRD Mini-Dev SQLite (500 SELECT-only), 2026 update",
        "license": "CC BY-SA 4.0",
        "questions_source": {"hf_repo": HF_REPO, "revision": HF_REVISION,
                             "file": "data/mini_dev_sqlite.jsonl", "sha256": got,
                             "upstream_release": "Mini-Dev 1024 / colleague_review_fixes_20261025"},
        "databases_source": {"url": ZIP_URL,
                             "zip_sha256": sha256(args.zip_file) if args.zip_file.exists() else None,
                             "databases": db_meta},
        "dialect": "sqlite",
        "n_questions": len(rows),
        "question_ids": [r["question_id"] for r in rows],
        "difficulty_counts": difficulty,
        "evidence_policy": "dataset-provided evidence fed to all primary arms",
        "gold_self_check": {"executed": len(rows), "errors": errors, "empty_results": empty},
    }
    mpath = ROOT / "benchmarks/manifests/bird_minidev_sqlite.json"
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({"questions": len(rows), "dbs": len(db_ids), "gold_errors": len(errors),
                      "gold_empty": len(empty), "manifest": str(mpath.relative_to(ROOT))}))


if __name__ == "__main__":
    main()
