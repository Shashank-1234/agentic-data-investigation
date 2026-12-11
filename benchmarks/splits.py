"""Freeze development / held-out splits by stable question ID, stratified by (db_id, difficulty).

Written once, before any model results, and committed. Uses only agent-visible question metadata.
  dev:      75 cases (prompt/retrieval tuning allowed)
  smoke:    25-case subset of dev (cheap end-to-end checks)
  variance: 40-case subset of dev, repeated 3x for model variance
  heldout:  remaining 425 cases (primary independent comparison)
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = "agentic-data-investigation-2026-12-10"
N_DEV, N_SMOKE, N_VAR = 75, 25, 40


def _key(qid: int, salt: str) -> str:
    return hashlib.sha256(f"{SEED}:{salt}:{qid}".encode()).hexdigest()


def stratified_pick(rows: list[dict], n: int, salt: str) -> list[int]:
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        strata[(r["db_id"], r["difficulty"])].append(r)
    for v in strata.values():
        v.sort(key=lambda r: _key(r["question_id"], salt))
    total = len(rows)
    # largest-remainder allocation
    quotas = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    rest = n - sum(alloc.values())
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), str(k)))[:rest]:
        alloc[k] += 1
    picked = []
    for k, v in strata.items():
        picked.extend(r["question_id"] for r in v[: alloc[k]])
    # The official scorer divides by per-difficulty counts: guarantee >= 1 case per difficulty,
    # swapping out the lowest-priority case of the largest difficulty bucket.
    by_id = {r["question_id"]: r for r in rows}
    for diff in sorted({r["difficulty"] for r in rows}):
        if any(by_id[q]["difficulty"] == diff for q in picked):
            continue
        cand = sorted((r for r in rows if r["difficulty"] == diff), key=lambda r: _key(r["question_id"], salt))
        counts = defaultdict(int)
        for q in picked:
            counts[by_id[q]["difficulty"]] += 1
        big = max(counts, key=lambda d: (counts[d], d))
        drop = max((q for q in picked if by_id[q]["difficulty"] == big), key=lambda q: _key(q, salt))
        picked.remove(drop)
        picked.append(cand[0]["question_id"])
    return sorted(picked)


def freeze_pilot(rel, rows: list[dict], n: int) -> None:
    splits = json.loads(rel.splits.read_text())
    smoke = set(splits["smoke"])
    smoke_rows = [r for r in rows if r["question_id"] in smoke]
    ids = stratified_pick(smoke_rows, n, f"pilot{n}")
    path = rel.splits.with_name(rel.splits.name.replace("splits", "subsets"))
    subsets = json.loads(path.read_text()) if path.exists() else {}
    name = f"pilot{n}"
    if name in subsets:
        raise SystemExit(f"{name} already frozen in {path}; refusing to overwrite")
    by_id = {r["question_id"]: r for r in rows}
    subsets[name] = {"ids": ids, "from": "smoke", "release": rel.name,
                     "rule": f"stratified_pick(smoke rows, {n}, salt='pilot{n}'): sha256-ordered, stratified by "
                             "(db_id, difficulty), largest remainder, >=1 case per difficulty",
                     "cases": [{"question_id": i, "db_id": by_id[i]["db_id"], "difficulty": by_id[i]["difficulty"]}
                               for i in ids]}
    path.write_text(json.dumps(subsets, indent=1) + "\n")
    print(name, subsets[name]["cases"])


def main() -> None:
    import argparse

    from benchmarks.datasets import get as get_release

    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=None)
    ap.add_argument("--pilot", type=int, default=None,
                    help="freeze an N-case pilot subset of the existing smoke split (subsets file)")
    args = ap.parse_args()
    rel = get_release(args.release)
    rows = [json.loads(line) for line in rel.questions.read_text().splitlines()]
    if args.pilot:
        return freeze_pilot(rel, rows, args.pilot)
    dev = stratified_pick(rows, N_DEV, "dev")
    dev_rows = [r for r in rows if r["question_id"] in set(dev)]
    smoke = stratified_pick(dev_rows, N_SMOKE, "smoke")
    variance = stratified_pick(dev_rows, N_VAR, "variance")
    heldout = sorted(r["question_id"] for r in rows if r["question_id"] not in set(dev))
    out = {"seed": SEED, "method": "sha256-ordered stratified by (db_id, difficulty), largest remainder",
           "dev": dev, "smoke": smoke, "variance": variance, "heldout": heldout,
           "all": sorted(r["question_id"] for r in rows)}
    def diffs(ids):
        s = set(ids); c = defaultdict(int)
        for r in rows:
            if r["question_id"] in s:
                c[r["difficulty"]] += 1
        return dict(c)
    out["difficulty_counts"] = {k: diffs(out[k]) for k in ("dev", "smoke", "variance", "heldout")}
    out["release"] = rel.name
    path = rel.splits
    if path.exists():
        raise SystemExit(f"{path} already exists: splits are frozen; refusing to overwrite")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print({k: len(out[k]) for k in ("dev", "smoke", "variance", "heldout")}, out["difficulty_counts"])


if __name__ == "__main__":
    main()
