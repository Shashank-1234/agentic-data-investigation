"""Per-case execution match, run inside the official scorer's environment (stdlib only).

Query plans, and so timeouts, depend on the SQLite build: the official scorer's isolated Python
ships a newer SQLite than the project environment, which can turn a 60 s query into a 1 s one.
Running per-case scoring in the same interpreter keeps it reconciled with the official total.

Input (argv[1]): JSON list of [pred_sql, gold_sql, db_path]. Output (stdout): JSON
{"sqlite_version": ..., "results": [[ex, status], ...]}.
"""

import json
import multiprocessing as mp
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

TIMEOUT_S = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0


def _exec_pair(args):
    pred, gold, db_path = args
    # same open mode and comparison as the official evaluation_utils.execute_sql
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(pred)
        pr = cur.fetchall()
        cur.execute(gold)
        gr = cur.fetchall()
        return (1 if set(pr) == set(gr) else 0), "ok"
    except Exception as e:  # noqa: BLE001
        return 0, f"error: {str(e)[:120]}"
    finally:
        conn.close()


def _with_timeout(args):
    with mp.get_context("spawn").Pool(1) as pool:
        res = pool.apply_async(_exec_pair, (args,))
        try:
            return list(res.get(timeout=TIMEOUT_S))
        except mp.TimeoutError:
            pool.terminate()
            return [0, "timeout"]


if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1]))
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    with ThreadPoolExecutor(workers) as tp:
        results = list(tp.map(_with_timeout, jobs))
    print(json.dumps({"sqlite_version": sqlite3.sqlite_version, "python": sys.version.split()[0],
                      "results": results}))
