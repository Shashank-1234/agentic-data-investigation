"""Frozen demo investigation evaluation runner (I0 one-shot, I1 fixed, I2 adaptive).

Produces reports only; grading happens in a separate process (benchmarks.evaluator.demo_grade),
which is the only component reading expected results. Same questions, snapshots, provider and
comparable budgets across workflows.

Run: python -m benchmarks.demo_eval --workflows I0 I1 I2 --split eval [--provider fake]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from agentic_data.agent.model import ModelConfig, make_adapter
from agentic_data.analysis.investigation import InvestigationConfig, Investigator
from agentic_data.analysis.prompts import INVESTIGATION_PROMPT_HASH
from agentic_data.agent.prompts import GENERATION_PROMPT_HASH
from agentic_data.catalog.embed import make_embedder
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.executor import SafeExecutor
from agentic_data.execution.registry import DatabaseRegistry

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflows", nargs="*", default=["I0", "I1", "I2"])
    ap.add_argument("--split", default="eval", choices=["dev", "eval", "all"])
    ap.add_argument("--provider", default=None)
    ap.add_argument("--registry", default=str(ROOT / "config/demo_registry.yaml"))
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--no-grade", action="store_true")
    args = ap.parse_args()

    qs = yaml.safe_load((ROOT / "fixtures/demo_eval/questions.yaml").read_text())["questions"]
    qs = [q for q in qs if args.split == "all" or q["split"] == args.split]
    if args.ids:
        qs = [q for q in qs if q["id"] in set(args.ids)]
    mcfg = ModelConfig.from_env()
    if args.provider:
        mcfg.provider = args.provider
    if mcfg.provider == "fake":
        from tests.test_api import model_responder  # scripted harness model (mechanics only)
        from agentic_data.agent.model import FakeModelAdapter

        model = FakeModelAdapter(model_responder)
        model_manifest = {"provider": "fake", "model_id": "fake-model", "note": "HARNESS ONLY - NOT A MODEL RESULT"}
    else:
        model = make_adapter(mcfg)
        model_manifest = mcfg.manifest()

    reg = DatabaseRegistry.from_yaml(Path(args.registry), purpose="demo")
    catalog = CatalogStore(reg, ROOT / "runs/app/catalog", make_embedder("auto"))
    executor = SafeExecutor(reg, catalog.snapshots())
    cfg = InvestigationConfig()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "runs" / "demo_eval" / f"{stamp}_{args.split}_{model_manifest['model_id']}_{uuid.uuid4().hex[:4]}"
    run_dir.mkdir(parents=True)
    manifest = {"split": args.split, "question_ids": [q["id"] for q in qs], "workflows": args.workflows,
                "model": model_manifest, "investigation_prompt_hash": INVESTIGATION_PROMPT_HASH,
                "generation_prompt_hash": GENERATION_PROMPT_HASH,
                "budgets": {k: v for k, v in cfg.__dict__.items() if k != "sql"},
                "snapshots": {db: catalog.schema(db).data_snapshot_id for db in reg.ids()},
                "registry": str(Path(args.registry).relative_to(ROOT)), "started_at": stamp}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    with open(run_dir / "reports.jsonl", "w") as f:
        for wf in args.workflows:
            for q in qs:
                inv = Investigator(catalog, executor, model, InvestigationConfig())
                try:
                    rep = inv.run(q["db_id"], q["question"], wf).model_dump(mode="json")
                except Exception as e:  # noqa: BLE001 - every case gets a record
                    rep = {"status": "harness_error", "stop_reason": f"{type(e).__name__}: {str(e)[:200]}"}
                rep.update({"case_id": q["id"], "workflow": wf, "category": q["category"]})
                f.write(json.dumps(rep, default=str) + "\n")
                print(f"{wf} {q['id']} {rep.get('status')} ({rep.get('stop_reason')})", flush=True)
    if not args.no_grade:
        subprocess.run([sys.executable, "-m", "benchmarks.evaluator.demo_grade", "--run", str(run_dir),
                        "--registry", args.registry], cwd=ROOT, check=False)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
