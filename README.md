# Agentic Data Investigation

A database-grounded analytical assistant. It answers a business question with a single safe SQL query, or runs a bounded multi-query investigation. Every query it runs is kept as evidence, and every number it shows is checked against those results.

**Status (2026-12-10):** the system, security layers, evaluators, demo and a global spend guard are built and tested with a scripted fake model. **No live-model results exist yet:** the authorized $5 Haiku 5.5 pilot is ready but blocked, because the API account has no credits (see [Remaining work](#remaining-work)).

## What is here

| Area | Path | Notes |
|---|---|---|
| Catalog, retrieval | `src/agentic_data/catalog` | SQLite/Postgres introspection, glossary, FAISS dense + BM25/identifier lexical, hybrid RRF, FK-closure, token-capped schema context |
| SQL agent | `src/agentic_data/agent` | LangGraph bounded graph: intent → retrieve → generate → validate → execute → repair (≤2) → verify. Anthropic adapter with structured outputs |
| Safe execution | `src/agentic_data/execution` | SQLGlot AST policy (fail-closed functions, no system catalogs, CTE-shadow rejection). SQLite: isolated `-I` subprocess, immutable read-only URI, authorizer, deadline, row/byte caps. Postgres: `analyst_ro` role, `READ ONLY` transaction, statement/lock timeouts, streaming caps |
| Investigation | `src/agentic_data/analysis` | I0 one-shot / I1 fixed plan / I2 adaptive plan↔investigate loop. Evidence registry, typed numeric claims checked with `Decimal`, declarative charts |
| Service + UI | `src/agentic_data/api`, `web/` | FastAPI: sessions, SSE progress, clarify, cancel, CSV export, rate limits. Static UI with evidence chips |
| Benchmark | `benchmarks/` | BIRD Mini-Dev SQLite (2026 update) preparation, frozen splits, arms A–E runner, official scorer wrapper, controls, retrieval recall |
| Demo data | `fixtures/commerce` | Synthetic commerce DB with two paired November-2025 scenarios (West volume drop vs. Electronics discounting). Glossary defines net revenue |

Design decisions and deviations from the spec are listed in [`docs/decisions.md`](docs/decisions.md).

## Run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra embed            # add --extra embed for MiniLM dense retrieval
uv run bi demo-data              # synthetic commerce SQLite snapshots -> data/fixtures/commerce
uv run pytest -q                 # fake-model + security tests (Postgres tests skip without DSNs)

# Model credentials (needed only for real runs)
ant auth login                   # or set ANTHROPIC_API_KEY
uv run bi serve                  # http://127.0.0.1:8000
uv run bi ask "Why did net revenue fall in November 2025 compared with October?" --db commerce_volume_west
```

Full stack on PostgreSQL (synthetic data only):

```bash
cp .env.example .env             # set passwords (and ANTHROPIC_API_KEY for model calls)
docker compose up -d --build     # db -> setup (load scenarios, create analyst_ro) -> api on 127.0.0.1:8000
# Postgres role/runner tests against it:
set -a; . ./.env; set +a
PG_ADMIN_DSN=postgresql://postgres:$PG_ADMIN_PASSWORD@localhost:5432/demo \
DEMO_PG_DSN=postgresql://analyst_ro:$DEMO_PG_RO_PASSWORD@localhost:5432/demo \
uv run pytest -q tests/test_postgres_security.py
```

Benchmark. Every paid call goes through the global spend guard, and paid calls are refused until a cap is set:

```bash
uv run bi prepare --release original   # primary: original 500 SELECT-only release from the official zip
uv run python -m agentic_data.agent.spend --set-cap 5.00   # global USD cap shared by all runs
uv run python -m agentic_data.agent.spend                  # ledger report: spent, reserved, tokens by type
MODEL_ID=claude-haiku-5-5 uv run bi eval --arm A --split pilot5 --run-name pilot5_A_haiku
MODEL_ID=claude-haiku-5-5 uv run bi eval --arm D --split pilot5 --run-name pilot5_D_haiku
# re-running the same command resumes; already-paid model calls replay from the cache for $0
uv run bi controls --release original  # scorer validation controls (no model)
uv run bi recall --release original --split dev   # schema-retrieval recall (no model)
```

## Measured so far (no model involved)

Primary benchmark: **BIRD Mini-Dev SQLite, original 500 SELECT-only release** (148 simple / 250 moderate / 102 challenging, 11 databases).

- **Gold self-check:** all 500 gold queries run on the pinned databases, with 0 errors and 0 empty results.
- **Scorer controls** (all 500 cases, official script unchanged; official and per-case totals reconciled):

  | Control | EX |
  |---|---|
  | gold self | 99.6% |
  | shifted gold | 0.0% |
  | constant `SELECT 1` | 3.0% |
  | empty | 0.0% |

  Gold self isn't 100% because gold queries 518 (card_games) and 701 (codebase_community) take more than 200 s each in SQLite on this machine. They always hit the official 30 s timeout, so the achievable ceiling here is 99.6% for any system.
- **Schema-retrieval recall, original dev split (n=75, MiniLM, k=12)**, before → after FK closure:

  | Mode | Table recall | All tables present | Column recall | Median context reduction* |
  |---|---|---|---|---|
  | dense | 0.928 → 0.971 | 0.933 | 0.917 | 57.8% |
  | lexical | 0.989 → 1.000 | 1.000 | 0.971 | 59.8% |
  | hybrid (declared default) | 0.978 → 0.996 | 0.987 | 0.972 | 56.5% |

  *Estimated at chars/4 and measured against the full rendered schema. This is not the resume `sqlContext` metric, which needs the provider tokenizer on evaluated question pairs.
- **Tests:** fake model, the spend guard, and security tests (172 locally, plus 23 Postgres role/runner tests against PostgreSQL 17.12). CI runs them all.
- The 2026 revision (secondary, `--release 2026`) has its own committed checks: scorer controls, and dev recall in `benchmarks/results/retrieval_recall_dev.json`.

Fake-model runs (`provider: fake`) only check the harness, and they're labeled that way in every manifest. They aren't model results.

## Remaining work

1. **Live-model evaluation is blocked: the Console account has no API credits.** The free token-count endpoint returns "credit balance is too low", so $0 has been spent. With credits, the authorized plan is: `pilot5` on `claude-haiku-5-5`, arms A vs D, under a $5 global cap. Nothing larger runs without owner approval.
2. After the pilot: the 25-question smoke split, then the frozen held-out run, variance repeats, and the demo I0/I1/I2 evaluation. Each needs owner approval.
3. Held-out retrieval recall is computed once, together with the final held-out run.
4. Independent human review of insight quality for demo investigations.
5. Public deployment isn't done, and it isn't authorized. The repo is private.

## Data and licences

BIRD Mini-Dev is CC BY-SA 4.0. Raw files are downloaded into the git-ignored `data/` directory and aren't redistributed. Gold SQL is read only by `benchmarks/evaluator`, and a test checks that the agent package never imports it. The demo uses synthetic data only.
