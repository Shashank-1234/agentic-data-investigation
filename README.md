# Agentic Data Investigation

A database-grounded analytical assistant. It answers a business question with a single safe SQL query, or runs a bounded multi-query investigation. Every query it runs is kept as evidence, and every number it shows is checked against those results.

**Status (2026-12-10):** the system, security layers, evaluators and demo are built and tested with a scripted fake model. **No live-model results exist yet.** Benchmark and investigation runs need Anthropic credentials and an owner-approved cost cap (see [Remaining work](#remaining-work)).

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

Benchmark (needs credentials and spend authorization for anything except `--provider fake`):

```bash
uv run bi prepare                # downloads pinned BIRD Mini-Dev artifacts, verifies sha256, writes manifests
uv run bi controls               # scorer validation controls
uv run bi recall --split dev     # schema-retrieval recall (evaluator)
uv run bi eval --arm D --split smoke --max-cost 5      # predictions -> runs/<id>, then scored in a separate process
uv run bi demo-eval --workflows I0 I1 I2 --split eval  # demo investigation evaluation
```

## Measured so far (no model involved)

- **BIRD gold self-check:** all 500 gold queries run on the pinned databases; 0 errors, 0 empty results.
- **Scorer controls** (all 500, official script unchanged; official total and per-case EX reconciled):

  | Control | EX |
  |---|---|
  | gold self | 100% |
  | shifted gold | 0.2% |
  | constant `SELECT 1` | 1.2% |
  | empty | 0% |

- **Schema-retrieval recall, dev split (n=75, MiniLM, k=12),** before → after FK closure:

  | Mode | Table recall | Column recall |
  |---|---|---|
  | dense | 0.840 → 0.918 | 0.812 |
  | lexical | 0.934 → 0.967 | 0.925 |
  | hybrid | 0.928 → 0.978 | 0.934 |

  Hybrid had every gold table present in 92.0% of cases, with a median context reduction of 63% against the full schema.
- **Tests:** 160 pass locally with the fake model plus 23 Postgres role/runner tests against PostgreSQL 17.12. CI runs both.

Fake-model runs (`provider: fake`) only check the harness, and they're labeled that way in every manifest. They aren't model results.

## Remaining work

1. **Live-model evaluation (blocked):** this machine has no Anthropic credentials, and the spec requires owner approval before spending past a cost cap. Once both are in place, the next steps are: dev runs of arms A–E, then the frozen held-out run (425 cases), then repeat variance on the 40-case subset, then demo I0/I1/I2.
2. Held-out retrieval recall is computed once, together with the final held-out run.
3. Independent human review of insight quality for demo investigations. The deterministic rubric only checks numbers, behavior and keywords.
4. Public deployment isn't done, and it isn't authorized. The repo is private.

## Data and licences

BIRD Mini-Dev is CC BY-SA 4.0. Raw files are downloaded into the git-ignored `data/` directory and aren't redistributed. Gold SQL is read only by `benchmarks/evaluator`, and a test checks that the agent package never imports it. The demo uses synthetic data only.
