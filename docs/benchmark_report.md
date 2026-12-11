# Benchmark report

All numbers are from live model runs recorded in this repository. Raw run directories live under
`runs/` (git-ignored); the committed files under `benchmarks/results/` are generated from them.
Architecture frozen at tag `frozen-v1` (`benchmarks/manifests/frozen_v1.json`); later changes are
listed under "Changes after the freeze".

## Experiment A: BIRD Mini-Dev (original SQLite release), held-out split

| Setting | Value |
|---|---|
| Model | `claude-haiku-5-5`, effort `medium`, adaptive thinking (model default) |
| Questions | **423 distinct** held-out questions (the split lists 425; question_id 137 and 138 appear twice verbatim in the release, see D26) |
| Tuning | dev split (75) only; held-out run once after the freeze |
| Evidence | dataset evidence fed to every arm |
| Scoring | pinned official `evaluation_ex.py` (bird-bench/mini_dev@1c49a37), 30 s timeout, CPython 3.11.15 / SQLite 3.54.1; per-case scoring in the same interpreter, reconciled exactly for every arm |
| Concurrency | 4 cases at a time |

### Execution accuracy

| Arm | Description | Official EX | simple / moderate / challenging | Valid SQL | Calls/q | Schema tokens (median, exact) |
|---|---|---|---|---|---|---|
| A | full schema, direct generation | **64.78** | 78.74 / 59.72 / 56.47 | 99.8% | 1.00 | 2,619 |
| B | dense retrieval + FK closure | 61.94 | 80.31 / 56.40 / 48.24 | 95.3% | 1.00 | 892 |
| C | hybrid retrieval + FK closure | 64.30 | 82.68 / 57.82 / 52.94 | 99.3% | 1.00 | 922 |
| D | hybrid + FK closure + execution-guided repair | **65.96** | 83.46 / 59.72 / 55.29 | 100% | 1.05 | 922 |
| E | hybrid + blind resample at D's budget | 64.54 | 82.68 / 58.29 / 52.94 | 99.5% | 1.05 | 922 |

Missing predictions, invalid SQL, timeouts and policy rejects all count as wrong (all-case denominator).

### Paired comparisons (same 423 questions, exact McNemar test)

| Comparison | Only first right | Only second right | Δ points | p |
|---|---|---|---|---|
| D vs A (headline) | A 20 | D 25 | +1.18 | 0.55 |
| C vs A (retrieval alone) | A 20 | C 18 | −0.47 | 0.87 |
| C vs B (hybrid vs dense) | B 14 | C 24 | +2.36 | 0.14 |
| D vs C (repair) | C 0 | D 7 | +1.65 | **0.016** |
| D vs E (feedback vs blind resample) | E 0 | D 6 | +1.42 | **0.031** |

Reading: the full pipeline's accuracy gain over full-schema direct generation (+1.2 points) is **not
statistically significant** at n=423. Retrieval cuts schema context without a significant accuracy
cost; the repair step adds a significant +1.65 points over the same first attempts (7 recovered,
0 broken), and execution feedback beats an equal-budget blind resample.

C and E replay D's first attempts (identical requests, one sample; D28), so the C/D/E comparisons
isolate the repair step on identical first attempts.

### Schema context

Median over the 423 paired questions of 100 × (1 − D schema tokens / A schema tokens): **55.2%**
(IQR 38.9–69.5). Schema context only, Anthropic `count_tokens` for `claude-haiku-5-5`, same
serializer, recounted exactly with no estimates (`benchmarks/results/schema_tokens_heldout.json`,
0 count failures, 0 table mismatches against the run records). Full-schema contexts were never
truncated (0 cases).

Retrieval recall on the held-out split (`retrieval_recall_original_heldout.json`, k=12):

| Mode | Table recall (post-closure) | All gold tables present | Column recall | Join-path coverage |
|---|---|---|---|---|
| dense | 0.938 | 0.859 | 0.878 | 0.829 |
| lexical | 0.990 | 0.977 | 0.968 | 0.972 |
| hybrid | 0.997 | 0.991 | 0.974 | 0.989 |

### Repair

Arm D triggered repair on 20/423 questions (17 empty/all-NULL result reviews, 3 errors): 7 went from
wrong to right, 0 from right to wrong, 13 unchanged. The live injected-failure check
(`live_repair_check.json`, dev): 8/8 broken first attempts repaired to executable SQL, 7/8 correct.

### Cost and latency (actual)

| Arm | Spend this run | Cost/question (incl. replayed calls at original cost) | Latency p50 / p95 |
|---|---|---|---|
| A | $0.2806 | $0.00066 | 2.81 s / 5.12 s |
| D | $0.2228 | $0.00053 | 3.14 s / 6.11 s |
| B | $0.1992 | $0.00051 | n/a (42 replayed) |
| C | $0.0000 | $0.00050 | n/a (all replayed) |
| E | $0.0128 | $0.00053 | n/a (first attempts replayed) |

Latency: nearest-rank quantiles over cases with no replayed calls, wall clock per question, 4
concurrent cases.

### Run-to-run variance (dev, 40 questions, 3 samples each)

A: 55.0 / 60.0 / 57.5 (sd 2.5); D: 60.0 / 62.5 / 70.0 (sd 5.2). D ≥ A in every repeat (+5.0, +2.5,
+12.5). This subset is part of the tuning split, so it supports the direction of the held-out result
but does not replace it (`variance_repeats.json`).

## Experiment B: investigation scenarios (seeded PostgreSQL demo)

15 frozen eval scenarios on two synthetic snapshots (paired driver-shift pair, clarification,
refusal/adversarial, unsupported causal inference, empty period, reconciliation), identical
snapshots, questions and budgets (≤4 sub-questions, ≤8 queries, ≤16 model calls, 60 s wall) for
all workflows. Rubric frozen before the runs (`benchmarks/evaluator/demo_expected.yaml`); success =
correct behavior, required values matched by verified claims within tolerance, required finding
keywords, no causal overreach, no unsupported numbers. Missing answers and errors count as failures.
Cases run one at a time; latency is wall clock from start to final report, nearest-rank, all cases.

### Haiku 5.5 (primary)

| Workflow | Success | Required numbers | Claims verified | Clarify/refuse correct | False refusal/clarify | Cost/success | p50 / p95 |
|---|---|---|---|---|---|---|---|
| I0 one-shot | 11/15 | 9/10 | 32/32 | 2/3 | 2/12 | $0.0018 | 8.1 s / 26.3 s |
| I1 fixed decomposition | **12/15 (80.0%)** | 10/10 | 59/59 | 2/3 | 1/12 | $0.0030 | 10.3 s / 35.5 s |
| I2 adaptive planner | **12/15 (80.0%)** | 10/10 | 67/67 | 2/3 | 0/12 | $0.0030 | 12.5 s / **36.1 s** |

### Sonnet 5.5 (selective stronger-model check, same cases and budgets)

| Workflow | Success | Required numbers | Claims verified | False refusal/clarify | Cost/success | p50 / p95 |
|---|---|---|---|---|---|---|
| I0 | 11/15 | 9/10 | 30/30 | 2/12 | $0.028 | 5.4 s / 15.7 s |
| I1 | 11/15 | 10/10 | 93/93 | 0/12 | $0.075 | 19.9 s / 31.7 s |
| I2 | 12/15 | 10/10 | 53/53 | 0/12 | $0.052 | 13.6 s / 54.4 s |

Reading: **the adaptive planner does not beat the fixed workflow** on this suite (tie on Haiku,
+1 case on Sonnet, n=15). It had no false refusals on either model and every emitted claim
verified. Adaptive follow-up on the driver-shift pair was not achieved by I2 on either model (0/2):
on the discount scenario (e02) it never drilled into product categories. On the system-catalog
request (e11) I2's planner declined but reported `incomplete` rather than `refused`, which the
frozen rubric scores as a failure; the score was not changed after the run.

## Spend

Ledger total $3.07 of the $5.00 cap (3,648 requests, 0 errors, 0 truncated outputs): Haiku 5.5
$1.15, Sonnet 5.5 $1.74, and 3 Sonnet-5 fallback responses (after a Sonnet 5.5 refusal on e11)
charged at the guard's worst case ($0.18) because Sonnet 5 has no verified pricing in the
manifest; at Sonnet 5's listed $2/$10 those 3 calls cost about $0.014, so provider spend is about
$2.91. Every non-replayed request's ledger cost equals an independent recomputation from its
recorded tokens and the published prices.

## Changes after the freeze

- Arm E: resamples are drawn as new samples (the first E run was answered from the cache and is
  discarded; D28). Code paths for A–D unchanged.
- Scoring: each distinct question scored once, per-case scoring in the official interpreter (D26–D27).
- Measurement: schema token counts never fall back to estimates (D29).
- PostgreSQL: SQLSTATE 0A000 is a policy violation only for data-modifying statements (D30). No query
  in the Haiku investigation run hit an error, so its results are unaffected.

## Reproduce

```bash
uv run python -m agentic_data.agent.spend --set-cap 5
for arm in A B C D E; do
  MODEL_PROVIDER=anthropic MODEL_ID=claude-haiku-5-5 MODEL_EFFORT=medium \
  uv run python -m benchmarks.runner --arm $arm --split heldout --run-name heldout_${arm}_haiku --max-concurrency 4
done
uv run python -m benchmarks.count_schema_tokens --arms A B D
uv run python -m benchmarks.report --prefix heldout --model haiku
uv run python -m benchmarks.evaluator.retrieval_recall --release original --split heldout
docker compose up -d db setup   # seeded PostgreSQL demo (synthetic)
DEMO_PG_DSN=... MODEL_PROVIDER=anthropic MODEL_ID=claude-haiku-5-5 MODEL_CACHE_NAMESPACE=final_eval_v1 \
  uv run python -m benchmarks.demo_eval --workflows I0 I1 I2 --split eval \
  --registry config/demo_registry.postgres.yaml --run-name eval_haiku_final
```

Checksums: dataset manifest and splits SHA-256 are in `benchmarks/manifests/frozen_v1.json` and in
every run manifest.
