# Resume evidence (SQL project)

Values for the resume macros, each traceable to a committed result file. All are measured; none
are extrapolated. Bullet wording below is a suggestion for owner review: the contract requires
owner review before switching the bullets to past tense or removing the planned markers.

```latex
\newcommand{\sqlEX}{66.0}          % arm D official EX, BIRD Mini-Dev original, held-out, Haiku 5.5
\newcommand{\sqlBaseEX}{64.8}      % arm A official EX, same 423 questions and protocol
\newcommand{\sqlN}{423}            % distinct held-out questions (split lists 425; 2 verbatim duplicates)
\newcommand{\sqlContext}{55.2}     % median paired schema-token reduction, D vs A, exact count_tokens
\newcommand{\sqlInvestigate}{80.0} % I2 adaptive: 12/15 frozen scenarios, Haiku 5.5
\newcommand{\sqlFixed}{80.0}       % I1 fixed decomposition: 12/15, same cases
\newcommand{\sqlM}{15}             % frozen eval scenarios (PostgreSQL demo)
\newcommand{\sqlLatency}{36.1}     % I2 p95 wall-clock seconds, all 15 cases, nearest-rank, sequential
```

| Macro | Value | Source |
|---|---|---|
| `\sqlEX` | 65.96 → 66.0 | `benchmarks/results/heldout_report.json` → `arms.D.official_ex_pct` (reconciled) |
| `\sqlBaseEX` | 64.78 → 64.8 | same file, `arms.A.official_ex_pct` |
| `\sqlN` | 423 | same file, `n`; decision D26 |
| `\sqlContext` | 55.2 | `schema_context_reduction.median_pct` (from `schema_tokens_heldout.json`) |
| `\sqlInvestigate` | 12/15 = 80.0 | `benchmarks/results/demo_eval_final/summary.json` → `I2.investigation_success` |
| `\sqlFixed` | 12/15 = 80.0 | same file, `I1.investigation_success` |
| `\sqlM` | 15 | same file, `n` |
| `\sqlLatency` | 36.1 | same file, `I2.wall_s_p95` |

## What the numbers do and do not support

- The D − A accuracy difference (+1.2 points) is **not statistically significant** (exact McNemar
  p = 0.55, 20 vs 25 discordant). Writing "vs" as if it were a clear improvement would overstate it.
  The supported claims are the context reduction at no significant accuracy loss, and the repair
  step's significant gain over the same first attempts (+1.65 points, p = 0.016; feedback beats
  equal-budget blind resampling, p = 0.031).
- The adaptive planner **ties** the fixed workflow (80.0% vs 80.0%). The current bullet's
  "target X% vs Y% fixed workflow" framing implies an advantage that was not found. Supported:
  zero false refusals (vs 1/12 for I1), 10/10 required values, 67/67 emitted claims verified.
- The model is Claude Haiku 5.5. The stack named on the resume (Python, LangGraph, FAISS,
  PostgreSQL, SQLGlot) matches the implementation.

## Suggested wording (for owner review)

> Built an agentic text-to-SQL pipeline with hybrid FAISS/BM25 schema retrieval, FK closure and
> execution-guided repair; on \sqlN{} held-out BIRD Mini-Dev questions it reached
> \textbf{\sqlEX\% execution accuracy} vs. \sqlBaseEX\% for full-schema generation while cutting
> median schema tokens by \sqlContext\%; repair added 1.7 points over identical first attempts
> (p = 0.016).

> Engineered bounded multi-query investigations over PostgreSQL with read-only execution, SQLGlot
> validation and verified numerical claims (100\% of emitted claims verified); the adaptive planner
> matched the fixed workflow at \sqlInvestigate\% task success across \sqlM{} frozen scenarios
> with zero false refusals, at \sqlLatency{} s p95 end-to-end latency.
