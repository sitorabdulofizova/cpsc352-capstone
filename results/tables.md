# Results (model Qwen/Qwen2.5-3B-Instruct)

Corpus: 250 docs, 25,138 words. Queries: 27 (22 answerable, 5 negative). Bootstrap: 10,000 query-level resamples.

## Table 1. System A (budget-matched) vs System B, paired on the same queries

| Metric | n | A mean [95% CI] | B mean [95% CI] | B - A [95% CI] | d_z | Test | p | W/L/T (B) | n needed |
|---|---|---|---|---|---|---|---|---|---|
| Task success | 27 | 0.630 [0.444, 0.815] | 0.481 [0.296, 0.667] | -0.148 [-0.407, 0.111] | -0.21 | Wilcoxon signed-rank | 0.285 (t-test 0.294) | 5/9/13 | 90 |
| NDCG@10 (answerable) | 22 | 0.788 [0.702, 0.869] | 0.642 [0.480, 0.790] | -0.146 [-0.302, -0.005] | -0.40 | Wilcoxon signed-rank | 0.075 (t-test 0.075) | 4/9/9 | 24 |
| Faithfulness | 27 | 0.914 [0.802, 1.000] | 1.000 [1.000, 1.000] | 0.086 [0.000, 0.198] | 0.32 | Wilcoxon signed-rank | 0.102 (t-test 0.110) | 3/0/24 | 38 |
| Citation validity | 10 | 0.667 [0.444, 0.889] | 1.000 [1.000, 1.000] | 0.200 [0.000, 0.500] | 0.47 | Wilcoxon signed-rank | 0.500 (t-test 0.168) | 2/0/8 | 17 |

## Table 2. Task success: System A fixed-k sweep vs System B

| System | Task success [95% CI] | B - A [95% CI] | p (Wilcoxon) | W/L/T (B) |
|---|---|---|---|---|
| A budget-matched (mean k = 3.7) | 0.630 [0.444, 0.815] | -0.148 [-0.407, 0.111] | 0.285 | 5/9/13 |
| A k = 2 | 0.630 [0.444, 0.815] | -0.148 [-0.407, 0.111] | 0.248 | 4/8/15 |
| A k = 5 | 0.667 [0.481, 0.852] | -0.185 [-0.444, 0.074] | 0.166 | 4/9/14 |
| A k = 10 | 0.704 [0.519, 0.852] | -0.222 [-0.444, 0.000] | 0.083 | 3/9/15 |
| B ReAct + CSP | 0.481 [0.296, 0.667] | - | - | - |

## Table 3. Task success by stratum (A budget-matched vs B)

| Stratum | n | A | B | W/L/T (B) |
|---|---|---|---|---|
| paraphrase | 8 | 0.88 | 0.38 | 0/4/4 |
| exact_code | 8 | 0.62 | 0.62 | 3/3/2 |
| negative | 5 | 0.60 | 1.00 | 2/0/3 |
| multi_hop | 6 | 0.33 | 0.00 | 0/2/4 |

## Table 4. CSP validation: share of queries violating each constraint

| | C1 | C2 | C3 | C4 | C5 | C6 | any |
|---|---|---|---|---|---|---|---|
| A (no repair loop) | 0.00 | 0.22 | 0.00 | 0.07 | 0.56 | 0.11 | 0.67 |
| B before repair | 0.04 | 0.11 | 0.00 | 0.11 | 0.11 | 0.07 | 0.37 |
| B after repair | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

B needed repair on 10 queries; fixed within budget (k<=3) on 4; abstained after the budget on 6. A produced valid JSON on 1.00 of queries and 14 hallucinated citations; B: 6 before repair, 0 after.

Negative queries: abstention rate A = 0.60, B = 1.00.

## Table 5. Cost and latency per query

| System | steps p50 | steps p95 | LLM calls | prompt tokens | output tokens | latency p50 (s) | latency p95 (s) | docs in context |
|---|---|---|---|---|---|---|---|---|
| A_matched | 0.0 | 0.0 | 1.0 | 959 | 91 | 4.71 | 6.76 | 3.7 |
| B | 2.0 | 4.7 | 4.1 | 5706 | 379 | 17.82 | 33.68 | 8.3 |

System B hit the depth limit (d = 5) on 1 queries.

## Table 6. Retrieval only (answerable queries, NDCG@10)

| Retriever | NDCG@10 [95% CI] |
|---|---|
| BM25 | 0.885 [0.812, 0.936] |
| Dense | 0.640 [0.488, 0.785] |
| Hybrid RRF | 0.801 [0.689, 0.902] |
| + Rerank | 0.881 [0.820, 0.937] |
| B (agent) | 0.642 [0.480, 0.790] |

## Table 7. Risk-coverage (confidence = C6 grounding score)

| tau | A coverage | A risk | B coverage | B risk |
|---|---|---|---|---|
| 0.0 | 0.89 | 0.42 | 0.48 | 0.38 |
| 0.5 | 0.81 | 0.36 | 0.48 | 0.38 |
| 0.75 | 0.78 | 0.33 | 0.48 | 0.38 |
| 0.9 | 0.78 | 0.33 | 0.48 | 0.38 |
| 1.0 | 0.78 | 0.33 | 0.48 | 0.38 |

Worst System B failures: q03, q05, q06 (full traces in worst_failures.jsonl).
