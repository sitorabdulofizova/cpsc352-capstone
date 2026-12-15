# CPSC 352 Final Capstone: Verified Course Advising

**ReAct + CSP Agent (System B) vs. Single-Turn Reflex RAG (System A)** over the Trinity College Bulletin
(Turnkey Project 1). Sitora Abdulofizova, solo project, Fall 2026.

**Research question:** does a ReAct agent with domain tools and a CSP validate-repair loop measurably
outperform a budget-matched single-turn reflex RAG baseline, and on which query types?

## Run it (Google Colab)

1. Open `CPSC352_Capstone_Final.ipynb` in Colab and choose **Runtime -> Change runtime type -> T4 GPU**.
2. Paste this repository's URL into `REPO_URL` in the first cell (or leave it empty and upload the repo zip),

   then **Runtime -> Run all**.

No API key is needed: the LLM is **Qwen2.5-3B-Instruct** running locally on Colab's free T4 GPU with greedy
decoding (an option listed in the course guide). `--backend gemini` with a `GEMINI_API_KEY` is also supported.
The full run takes about 30-40 minutes. Every LLM response is cached in
`results/llm_cache.jsonl`, so a re-run reproduces the results exactly without new API calls.
Offline check with no key: `python tests/test_pipeline.py` and `python run_benchmark.py --mock`
(the mock run only tests the code paths; its numbers are not results).

## Results (Qwen2.5-3B-Instruct, 27 queries, 95% bootstrap CIs, 10,000 query-level resamples)

| Metric | A: reflex RAG (budget-matched) | B: ReAct + CSP | B - A [95% CI] | Wilcoxon p | W/L/T |
|---|---|---|---|---|---|
| Task success | 0.630 [0.444, 0.815] | 0.481 [0.296, 0.667] | -0.148 [-0.407, 0.111] | 0.285 | 5/9/13 |
| NDCG@10 (22 answerable) | 0.788 [0.702, 0.869] | 0.642 [0.480, 0.790] | -0.146 [-0.302, -0.005] | 0.075 | 4/9/9 |
| Faithfulness (C6) | 0.914 [0.802, 1.000] | 1.000 [1.000, 1.000] | +0.086 [0.000, 0.198] | 0.102 | 3/0/24 |
| Abstention on unanswerable | 3 of 5 | 5 of 5 | | | |
| Hallucinated citations | 14 | 0 (6 before repair) | | | |
| Queries with a CSP violation | 0.67 | 0.00 (0.37 before repair) | | | |

**Finding:** no detectable task-success difference at n = 27 (a measured null), with B clearly safer and about
6x more expensive in tokens. Trace analysis attributes B's losses to tool-selection errors by the 3B model, not to
tool capability. Full analysis: `report/CPSC352_Capstone_Report.pdf`; every number is in `results/`.

**Reproducibility:** a second, independent run of the whole notebook in a fresh Colab session reproduced all 27
System B traces (every tool call) and all 108 System A outputs exactly (`results/rerun_check.json`).

The results in `results/` were re-scored with `python run_benchmark.py --rescore` after two scoring bugs found
while auditing outputs were fixed (q16 answer-key phrasing, an abstention phrase); this re-uses the saved model
outputs and changes three outcomes. The original run's numbers are in `results/original_run_summary.json`.

## Repository layout

| Path | What it is |
|---|---|
| `data/corpus_project_a_trinity.json` | Bundled corpus: 250 documents, 25,180 words (passes `verify_corpus.py`) |
| `data/queries.tsv` | 27 queries: 8 paraphrase, 8 exact identifier, 5 negative, 6 multi-hop |
| `data/qrels.tsv` | 296 graded (0-3) query-document judgments |
| `data/kappa_pairs.tsv` | 109 dual-annotated pairs (p_o = 0.862, kappa = 0.752, kappa_w = 0.841) |
| `data/answer_keys.json` | Deterministic task-success keys per query |
| `src/corpus.py` | Cleaning (ids, hyphenation, two-course docs) and the parsed course index |
| `src/retrieval.py` | BM25 + all-MiniLM-L6-v2 dense, RRF (k = 60), ms-marco-MiniLM-L-6-v2 reranking |
| `src/tools.py` | `search_catalog`, `check_prerequisite`, `check_distribution`, `filter_courses` |
| `src/csp.py` | Output schema as a CSP (C1-C6) and the deterministic claim checker |
| `src/systems.py` | System A (reflex RAG) and System B (ReAct, d <= 5, repair k <= 3) |
| `src/llm.py` | Local Qwen2.5 backend (default), Gemini client, response cache, and the test MockLLM |
| `src/evaluate.py` | NDCG@10, task success, citation validity, faithfulness, abstention |
| `src/stats.py` | 10,000-sample query-level bootstrap, paired t / Wilcoxon, d_z, W/L/T, required n, risk-coverage |
| `src/figures.py` | Report figures |
| `run_benchmark.py` | Runs everything and writes `results/` |
| `results/` | Traces, execution log, per-query scores, tables, figures, summary, LLM response cache |
| `report/` | Technical report (PDF) |

## Systems

**System A (baseline):** query -> hybrid retrieval -> top-k entries -> one LLM call -> answer. No tools,
no loop, no validation. Budget matching: for every query, k = the number of distinct documents System B
had in context on that query; a fixed-k sweep (k = 2, 5, 10) is reported too.

**System B:** a ReAct loop treated as state-space search. The state is the Thought/Action/Observation
history, actions are tool calls, path cost is tokens, and the goal test is the C6 entailment check.
Depth is bounded at d <= 5. The final answer is validated as a CSP:

| Constraint | Rule |
|---|---|
| C1 | All keys present with correct types/domains; answered -> non-empty answer; abstained -> no citations |
| C2 | Every cited course exists in the catalog and was observed for this query |
| C3 | `can_waive = true` -> an observed entry states an explicit department-chair approval policy |
| C4 | `instructor_permission = true` -> a cited entry has a "permission of instructor" clause |
| C5 | `credit_units` is null or a value/range stated by a cited entry, within [0.25, 2.0] |
| C6 | Every course mention, credit value and "X requires Y" link in the answer is supported by observed text |

A violation triggers a repair prompt naming the exact violated constraints (retry budget k <= 3); an  
answer that is still invalid becomes an abstention. Confidence for the risk-coverage curve is the C6  
grounding score, computed the same way for both systems.
