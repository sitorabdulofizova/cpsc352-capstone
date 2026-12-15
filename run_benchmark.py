"""Run the full A/B benchmark end to end and write every result to results/.

    python run_benchmark.py                 # real run (needs GEMINI_API_KEY)
    python run_benchmark.py --mock          # offline smoke test with the deterministic MockLLM

Outputs (results/): traces_B.jsonl, runs_A.jsonl, execution_log.csv, per_query.csv, retrieval.csv,
summary.json, tables.md, worst_failures.json, figures/*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from corpus import Corpus  # noqa: E402
from evaluate import load_keys, load_qrels, load_queries, ndcg_at_k, first_relevant_rank, score_record  # noqa: E402
from llm import GeminiLLM, LocalHFLLM, MockLLM  # noqa: E402
from retrieval import HybridRetriever  # noqa: E402
from stats import bootstrap_ci, paired, percentile, risk_coverage  # noqa: E402
from systems import SystemA, SystemB  # noqa: E402
from tools import Tools  # noqa: E402
import figures  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STRATA = ["paraphrase", "exact_code", "negative", "multi_hop"]


def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else f"{x:.{d}f}"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_systems(args, corpus, queries, qrels, out, t_start, strata_of):
    retriever = HybridRetriever(corpus)
    tools = Tools(corpus, retriever)
    if args.mock:
        llm = MockLLM()
        print("[llm] MockLLM (offline test mode - results are NOT real)")
    elif args.backend == "local":
        llm = LocalHFLLM(model_name=args.model or "Qwen/Qwen2.5-3B-Instruct",
                         cache_path=os.path.join(out, "llm_cache.jsonl"))
    else:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            sys.exit("Set GEMINI_API_KEY (Colab: Secrets panel), use --backend local, or run with --mock.")
        llm = GeminiLLM(api_key=key, models=[args.model] if args.model else None,
                        min_interval_s=args.min_interval, cache_path=os.path.join(out, "llm_cache.jsonl"))

    # ------------------------------------------- 1. retrieval comparison (no LLM)
    ret_rows = []
    for q in queries:
        if strata_of[q["qid"]] == "negative":
            continue
        rk = retriever.all_rankings(q["text"], 10)
        row = {"qid": q["qid"], "stratum": q["stratum"]}
        for m, ranked in rk.items():
            row[f"ndcg10_{m}"] = ndcg_at_k(ranked, qrels.get(q["qid"], {}), 10)
            row[f"first_rel_rank_{m}"] = first_relevant_rank(ranked, qrels.get(q["qid"], {}))
        ret_rows.append(row)
    write_csv(os.path.join(out, "retrieval.csv"), ret_rows)

    # ------------------------------------------------------------- 2. System B
    sys_b = SystemB(corpus, tools, llm, max_depth=5, max_repairs=3)
    recs_b = []
    for i, q in enumerate(queries, 1):
        rec = sys_b.run(q["qid"], q["text"])
        rec["stratum"] = q["stratum"]
        recs_b.append(rec)
        print(f"[B {i:2d}/{len(queries)}] {q['qid']} steps={rec['n_steps']} repairs={rec['repairs']} "
              f"initial_valid={rec['initial_validation']['valid']} calls={rec['llm_calls']} "
              f"t={rec['latency_s']:.1f}s | elapsed {time.time() - t_start:.0f}s")
    write_jsonl(os.path.join(out, "traces_B.jsonl"), recs_b)

    # ------------------------------------------- 3. System A (budget-matched + sweep)
    sys_a = SystemA(corpus, retriever, llm)
    ks = [int(k) for k in args.ks.split(",") if k]
    recs_a = []
    for i, (q, rb) in enumerate(zip(queries, recs_b), 1):
        k_match = int(min(10, max(1, len(rb["context_docs"]))))
        r = sys_a.run(q["qid"], q["text"], k_match)
        r["system"] = "A_matched"; r["stratum"] = q["stratum"]
        recs_a.append(r)
        for k in ks:
            r = sys_a.run(q["qid"], q["text"], k)  # identical prompts are served from the cache
            r["stratum"] = q["stratum"]
            recs_a.append(r)
        print(f"[A {i:2d}/{len(queries)}] {q['qid']} matched k={k_match} + sweep {ks} | elapsed {time.time() - t_start:.0f}s")
    write_jsonl(os.path.join(out, "runs_A.jsonl"), recs_a)
    return retriever, recs_b, recs_a, ret_rows, ks, llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="offline run with MockLLM (testing only)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--ks", default="2,5,10", help="fixed-k sweep for System A")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N queries (debugging)")
    ap.add_argument("--min-interval", type=float, default=4.5, help="seconds between Gemini calls (rate limit)")
    ap.add_argument("--model", default=None, help="model name (Gemini model, or HuggingFace id for --backend local)")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score saved traces in --out (no LLM, no retrieval): use after fixing a scoring bug")
    ap.add_argument("--backend", default="local", choices=["local", "gemini"],
                    help="local = free Qwen2.5 on the Colab GPU (default); gemini = Google AI Studio key")
    args = ap.parse_args()
    out = args.out
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    t_start = time.time()

    # ---------------------------------------------------------------- data
    corpus = Corpus(os.path.join(HERE, "data", "corpus_project_a_trinity.json"))
    cs = corpus.stats()
    print(f"[corpus] {cs['documents']} documents, {cs['words']:,} words, {cs['course_listings']} course listings "
          f"({cs['distinct_courses']} distinct courses)")
    assert cs["documents"] >= 100 and cs["words"] >= 25_000, "corpus below the scale floor"
    queries = load_queries(os.path.join(HERE, "data", "queries.tsv"))
    if args.limit:
        queries = queries[:args.limit]
    qrels = load_qrels(os.path.join(HERE, "data", "qrels.tsv"))
    keys = load_keys(os.path.join(HERE, "data", "answer_keys.json"))
    strata_of = {q["qid"]: q["stratum"] for q in queries}
    print(f"[bench] {len(queries)} queries: " + ", ".join(f"{s}={sum(q['stratum'] == s for q in queries)}" for s in STRATA))

    if args.rescore:
        prev = json.load(open(os.path.join(out, "summary.json")))
        recs_b = [json.loads(l) for l in open(os.path.join(out, "traces_B.jsonl"))]
        recs_a = [json.loads(l) for l in open(os.path.join(out, "runs_A.jsonl"))]
        with open(os.path.join(out, "retrieval.csv")) as fh:
            ret_rows = [{k: (v if k in ("qid", "stratum") else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]
        ks = sorted({r["k"] for r in recs_a if str(r["system"]).startswith("A_k")})

        class _Prev:  # carries the original run's metadata into the new summary
            model = prev.get("model"); calls = prev.get("llm_api_calls"); model_switches = prev.get("model_switches", [])
        llm = _Prev()

        class _R:
            dense_backend = prev.get("dense_backend"); rerank_backend = prev.get("rerank_backend")
        retriever = _R()
        # re-validate saved outputs with the current checker
        from csp import Context, validate
        for rec in recs_b + recs_a:
            if rec["system"] != "B" and rec.get("json_valid"):
                v = validate(rec["output"], Context(corpus, rec["context_docs"]))
                rec["initial_validation"] = rec["final_validation"] = v.to_dict()
        print(f"[rescore] {len(recs_b)} B traces and {len(recs_a)} A runs from {out} (original run: {prev.get('model')})")
    else:
        retriever, recs_b, recs_a, ret_rows, ks, llm = run_systems(args, corpus, queries, qrels, out, t_start, strata_of)

    # ------------------------------------------------------------- 4. scoring
    rows = []
    for rec in recs_b + recs_a:
        s = score_record(rec, keys[rec["qid"]], qrels.get(rec["qid"], {}), corpus)
        s["stratum"] = strata_of[rec["qid"]]
        if rec["system"] == "A_matched":
            s["k"] = rec["k"]
        rows.append(s)
    write_csv(os.path.join(out, "per_query.csv"), rows)
    by = {}
    for r in rows:
        by.setdefault(r["system"], {})[r["qid"]] = r
    qids = [q["qid"] for q in queries]
    answerable = [q for q in qids if strata_of[q] != "negative"]
    negatives = [q for q in qids if strata_of[q] == "negative"]
    A, B = by["A_matched"], by["B"]

    def col(sysd, metric, subset):
        return [sysd[q][metric] for q in subset]

    # execution log (Milestone 2): per-query latency, tokens, steps, retrieval ranks
    ret_by = {r["qid"]: r for r in ret_rows}
    log = []
    for q in qids:
        for name in ("A_matched", "B"):
            r = by[name][q]
            log.append({"qid": q, "stratum": strata_of[q], "system": name, "latency_s": r["latency_s"],
                        "llm_calls": r["llm_calls"], "prompt_tokens": r["prompt_tokens"],
                        "output_tokens": r["output_tokens"], "steps": r["n_steps"], "repairs": r["repairs"],
                        "context_docs": r["n_context_docs"], "first_rel_rank_system": r["first_rel_rank"],
                        "first_rel_rank_bm25": ret_by.get(q, {}).get("first_rel_rank_bm25"),
                        "first_rel_rank_dense": ret_by.get(q, {}).get("first_rel_rank_dense"),
                        "first_rel_rank_hybrid": ret_by.get(q, {}).get("first_rel_rank_hybrid_rerank"),
                        "task_success": r["task_success"]})
    write_csv(os.path.join(out, "execution_log.csv"), log)

    # ------------------------------------------------------------- 5. statistics
    metrics = {"task_success": qids, "ndcg10": answerable, "faithfulness": qids, "citation_validity": qids}
    ci = {name: {m: bootstrap_ci(col(by[name], m, sub)) for m, sub in metrics.items()} for name in by}
    tests = {m: paired(col(A, m, sub), col(B, m, sub)) for m, sub in metrics.items()}
    tests_k = {}
    for k in ks:
        tests_k[f"A_k{k}"] = paired(col(by[f"A_k{k}"], "task_success", qids), col(B, "task_success", qids))
    per_stratum = {}
    for s in STRATA:
        sub = [q for q in qids if strata_of[q] == s]
        if not sub:
            continue
        pa = paired(col(A, "task_success", sub), col(B, "task_success", sub))
        per_stratum[s] = {"n": len(sub), "A": pa["mean_A"], "B": pa["mean_B"], "wins_B": pa["wins_B"],
                          "losses_B": pa["losses_B"], "ties": pa["ties"]}

    def viol_rates(recs_rows, field):
        n = len(recs_rows)
        rates = {c: sum(c in r[field].split(";") for r in recs_rows) / n for c in ["C1", "C2", "C3", "C4", "C5", "C6"]}
        rates["any"] = sum(bool(r[field]) for r in recs_rows) / n
        return rates
    a_rows = [A[q] for q in qids]; b_rows = [B[q] for q in qids]
    csp = {"A": viol_rates(a_rows, "initial_violations"), "B_initial": viol_rates(b_rows, "initial_violations"),
           "B_final": viol_rates(b_rows, "final_violations")}
    b_recs = {r["qid"]: r for r in recs_b}
    needed_repair = [q for q in qids if not b_recs[q]["initial_validation"]["valid"]]
    fixed = [q for q in needed_repair if b_recs[q]["repairs"] > 0 and not b_recs[q].get("abstained_by_csp")]
    csp_summary = {"B_needed_repair": len(needed_repair), "B_fixed_within_budget": len(fixed),
                   "B_abstained_after_budget": sum(1 for q in qids if b_recs[q].get("abstained_by_csp")),
                   "B_repair_attempts_total": sum(b_recs[q]["repairs"] for q in qids),
                   "A_json_valid_rate": float(np.mean([A[q]["json_valid"] for q in qids])),
                   "A_hallucinated_citations": int(sum(A[q]["hallucinated_citations"] for q in qids)),
                   "B_hallucinated_citations_initial": sum(
                       1 for q in qids for v in b_recs[q]["initial_validation"]["violations"] if v["constraint"] == "C2"),
                   "B_hallucinated_citations_final": int(sum(B[q]["hallucinated_citations"] for q in qids))}

    rc = {}
    for name in ("A_matched", "B"):
        d = by[name]
        rc[name] = risk_coverage([1 - d[q]["abstained"] for q in qids], [d[q]["grounding"] for q in qids],
                                 [d[q]["task_success"] for q in qids])
    neg_abst = {name: float(np.mean([by[name][q]["abstained"] for q in negatives])) if negatives else float("nan")
                for name in ("A_matched", "B")}
    false_answer_neg = {name: 1 - v for name, v in neg_abst.items()}

    cost = {}
    for name in ("A_matched", "B"):
        d = [by[name][q] for q in qids]
        cost[name] = {"steps_p50": percentile([r["n_steps"] for r in d], 50),
                      "steps_p95": percentile([r["n_steps"] for r in d], 95),
                      "steps_max": float(max(r["n_steps"] for r in d)),
                      "llm_calls_mean": float(np.mean([r["llm_calls"] for r in d])),
                      "prompt_tokens_mean": float(np.mean([r["prompt_tokens"] for r in d])),
                      "output_tokens_mean": float(np.mean([r["output_tokens"] for r in d])),
                      "latency_p50": percentile([r["latency_s"] for r in d], 50),
                      "latency_p95": percentile([r["latency_s"] for r in d], 95),
                      "context_docs_mean": float(np.mean([r["n_context_docs"] for r in d]))}
    depth_limit_hits = sum(1 for r in recs_b if r.get("finish_reason") == "depth_limit")

    ret_ci = {name: bootstrap_ci([r[f"ndcg10_{m}"] for r in ret_rows]) for name, m in
              [("BM25", "bm25"), ("Dense", "dense"), ("Hybrid RRF", "hybrid_rrf"), ("+ Rerank", "hybrid_rerank")]}
    ret_ci["B (agent)"] = ci["B"]["ndcg10"]
    sweep = [dict(k=k, **ci[f"A_k{k}"]["task_success"]) for k in ks]
    matched = dict(mean_k=float(np.mean([A[q]["k"] for q in qids])), **ci["A_matched"]["task_success"])

    # worst-case failures of System B: wrong answers, worst first (lost to A, then lowest grounding)
    fails = [q for q in qids if B[q]["task_success"] == 0]
    fails.sort(key=lambda q: (-(A[q]["task_success"] - B[q]["task_success"]), B[q]["grounding"], q))
    worst = [{"qid": q, "stratum": strata_of[q], "query": next(x["text"] for x in queries if x["qid"] == q),
              "A_success": A[q]["task_success"], "B": b_recs[q]} for q in fails[:3]]
    write_jsonl(os.path.join(out, "worst_failures.jsonl"), worst)

    # ------------------------------------------------------------- 6. figures
    fig_dir = os.path.join(out, "figures")
    figures.main_metrics(ci["A_matched"], ci["B"], fig_dir)
    figures.k_sweep(sweep, ci["B"]["task_success"], matched, fig_dir)
    figures.risk_coverage(rc["A_matched"], rc["B"], fig_dir)
    figures.csp_repair(csp, fig_dir)
    figures.strata(per_stratum, fig_dir)
    figures.retrieval(ret_ci, fig_dir)

    summary = {"mock": args.mock, "model": getattr(llm, "model", None), "corpus": cs,
               "dense_backend": retriever.dense_backend, "rerank_backend": retriever.rerank_backend,
               "n_queries": len(qids), "n_answerable": len(answerable), "n_negative": len(negatives),
               "ci": ci, "paired_tests_B_vs_A_matched": tests, "paired_tests_B_vs_A_fixed_k": tests_k,
               "per_stratum": per_stratum, "csp_rates": csp, "csp_summary": csp_summary,
               "risk_coverage": rc, "negatives_abstention_rate": neg_abst, "negatives_false_answer_rate": false_answer_neg,
               "cost": cost, "b_depth_limit_hits": depth_limit_hits, "retrieval_ci": ret_ci,
               "k_sweep": sweep, "matched": matched, "worst_failures": [w["qid"] for w in worst],
               "llm_api_calls": getattr(llm, "calls", None), "model_switches": getattr(llm, "model_switches", []), "runtime_s": round(time.time() - t_start, 1)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2, default=str)

    # ------------------------------------------------------------- 7. tables
    L = []
    L.append(f"# Results ({'MOCK - not real' if args.mock else 'model ' + str(summary['model'])})\n")
    L.append(f"Corpus: {cs['documents']} docs, {cs['words']:,} words. Queries: {len(qids)} "
             f"({len(answerable)} answerable, {len(negatives)} negative). Bootstrap: 10,000 query-level resamples.\n")
    L.append("## Table 1. System A (budget-matched) vs System B, paired on the same queries\n")
    L.append("| Metric | n | A mean [95% CI] | B mean [95% CI] | B - A [95% CI] | d_z | Test | p | W/L/T (B) | n needed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for m, label in [("task_success", "Task success"), ("ndcg10", "NDCG@10 (answerable)"),
                     ("faithfulness", "Faithfulness"), ("citation_validity", "Citation validity")]:
        a, b, t = ci["A_matched"][m], ci["B"][m], tests[m]
        L.append(f"| {label} | {t['n']} | {fmt(a['mean'])} [{fmt(a['lo'])}, {fmt(a['hi'])}] | {fmt(b['mean'])} "
                 f"[{fmt(b['lo'])}, {fmt(b['hi'])}] | {fmt(t['diff'])} [{fmt(t['diff_lo'])}, {fmt(t['diff_hi'])}] | "
                 f"{fmt(t['cohens_dz'], 2)} | {t['primary_test']} | {fmt(t['primary_p'])} (t-test {fmt(t['t_p'])}) | "
                 f"{t['wins_B']}/{t['losses_B']}/{t['ties']} | {fmt(t['required_n'], 0)} |")
    L.append("\n## Table 2. Task success: System A fixed-k sweep vs System B\n")
    L.append("| System | Task success [95% CI] | B - A [95% CI] | p (Wilcoxon) | W/L/T (B) |")
    L.append("|---|---|---|---|---|")
    L.append(f"| A budget-matched (mean k = {matched['mean_k']:.1f}) | {fmt(matched['mean'])} [{fmt(matched['lo'])}, "
             f"{fmt(matched['hi'])}] | {fmt(tests['task_success']['diff'])} [{fmt(tests['task_success']['diff_lo'])}, "
             f"{fmt(tests['task_success']['diff_hi'])}] | {fmt(tests['task_success']['wilcoxon_p'])} | "
             f"{tests['task_success']['wins_B']}/{tests['task_success']['losses_B']}/{tests['task_success']['ties']} |")
    for k in ks:
        c, t = ci[f"A_k{k}"]["task_success"], tests_k[f"A_k{k}"]
        L.append(f"| A k = {k} | {fmt(c['mean'])} [{fmt(c['lo'])}, {fmt(c['hi'])}] | {fmt(t['diff'])} "
                 f"[{fmt(t['diff_lo'])}, {fmt(t['diff_hi'])}] | {fmt(t['wilcoxon_p'])} | {t['wins_B']}/{t['losses_B']}/{t['ties']} |")
    b = ci["B"]["task_success"]
    L.append(f"| B ReAct + CSP | {fmt(b['mean'])} [{fmt(b['lo'])}, {fmt(b['hi'])}] | - | - | - |")
    L.append("\n## Table 3. Task success by stratum (A budget-matched vs B)\n")
    L.append("| Stratum | n | A | B | W/L/T (B) |")
    L.append("|---|---|---|---|---|")
    for s, v in per_stratum.items():
        L.append(f"| {s} | {v['n']} | {fmt(v['A'], 2)} | {fmt(v['B'], 2)} | {v['wins_B']}/{v['losses_B']}/{v['ties']} |")
    L.append("\n## Table 4. CSP validation: share of queries violating each constraint\n")
    L.append("| | C1 | C2 | C3 | C4 | C5 | C6 | any |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, lab in [("A", "A (no repair loop)"), ("B_initial", "B before repair"), ("B_final", "B after repair")]:
        L.append(f"| {lab} | " + " | ".join(fmt(csp[name][c], 2) for c in ["C1", "C2", "C3", "C4", "C5", "C6", "any"]) + " |")
    L.append(f"\nB needed repair on {csp_summary['B_needed_repair']} queries; fixed within budget (k<=3) on "
             f"{csp_summary['B_fixed_within_budget']}; abstained after the budget on {csp_summary['B_abstained_after_budget']}. "
             f"A produced valid JSON on {fmt(csp_summary['A_json_valid_rate'], 2)} of queries and "
             f"{csp_summary['A_hallucinated_citations']} hallucinated citations; B: "
             f"{csp_summary['B_hallucinated_citations_initial']} before repair, {csp_summary['B_hallucinated_citations_final']} after.")
    L.append(f"\nNegative queries: abstention rate A = {fmt(neg_abst['A_matched'], 2)}, B = {fmt(neg_abst['B'], 2)}.")
    L.append("\n## Table 5. Cost and latency per query\n")
    L.append("| System | steps p50 | steps p95 | LLM calls | prompt tokens | output tokens | latency p50 (s) | latency p95 (s) | docs in context |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name in ("A_matched", "B"):
        c = cost[name]
        L.append(f"| {name} | {fmt(c['steps_p50'], 1)} | {fmt(c['steps_p95'], 1)} | {fmt(c['llm_calls_mean'], 1)} | "
                 f"{fmt(c['prompt_tokens_mean'], 0)} | {fmt(c['output_tokens_mean'], 0)} | {fmt(c['latency_p50'], 2)} | "
                 f"{fmt(c['latency_p95'], 2)} | {fmt(c['context_docs_mean'], 1)} |")
    L.append(f"\nSystem B hit the depth limit (d = 5) on {depth_limit_hits} queries.")
    L.append("\n## Table 6. Retrieval only (answerable queries, NDCG@10)\n")
    L.append("| Retriever | NDCG@10 [95% CI] |")
    L.append("|---|---|")
    for n, c in ret_ci.items():
        L.append(f"| {n} | {fmt(c['mean'])} [{fmt(c['lo'])}, {fmt(c['hi'])}] |")
    L.append("\n## Table 7. Risk-coverage (confidence = C6 grounding score)\n")
    L.append("| tau | A coverage | A risk | B coverage | B risk |")
    L.append("|---|---|---|---|---|")
    for ra, rb in zip(rc["A_matched"], rc["B"]):
        if ra["tau"] in (0.0, 0.5, 0.75, 0.9, 1.0):
            L.append(f"| {ra['tau']} | {fmt(ra['coverage'], 2)} | {fmt(ra['risk'], 2)} | {fmt(rb['coverage'], 2)} | {fmt(rb['risk'], 2)} |")
    L.append(f"\nWorst System B failures: {', '.join(summary['worst_failures'])} (full traces in worst_failures.jsonl).")
    open(os.path.join(out, "tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[done] {time.time() - t_start:.0f}s. API calls: {getattr(llm, 'calls', 'n/a')}. Results in {out}/")


if __name__ == "__main__":
    main()
