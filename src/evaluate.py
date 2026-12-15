"""Per-query scoring: NDCG@10, task success, citation validity, faithfulness, abstention, CSP rates."""
from __future__ import annotations

import csv
import json
import math
import re
from typing import Dict, List

from corpus import Corpus, normalize_code
from csp import looks_abstained


def load_queries(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [{"qid": r["query_id"], "stratum": r["stratum"], "text": r["query_text"]} for r in rows]


def load_qrels(path: str) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(r["query_id"], {})[r["doc_id"]] = int(r["relevance_grade"])
    return qrels


def load_keys(path: str) -> Dict[str, dict]:
    return {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}


def ndcg_at_k(ranked: List[str], rels: Dict[str, int], k: int = 10) -> float:
    """Exponential gain (2^rel - 1), log2 discount. Unjudged documents count as 0. NaN if no relevant doc."""
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else float("nan")


def first_relevant_rank(ranked: List[str], rels: Dict[str, int], min_grade: int = 2) -> float:
    for i, d in enumerate(ranked, start=1):
        if rels.get(d, 0) >= min_grade:
            return i
    return float("nan")


def task_success(output: dict, key: dict) -> int:
    if not isinstance(output, dict):
        return 0
    abstained = looks_abstained(output)
    if key.get("abstain"):
        return int(abstained)
    if abstained:
        return 0
    blob = f"{output.get('answer', '')} {' '.join(map(str, output.get('cited_courses') or []))}"
    has = lambda n: re.search(rf"(?<!\d){re.escape(n)}L?(?!\d)", blob) is not None
    if not all(has(n) for n in key.get("must", [])):
        return 0
    if key.get("any_of") and not any(has(n) for n in key["any_of"]):
        return 0
    if not all(re.search(rx, blob) for rx in key.get("must_regex", [])):
        return 0
    return 1


def score_record(rec: dict, key: dict, rels: Dict[str, int], corpus: Corpus) -> dict:
    out = rec.get("output") or {}
    cited = out.get("cited_courses") if isinstance(out.get("cited_courses"), list) else []
    observed = set(rec.get("context_docs") or [])
    valid = 0
    for c in cited:
        k = normalize_code(str(c))
        if k and corpus.exists(k) and any(l.doc_id in observed for l in corpus.listings(k)):
            valid += 1
    abstained = looks_abstained(out)
    iv, fv = rec["initial_validation"], rec["final_validation"]
    return {
        "qid": rec["qid"], "system": rec["system"],
        "task_success": task_success(out, key),
        "abstained": int(abstained),
        "ndcg10": ndcg_at_k(rec.get("retrieved") or [], rels, 10),
        "first_rel_rank": first_relevant_rank(rec.get("retrieved") or [], rels),
        "n_cited": len(cited),
        "citation_validity": (valid / len(cited)) if cited else float("nan"),
        "hallucinated_citations": len(cited) - valid,
        "faithfulness": 1.0 if abstained else float(fv["grounding"]),
        "grounding": float(fv["grounding"]),
        "json_valid": int(bool(rec.get("json_valid"))),
        "initial_valid": int(iv["valid"]), "final_valid": int(fv["valid"]),
        "initial_violations": ";".join(sorted({v["constraint"] for v in iv["violations"]})),
        "final_violations": ";".join(sorted({v["constraint"] for v in fv["violations"]})),
        "repairs": rec.get("repairs", 0), "n_steps": rec.get("n_steps", 0),
        "n_context_docs": len(rec.get("context_docs") or []),
        "llm_calls": rec.get("llm_calls", 0), "prompt_tokens": rec.get("prompt_tokens", 0),
        "output_tokens": rec.get("output_tokens", 0), "latency_s": rec.get("latency_s", 0.0),
        "confidence_reported": out.get("confidence"),
    }
