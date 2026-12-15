"""Domain tools for the ReAct agent (System B).

tool_search_catalog searches; the other three *compute* over the parsed course
index, which is where the agent can have a real capability advantage over
retrieval alone (guide section 2a, "A note on tool choice").
Every tool returns {"ok", "result", "doc_ids"}; doc_ids record what the agent saw.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from corpus import Corpus, normalize_code, satisfied
from retrieval import HybridRetriever

TOOL_SPECS = """\
search_catalog(query: str)
    Hybrid search (BM25 + dense + rerank) over the Trinity course catalog. Returns the top 5 entries.
check_prerequisite(course_code: str)
    Exact prerequisite, corequisite and "permission of instructor" text from EVERY catalog listing of a
    course, e.g. "BIOL 308" or "Chemistry 311". Flags listings that disagree.
check_distribution(course_code: str)
    Distribution tags (HUM, NAT, ART, SOC, GLB1-5, WEB) and the credit value of every listing.
filter_courses(department: str, credit: float = null, completed: list[str] = null,
               requires: str = null, level: int = null)
    COMPUTES over the whole catalog: courses in a department (e.g. "BIOL") that match ALL given filters.
    credit = exact credit value (e.g. 1.25); completed = courses already passed -> keep only courses whose
    listed prerequisites are satisfied by them; requires = keep only courses whose prerequisite mentions this
    course (e.g. "AHIS 102"); level = 100/200/300/400 band.
finish
    args = the final answer object itself (keys answer, cited_courses, can_waive, instructor_permission,
    credit_units, confidence, status; schema below). Use this as soon as you can answer."""


class Tools:
    def __init__(self, corpus: Corpus, retriever: HybridRetriever):
        self.corpus = corpus
        self.retriever = retriever

    def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        fn = {"search_catalog": self.search_catalog, "check_prerequisite": self.check_prerequisite,
              "check_distribution": self.check_distribution, "filter_courses": self.filter_courses}.get(name)
        if fn is None:
            return {"ok": False, "result": f"Unknown tool '{name}'. Valid tools: search_catalog, "
                                           f"check_prerequisite, check_distribution, filter_courses, finish.",
                    "doc_ids": []}
        try:
            return fn(**(args or {}))
        except TypeError as e:
            return {"ok": False, "result": f"Bad arguments for {name}: {e}", "doc_ids": []}
        except Exception as e:  # tools must never crash the agent loop
            return {"ok": False, "result": f"{name} failed: {type(e).__name__}: {e}", "doc_ids": []}

    # ------------------------------------------------------------------
    def search_catalog(self, query: str, k: int = 5) -> Dict[str, Any]:
        ids = self.retriever.search(query, k=k)
        hits = []
        for d in ids:
            doc = self.corpus.by_id[d]
            hits.append({"doc_id": d, "courses": self.corpus.doc_label(d), "text": doc["text"][:700]})
        return {"ok": True, "result": hits, "doc_ids": ids}

    def _lookup(self, course_code: str):
        key = normalize_code(str(course_code))
        return key, self.corpus.listings(key)

    def check_prerequisite(self, course_code: str) -> Dict[str, Any]:
        key, listings = self._lookup(course_code)
        if not listings:
            return {"ok": False, "result": f"No course '{course_code}' (normalized: {key}) in this catalog.",
                    "doc_ids": []}
        rows = [{k: v for k, v in l.to_dict().items() if k != "distribution_tags"} for l in listings]
        distinct = {(l.prerequisite or "").lower() for l in listings}
        return {"ok": True, "result": {"course": key, "listings": rows,
                                       "listings_disagree": len(distinct) > 1},
                "doc_ids": list(dict.fromkeys(l.doc_id for l in listings))}

    def check_distribution(self, course_code: str) -> Dict[str, Any]:
        key, listings = self._lookup(course_code)
        if not listings:
            return {"ok": False, "result": f"No course '{course_code}' (normalized: {key}) in this catalog.",
                    "doc_ids": []}
        rows = [{"listing": f"{key.split()[0]} {l.number}", "title": l.title, "doc_id": l.doc_id,
                 "credit": l.credit, "distribution_tags": l.tags} for l in listings]
        return {"ok": True, "result": {"course": key, "listings": rows},
                "doc_ids": list(dict.fromkeys(l.doc_id for l in listings))}

    def filter_courses(self, department: str, credit: Optional[float] = None,
                       completed: Optional[List[str]] = None, requires: Optional[str] = None,
                       level: Optional[int] = None) -> Dict[str, Any]:
        dept = (normalize_code(f"{department} 100") or "").split(" ")[0] or str(department).upper()
        done = {normalize_code(c, dept) for c in (completed or [])} - {None}
        req_key = normalize_code(requires, dept) if requires else None
        matches, doc_ids = [], []
        for key, listings in sorted(self.corpus.courses.items()):
            if not key.startswith(dept + " "):
                continue
            num = int(key.split()[1])
            if level and not (int(level) <= num < int(level) + 100):
                continue
            for l in listings:
                if credit is not None and not (l.credit_range and l.credit_range[0] <= float(credit) <= l.credit_range[1]):
                    continue
                if req_key and not any(req_key in conj for conj in l.requirements):
                    continue
                if completed is not None:
                    if not l.requirements and not l.prerequisite:
                        status = "no prerequisite listed"
                    elif l.requirements and satisfied(l.requirements, done):
                        status = "prerequisites satisfied"
                    else:
                        continue
                else:
                    status = None
                row = {"listing": f"{dept} {l.number}", "title": l.title, "doc_id": l.doc_id,
                       "credit": l.credit, "prerequisite": l.prerequisite or None}
                if status:
                    row["eligibility"] = status
                matches.append(row)
                doc_ids.append(l.doc_id)
        return {"ok": True, "result": {"department": dept, "filters": {"credit": credit, "completed": sorted(done),
                                                                        "requires": req_key, "level": level},
                                       "count": len(matches), "matches": matches},
                "doc_ids": list(dict.fromkeys(doc_ids))}
