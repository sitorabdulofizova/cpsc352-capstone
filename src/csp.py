"""The output schema as a Constraint Satisfaction Problem, plus the C6 claim checker.

Variables X : answer, cited_courses, can_waive, instructor_permission, credit_units, confidence, status
Domains   D : str; subset of catalog course codes; bool; bool; null | value | "lo - hi" range;
              [0, 1]; {"answered", "abstained"}
Constraints :
  C1 every key present with the right type/domain; answered -> non-empty answer;
     abstained -> cited_courses empty
  C2 every cited course exists in the catalog AND was retrieved/observed for this query
  C3 can_waive = true -> a cited, observed entry states an explicit chair-approval policy (guide rule)
  C4 instructor_permission = true -> a cited entry has a "permission of instructor" clause
  C5 credit_units is null, or a value/range stated by a cited entry, always within [0.25, 2.0]
  C6 every checkable factual claim (course mentions, credit values, prerequisite links) is supported
     by observed catalog text or tool results  -> grounding score g in [0, 1]
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from corpus import Corpus, find_course_refs, normalize_code

SCHEMA_TEXT = """{"answer": "...", "cited_courses": ["BIOL 308"], "can_waive": false, "instructor_permission": false, "credit_units": null, "confidence": 0.8, "status": "answered"}
Field rules:
- answer: plain-English answer; name courses with their code, e.g. "BIOL 308 Microbiology".
- cited_courses: course codes you relied on; only courses that appear in the catalog text you were given.
- can_waive: true ONLY if the catalog text states an explicit department-chair approval policy.
- instructor_permission: true if your answer relies on a "permission of instructor" clause.
- credit_units: null, or a number (e.g. 1.25) or "lo - hi" range exactly as stated by a cited entry.
- confidence: number from 0 to 1.
- status: "answered", or "abstained" (with an empty cited_courses list) when the catalog does not contain the answer."""

KEYS = ["answer", "cited_courses", "can_waive", "instructor_permission", "credit_units", "confidence", "status"]
ABSTAIN_RE = re.compile(r"(not (?:found|available|listed|included|contained|in the (?:provided |given )?"
                        r"(?:catalog|context|documents|bulletin))|no information|cannot (?:find|answer|determine)|"
                        r"does not (?:include|contain|list|mention|cover|provide|specify|state)|doesn't (?:include|contain|list|mention|cover|provide|specify|state)|"
                        r"(?:is|are) not provided|not (?:directly )?listed in|"
                        r"unable to (?:find|answer|determine)|no (?:course|courses|entry|entries) (?:in|for|about))",
                        re.IGNORECASE)
CREDIT_CLAIM_RE = re.compile(r"(\d+(?:\.\d+)?)(?:\s*(?:-|to|–)\s*(\d+(?:\.\d+)?))?\s*(?:course\s+)?credits?\b",
                             re.IGNORECASE)


@dataclass
class Validation:
    violations: List[Dict[str, str]] = field(default_factory=list)
    grounding: float = 1.0
    claims_total: int = 0
    claims_supported: int = 0
    unsupported_claims: List[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.violations

    def constraint_ids(self) -> List[str]:
        return sorted({v["constraint"] for v in self.violations})

    def to_dict(self) -> dict:
        return {"valid": self.valid, "violations": self.violations, "grounding": round(self.grounding, 4),
                "claims_total": self.claims_total, "claims_supported": self.claims_supported,
                "unsupported_claims": self.unsupported_claims}


def parse_json_lenient(text: str) -> Optional[dict]:
    """Return the first complete JSON object in text (code fences and trailing chatter allowed), else None."""
    if text is None:
        return None
    t = re.sub(r"```(?:json)?", "", text.strip())
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", t):
        try:
            obj, _ = dec.raw_decode(t[m.start():])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def looks_abstained(output: dict) -> bool:
    if output.get("status") == "abstained":
        return True
    return not output.get("cited_courses") and bool(ABSTAIN_RE.search(str(output.get("answer", ""))))


class Context:
    """What one system observed for one query: doc ids and raw observation text."""

    def __init__(self, corpus: Corpus, doc_ids: List[str], extra_text: str = ""):
        self.corpus = corpus
        self.doc_ids: List[str] = list(dict.fromkeys(doc_ids))
        self.doc_set: Set[str] = set(self.doc_ids)
        texts = [corpus.by_id[d]["text"] for d in self.doc_ids if d in corpus.by_id]
        self.text = " ".join(texts) + " " + (extra_text or "")
        self.text_lower = self.text.lower()
        self.mentioned = set(find_course_refs(self.text))
        self.observed_courses: Set[str] = set()
        for d in self.doc_ids:
            self.observed_courses.update(corpus.doc_courses.get(d, []))

    def course_observed(self, key: str) -> bool:
        if key in self.observed_courses:
            return True
        return any(l.doc_id in self.doc_set for l in self.corpus.listings(key))


def _credit_ok(value: Any, cited: List[str], corpus: Corpus) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        return "credit_units must be null, a number or a 'lo - hi' range"
    if isinstance(value, (int, float)):
        lo = hi = float(value)
    else:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:-|–|to)?\s*(\d+(?:\.\d+)?)?\s*", str(value))
        if not m:
            return f"credit_units '{value}' is not a number or 'lo - hi' range"
        lo = float(m.group(1))
        hi = float(m.group(2)) if m.group(2) else lo
    if not (0.25 <= lo <= hi <= 2.0):
        return f"credit_units {value} is outside the domain [0.25, 2.0]"
    stated = [l.credit_range for c in cited for l in corpus.listings(c) if l.credit_range]
    if not stated:
        return f"credit_units {value} is not stated by any cited course entry"
    if not any(abs(lo - s[0]) < 1e-6 and abs(hi - s[1]) < 1e-6 for s in stated) and \
       not any(abs(lo - s[0]) < 1e-6 and lo == hi for s in stated) and \
       not any(abs(hi - s[1]) < 1e-6 and lo == hi for s in stated):
        return f"credit_units {value} does not match the credits stated by the cited entries {sorted(set(stated))}"
    return None


def check_claims(answer: str, ctx: Context) -> Validation:
    """C6: deterministic claim-level grounding check (no LLM, no API tokens)."""
    v = Validation()
    corpus = ctx.corpus
    claims: List[tuple] = []
    # (1) every course mentioned in the answer must be grounded in what the system observed
    for key in find_course_refs(answer):
        ok = ctx.course_observed(key) or key in ctx.mentioned
        claims.append((f"mentions {key}", ok))
    # (2) every credit value must appear in observed text
    for m in CREDIT_CLAIM_RE.finditer(answer):
        lo, hi = m.group(1), m.group(2)
        pattern = rf"\({re.escape(lo)}\s*[-–]\s*{re.escape(hi)}\s*course credit" if hi else \
                  rf"\({re.escape(lo)}(?:\s*[-–]\s*[\d.]+)?\s*course credit|[-–]\s*{re.escape(lo)}\s*course credit"
        ok = bool(re.search(pattern, ctx.text, re.IGNORECASE))
        if not ok and lo in ("1", "1.0") and not hi:
            ok = True  # "1 course credit" is the catalog default and often unstated
        claims.append((f"credit {m.group(0)}", ok))
    # (3) prerequisite links "X requires Y": every course named AFTER the prerequisite keyword must appear in
    #     the prerequisite/corequisite text of the subject course(s) named BEFORE it (or, for chains such as
    #     "312 requires 311L, which requires 112L", of another course claimed in the same sentence)
    kw = re.compile(r"prerequisites?|requires?|required|needs?|must (?:first )?(?:take|complete)", re.IGNORECASE)
    for sent in re.split(r"(?<=[.;!?])\s+", answer):
        m = kw.search(sent)
        if not m:
            continue
        subjects = [r for r in find_course_refs(sent[:m.start()]) if corpus.exists(r)]
        if not subjects:
            continue  # e.g. "Courses that require AHIS 102: ..." - no clear subject, not checked
        claimed = [r for r in find_course_refs(sent[m.start():]) if r not in subjects]
        if not claimed:
            continue
        req_text = " ".join(f"{l.prerequisite} {l.corequisite}" for s in subjects + claimed for l in corpus.listings(s))
        req_refs = set(find_course_refs(req_text))
        for r in claimed:
            claims.append((f"prerequisite link {subjects[0]} -> {r}", r in req_refs))
    v.claims_total = len(claims)
    v.claims_supported = sum(1 for _, ok in claims if ok)
    v.unsupported_claims = [c for c, ok in claims if not ok]
    v.grounding = v.claims_supported / v.claims_total if claims else 1.0
    return v


def validate(output: Optional[dict], ctx: Context) -> Validation:
    if output is None:
        v = Validation(grounding=0.0)
        v.violations.append({"constraint": "C1", "message": "Output is not a valid JSON object."})
        return v
    corpus = ctx.corpus
    answer = str(output.get("answer", "") or "")
    v = check_claims(answer, ctx)
    # C1 -------------------------------------------------------------
    missing = [k for k in KEYS if k not in output]
    if missing:
        v.violations.append({"constraint": "C1", "message": f"Missing keys: {missing}."})
    if not isinstance(output.get("cited_courses", []), list):
        v.violations.append({"constraint": "C1", "message": "cited_courses must be a list of course codes."})
    for b in ("can_waive", "instructor_permission"):
        if b in output and not isinstance(output[b], bool):
            v.violations.append({"constraint": "C1", "message": f"{b} must be true or false."})
    conf = output.get("confidence")
    if "confidence" in output and not (isinstance(conf, (int, float)) and not isinstance(conf, bool) and 0 <= conf <= 1):
        v.violations.append({"constraint": "C1", "message": "confidence must be a number in [0, 1]."})
    status = output.get("status")
    if status not in ("answered", "abstained"):
        v.violations.append({"constraint": "C1", "message": "status must be 'answered' or 'abstained'."})
    cited_raw = output.get("cited_courses") if isinstance(output.get("cited_courses"), list) else []
    if status == "answered" and not answer.strip():
        v.violations.append({"constraint": "C1", "message": "status is 'answered' but answer is empty."})
    if status == "abstained" and cited_raw:
        v.violations.append({"constraint": "C1", "message": "an abstained answer must have no cited_courses."})
    # C2 -------------------------------------------------------------
    cited: List[str] = []
    for c in cited_raw:
        key = normalize_code(str(c))
        if not key or not corpus.exists(key):
            v.violations.append({"constraint": "C2", "message": f"Cited course '{c}' does not exist in the catalog."})
            continue
        if not ctx.course_observed(key):
            v.violations.append({"constraint": "C2", "message": f"Cited course '{c}' was not in the retrieved/observed context."})
            continue
        cited.append(key)
    # C3 -------------------------------------------------------------
    if output.get("can_waive") is True:
        ok = any(l.chair_approval and l.doc_id in ctx.doc_set for c in cited for l in corpus.listings(c))
        if not ok:
            v.violations.append({"constraint": "C3", "message": "can_waive is true but no cited, observed entry states "
                                                               "an explicit department-chair approval policy."})
    # C4 -------------------------------------------------------------
    if output.get("instructor_permission") is True:
        if not any(l.permission_of_instructor for c in cited for l in corpus.listings(c)):
            v.violations.append({"constraint": "C4", "message": "instructor_permission is true but no cited entry has a "
                                                               "'permission of instructor' clause."})
    # C5 -------------------------------------------------------------
    err = _credit_ok(output.get("credit_units"), cited, corpus)
    if err:
        v.violations.append({"constraint": "C5", "message": err})
    # C6 -------------------------------------------------------------
    if status == "answered" and v.unsupported_claims:
        v.violations.append({"constraint": "C6", "message": "Unsupported claims (not found in observed catalog text "
                                                           f"or tool results): {v.unsupported_claims}."})
    return v


def coerce_free_text(text: str) -> dict:
    """System A fallback when its output is not JSON: keep the raw text as the answer."""
    cited = [k for k in find_course_refs(text or "")]
    out = {"answer": text or "", "cited_courses": cited, "can_waive": False, "instructor_permission": False,
           "credit_units": None, "confidence": None, "status": "answered"}
    if not cited and ABSTAIN_RE.search(text or ""):
        out["status"] = "abstained"
    return out
