"""Corpus loading, cleaning and the parsed course index.

The bundled Trinity corpus has a few PDF-extraction problems that matter for an
advising agent (found while auditing the corpus for Milestone 1):
  * some doc_ids contain a newline  -> whitespace is removed from ids
  * "Prerequi-\\nsite" style hyphenation -> hyphenated line breaks are rejoined
  * some documents hold two course entries (e.g. a lecture and its lab)
    -> the course index splits every document on course headers
  * the catalog writes "Biology 182L" while students write "BIOL 182"
    -> normalize_code() maps both to the key "BIOL 182"
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Department names as they appear in the "Department:" line -> registrar code
DEPT_CODES = {
    "AMERICAN STUDIES": "AMST",
    "ANTHROPOLOGY": "ANTH",
    "ART HISTORY": "AHIS",
    "BIOLOGY": "BIOL",
    "CHEMISTRY": "CHEM",
    "CLASSICAL STUDIES": "CLCV",
    "THE CITIES PROGRAM": "CITY",
    "TRINITY GENERAL CURRICULUM": "GENC",
}

# Names used inside prerequisite text or by students -> code.
# Courses from departments outside the corpus (MATH, PHYS, NESC, ...) can still be
# *mentioned* in a prerequisite, so they are recognised but never "exist" in the index.
NAME_TO_CODE = {
    "american studies": "AMST", "amst": "AMST",
    "anthropology": "ANTH", "anth": "ANTH",
    "art history": "AHIS", "ahis": "AHIS",
    "biology": "BIOL", "biol": "BIOL",
    "chemistry": "CHEM", "chem": "CHEM",
    "classical studies": "CLCV", "classics": "CLCV", "clcv": "CLCV",
    "cities": "CITY",
    "mathematics": "MATH", "math": "MATH",
    "physics": "PHYS", "phys": "PHYS",
    "neuroscience": "NESC", "nesc": "NESC",
    "computer science": "CPSC", "cpsc": "CPSC",
    "economics": "ECON", "econ": "ECON",
    "engineering": "ENGR", "engr": "ENGR",
    "greek": "GREK", "latin": "LATN",
    "environmental science": "ENVS", "envs": "ENVS",
    "history": "HIST", "hist": "HIST",
}
# longest names first so "art history" wins over "history"
_NAMES_ALT = "|".join(sorted((re.escape(n) for n in NAME_TO_CODE), key=len, reverse=True))
COURSE_REF_RE = re.compile(rf"\b({_NAMES_ALT})\s*(\d{{3}}[A-Z]?)\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b(\d{3})([A-Z]?)\b")
HEADER_RE = re.compile(r"(?:^|\n)\s*(\[?)(\d{3}[A-Z]?)(?:-\d+)?\.\s*([^\n—]{2,140}?)\]?\s*—")
CREDIT_RE = re.compile(r"\((\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*course credits?\)", re.IGNORECASE)
TAG_RE = re.compile(r"\((HUM|NAT|ART|SOC|NUM|WEB|GLB\d)\)")
PERMISSION_RE = re.compile(r"permission of (?:the )?instructor", re.IGNORECASE)
CHAIR_RE = re.compile(r"\bchair\b", re.IGNORECASE)


def clean_doc_id(doc_id: str) -> str:
    return re.sub(r"\s+", "", doc_id)


def rejoin_hyphens(text: str) -> str:
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def course_key(code: str, number: str) -> str:
    """'BIOL', '182L' -> 'BIOL 182' (lab suffix dropped so 182 and 182L match)."""
    return f"{code} {re.sub(r'[A-Z]$', '', number.upper())}"


def normalize_code(text: str, default_dept: Optional[str] = None) -> Optional[str]:
    """Map 'BIOL 308', 'Biology 308L', 'biol308' or (with default_dept) '308' to 'BIOL 308'."""
    if not text:
        return None
    t = text.strip()
    m = COURSE_REF_RE.search(t) or re.search(rf"\b({_NAMES_ALT})(\d{{3}}[A-Z]?)\b", t, re.IGNORECASE)
    if m:
        return course_key(NAME_TO_CODE[m.group(1).lower()], m.group(2))
    m = NUMBER_RE.search(t)
    if m and default_dept:
        return course_key(default_dept, m.group(1))
    return None


def find_course_refs(text: str) -> List[str]:
    """All course mentions in free text, in order, as keys. Handles 'Biology 182, 183L'."""
    refs: List[str] = []
    current = None
    pos = 0
    tokens = re.finditer(rf"\b({_NAMES_ALT})\b|\b(\d{{3}})[A-Z]?\b", text, re.IGNORECASE)
    for tok in tokens:
        if tok.group(1):
            current = NAME_TO_CODE[tok.group(1).lower()]
            pos = tok.end()
        elif current is not None:
            # a bare number only inherits the department if it follows closely
            gap = text[pos:tok.start()]
            if len(gap) <= 30 and not re.search(r"[.;:]", gap):
                refs.append(course_key(current, tok.group(2)))
                pos = tok.end()
    out, seen = [], set()
    for r in refs:
        if r not in seen:
            out.append(r)
            seen.add(r)
    return out


def parse_requirements(text: str, default_dept: Optional[str]) -> List[List[str]]:
    """Prerequisite text -> conjunctive normal form: [[alt, alt], [alt], ...].

    'C- or better in Biology 182L, Biology 183L, and Chemistry 111L or Permission of Instructor'
      -> [['BIOL 182'], ['BIOL 183'], ['CHEM 111']]   (permission is tracked separately)
    """
    if not text:
        return []
    t = PERMISSION_RE.sub("", text)
    t = re.sub(r"\ba?\s*C-?\s*or better in\b", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\bor\s*$", "", t.strip())
    chunks = re.split(r",\s*and\s+|,\s+|\s+and\s+", t)
    current = default_dept
    cnf: List[List[str]] = []
    for chunk in chunks:
        alts = []
        for alt in re.split(r"\s+or\s+", chunk):
            name = re.search(rf"\b({_NAMES_ALT})\b", alt, re.IGNORECASE)
            if name:
                current = NAME_TO_CODE[name.group(1).lower()]
            num = NUMBER_RE.search(alt)
            if num and current:
                alts.append(course_key(current, num.group(1)))
        if alts:
            cnf.append(alts)
    return cnf


@dataclass
class CourseListing:
    key: str                 # 'BIOL 308'
    number: str              # '308' or '211L'
    title: str
    doc_id: str
    department: str
    text: str                # this entry's own text (collapsed)
    bracketed: bool          # [..] in the Bulletin
    prerequisite: str = ""
    corequisite: str = ""
    requirements: List[List[str]] = field(default_factory=list)
    permission_of_instructor: bool = False
    chair_approval: bool = False
    credit: Optional[str] = None          # '1.25' or '1 - 1.25'
    credit_range: Optional[tuple] = None  # (low, high)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "course": self.key, "listing": f"{self.key.split()[0]} {self.number}", "title": self.title,
            "doc_id": self.doc_id, "not_offered_this_year": self.bracketed,
            "prerequisite": self.prerequisite or None, "corequisite": self.corequisite or None,
            "permission_of_instructor_allowed": self.permission_of_instructor,
            "credit": self.credit, "distribution_tags": self.tags,
        }


class Corpus:
    def __init__(self, path: str):
        raw = json.load(open(path, encoding="utf-8"))
        self.docs: List[dict] = []
        for d in raw:
            text = rejoin_hyphens(d["text"])
            self.docs.append({
                "doc_id": clean_doc_id(d["doc_id"]),
                "title": collapse(rejoin_hyphens(d["title"])),
                "text": collapse(text),
                "_raw": text,
            })
        self.by_id: Dict[str, dict] = {d["doc_id"]: d for d in self.docs}
        self.courses: Dict[str, List[CourseListing]] = {}
        self.doc_courses: Dict[str, List[str]] = {}
        for d in self.docs:
            self._index_doc(d)

    # -- parsing ---------------------------------------------------------
    def _index_doc(self, d: dict) -> None:
        raw = d["_raw"]
        first = raw.split("\n", 1)[0]
        dept_name = first.replace("Department:", "").strip().upper()
        dept = DEPT_CODES.get(dept_name)
        headers = list(HEADER_RE.finditer(raw))
        keys = []
        for i, h in enumerate(headers):
            seg = raw[h.start(): headers[i + 1].start() if i + 1 < len(headers) else len(raw)]
            seg_c = collapse(seg)
            number = h.group(2)
            if not dept:
                continue
            key = course_key(dept, number)
            prereq, coreq = "", ""
            m = re.search(r"Prerequisites?:\s*(.+?)(?=\(\d|\((?:HUM|NAT|ART|SOC|NUM|WEB|GLB|Enrollment)|–|$)", seg_c)
            if m:
                prereq = m.group(1).strip()
                if "Corequisite" in prereq:
                    prereq, coreq = prereq.split("Corequisite", 1)
                    coreq = coreq.lstrip(": ").strip().rstrip(".,")
                prereq = prereq.strip().rstrip(".,")
            if not coreq:
                c = re.search(r"Corequisites?:\s*(.+?)(?=\(\d|\((?:HUM|NAT|ART|SOC|NUM|WEB|GLB|Enrollment)|–|$)", seg_c)
                if c:
                    coreq = c.group(1).strip().rstrip(".,")
            cm = CREDIT_RE.search(seg_c)
            credit, crange = None, None
            if cm:
                lo = float(cm.group(1))
                hi = float(cm.group(2)) if cm.group(2) else lo
                credit = f"{cm.group(1)} - {cm.group(2)}" if cm.group(2) else cm.group(1)
                crange = (lo, hi)
            listing = CourseListing(
                key=key, number=number, title=collapse(h.group(3)).strip("[] "), doc_id=d["doc_id"],
                department=dept_name, text=seg_c, bracketed=bool(h.group(1)),
                prerequisite=prereq, corequisite=coreq,
                requirements=parse_requirements(prereq, dept),
                permission_of_instructor=bool(PERMISSION_RE.search(prereq) or PERMISSION_RE.search(seg_c)),
                chair_approval=bool(CHAIR_RE.search(seg_c) and re.search(r"approv", seg_c, re.I)),
                credit=credit, credit_range=crange, tags=sorted(set(TAG_RE.findall(seg_c))),
            )
            self.courses.setdefault(key, []).append(listing)
            keys.append(key)
        self.doc_courses[d["doc_id"]] = list(dict.fromkeys(keys))

    # -- helpers ---------------------------------------------------------
    def stats(self) -> dict:
        words = sum(len(d["text"].split()) for d in self.docs)
        return {"documents": len(self.docs), "words": words,
                "course_listings": sum(len(v) for v in self.courses.values()),
                "distinct_courses": len(self.courses)}

    def listings(self, key: Optional[str]) -> List[CourseListing]:
        return self.courses.get(key, []) if key else []

    def exists(self, key: Optional[str]) -> bool:
        return bool(key) and key in self.courses

    def doc_label(self, doc_id: str) -> str:
        keys = self.doc_courses.get(doc_id) or []
        return ", ".join(keys) if keys else doc_id


def satisfied(requirements: List[List[str]], completed: set) -> bool:
    """True if every conjunct has at least one alternative in `completed`."""
    return all(any(alt in completed for alt in conj) for conj in requirements)
