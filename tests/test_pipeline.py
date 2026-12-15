"""Offline tests (no API key, no model downloads): python -m pytest -q tests  or  python tests/test_pipeline.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from corpus import Corpus, normalize_code, parse_requirements, satisfied  # noqa: E402
from csp import Context, check_claims, validate  # noqa: E402
from evaluate import ndcg_at_k, task_success  # noqa: E402
from stats import bootstrap_ci, paired  # noqa: E402

CORPUS = Corpus(os.path.join(HERE, "..", "data", "corpus_project_a_trinity.json"))


def test_scale_floor():
    s = CORPUS.stats()
    assert s["documents"] >= 100 and s["words"] >= 25_000


def test_code_normalization():
    assert normalize_code("Biology 182L") == "BIOL 182"
    assert normalize_code("chem311") == "CHEM 311"


def test_prerequisite_parsing():
    cnf = parse_requirements("C- or better in Biology 182, and Biology 183L, and Biology 319L or Neuroscience 201", "BIOL")
    assert cnf == [["BIOL 182"], ["BIOL 183"], ["BIOL 319", "NESC 201"]]
    assert satisfied(cnf, {"BIOL 182", "BIOL 183", "NESC 201"})
    assert not satisfied(cnf, {"BIOL 182", "BIOL 183"})


def test_csp_catches_fake_citation_and_bad_credit():
    ctx = Context(CORPUS, ["trin_chemistry_215"])
    out = {"answer": "CHEM 311 is worth 1.25 course credits.", "cited_courses": ["CHEM 311", "CHEM 999"],
           "can_waive": True, "instructor_permission": False, "credit_units": 0.1, "confidence": 0.9,
           "status": "answered"}
    ids = {v["constraint"] for v in validate(out, ctx).violations}
    assert {"C2", "C3", "C5"} <= ids


def test_claim_checker_flags_invented_prerequisite():
    ctx = Context(CORPUS, ["trin_chemistry_227"])
    assert check_claims("CHEM 312 requires BIOL 215.", ctx).grounding < 1.0


def test_metrics():
    assert abs(ndcg_at_k(["a", "b"], {"a": 3, "b": 0}) - 1.0) < 1e-9
    assert task_success({"answer": "Take BIOL 308.", "cited_courses": [], "status": "answered"}, {"must": ["308"]}) == 1
    assert task_success({"answer": "Not in the catalog.", "cited_courses": [], "status": "abstained"}, {"abstain": True}) == 1
    ci = bootstrap_ci([0, 1] * 10)
    assert ci["lo"] < 0.5 < ci["hi"]
    p = paired([0, 0, 1, 1], [1, 1, 1, 1])
    assert p["wins_B"] == 2 and p["ties"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
