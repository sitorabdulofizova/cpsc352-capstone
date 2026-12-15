"""System A (Single-Turn Simple Reflex RAG) and System B (ReAct agent + CSP validate-repair)."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from corpus import Corpus
from csp import SCHEMA_TEXT, Context, coerce_free_text, parse_json_lenient, validate
from retrieval import HybridRetriever
from tools import TOOL_SPECS, Tools

A_PROMPT = """SYSTEM A - single-turn course advisor.
Answer the student's question using ONLY the Trinity College catalog entries below.
If the entries do not contain the answer, say so.
Reply with a JSON object in this schema (no other text):
{schema}

CATALOG ENTRIES:
{context}

QUESTION: {question}
"""

B_PROMPT = """You are SYSTEM B, a course-advising ReAct agent for the Trinity College catalog.
Work step by step. At each step reply with ONE JSON object:
{{"thought": "<short reasoning>", "action": "<tool name or finish>", "args": {{...}}}}

TOOLS:
{tools}

FINAL ANSWER SCHEMA (the args of finish):
{schema}

RULES:
- Base every fact on OBSERVATIONS only. Cite only courses that appeared in an observation.
- Prerequisite questions: use check_prerequisite. "Which courses ..." questions: use filter_courses.
- Mention instructor permission when a listing allows it; report disagreements between listings.
- If the catalog does not cover the question (e.g. other departments, tuition, GPA policy), finish with
  status "abstained" and no cited_courses.
- You have at most {max_depth} tool steps. Step {step} of {max_depth}.{force}

QUESTION: {question}

HISTORY:
{history}
"""

REPAIR_PROMPT = """REPAIR. Your final answer violated these constraints of the output schema:
{violations}

Return a corrected final answer object only (same schema, valid JSON). Use only facts from the
OBSERVATIONS below; remove or fix anything unsupported. If you cannot answer from them, abstain.

SCHEMA:
{schema}

QUESTION: {question}

OBSERVATIONS:
{observations}

YOUR PREVIOUS ANSWER:
{previous}
"""


def _fmt_docs(corpus: Corpus, doc_ids: List[str]) -> str:
    return "\n".join(f"[{d}] ({corpus.doc_label(d)}) {corpus.by_id[d]['text']}" for d in doc_ids)


def _short(obj: Any, limit: int = 3500) -> str:
    s = json.dumps(obj, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit] + " ...(truncated)"


class SystemA:
    name = "A"

    def __init__(self, corpus: Corpus, retriever: HybridRetriever, llm):
        self.corpus, self.retriever, self.llm = corpus, retriever, llm

    def run(self, qid: str, question: str, k: int) -> Dict[str, Any]:
        t0 = time.time()
        doc_ids = self.retriever.search(question, k=k)
        prompt = A_PROMPT.format(schema=SCHEMA_TEXT, context=_fmt_docs(self.corpus, doc_ids), question=question)
        r = self.llm.generate(prompt, json_mode=False)
        parsed = parse_json_lenient(r.text)
        json_valid = parsed is not None
        output = parsed if parsed is not None else coerce_free_text(r.text)
        ctx = Context(self.corpus, doc_ids)
        v = validate(parsed, ctx) if parsed is not None else validate(None, ctx)
        if parsed is None:  # still measure grounding of the free-text answer
            from csp import check_claims
            v.grounding = check_claims(output.get("answer", ""), ctx).grounding
        return {"qid": qid, "system": f"A_k{k}", "k": k, "retrieved": doc_ids, "context_docs": doc_ids,
                "output": output, "raw": r.text, "json_valid": json_valid,
                "initial_validation": v.to_dict(), "final_validation": v.to_dict(), "repairs": 0,
                "steps": [], "n_steps": 0, "llm_calls": 1, "prompt_tokens": r.prompt_tokens,
                "output_tokens": r.output_tokens, "context_tokens": r.prompt_tokens,
                "latency_s": round(time.time() - t0, 3)}


class SystemB:
    name = "B"

    def __init__(self, corpus: Corpus, tools: Tools, llm, max_depth: int = 5, max_repairs: int = 3):
        self.corpus, self.tools, self.llm = corpus, tools, llm
        self.max_depth, self.max_repairs = max_depth, max_repairs

    def _history(self, steps: List[dict]) -> str:
        if not steps:
            return "(none yet)"
        out = []
        for s in steps:
            out.append(f"STEP {s['step']} THOUGHT: {s['thought']}\nACTION: {s['action']}({_short(s['args'], 400)})\n"
                       f"OBSERVATION: {_short(s['observation'])}")
        return "\n".join(out)

    def run(self, qid: str, question: str) -> Dict[str, Any]:
        t0 = time.time()
        steps: List[dict] = []
        seen: List[str] = []
        calls = ptok = otok = 0
        final, finish_reason = None, None
        for depth in range(1, self.max_depth + 2):
            forced = depth > self.max_depth
            prompt = B_PROMPT.format(tools=TOOL_SPECS, schema=SCHEMA_TEXT, max_depth=self.max_depth,
                                     step=min(depth, self.max_depth), question=question,
                                     history=self._history(steps),
                                     force="\n- DEPTH LIMIT REACHED: you must call finish now." if forced else "")
            r = self.llm.generate(prompt, json_mode=True)
            calls += 1; ptok += r.prompt_tokens; otok += r.output_tokens
            act = parse_json_lenient(r.text) or {}
            action = str(act.get("action", "")).strip()
            args = act.get("args") if isinstance(act.get("args"), dict) else {}
            if action == "finish" or forced:
                # accept {"args": {...answer object...}} and the common {"args": {"answer": {...}}} wrapping
                if isinstance(args.get("answer"), dict):
                    args = args["answer"]
                final = args if "answer" in args else None
                finish_reason = "finish" if action == "finish" else "depth_limit"
                steps.append({"step": depth, "thought": act.get("thought", ""), "action": "finish",
                              "args": args, "observation": None})
                break
            if not action:
                obs = {"ok": False, "result": "Invalid step: reply with JSON {thought, action, args}.", "doc_ids": []}
            else:
                obs = self.tools.call(action, args)
            for d in obs.get("doc_ids", []):
                if d not in seen:
                    seen.append(d)
            steps.append({"step": depth, "thought": act.get("thought", ""), "action": action or "(invalid)",
                          "args": args, "observation": obs.get("result"), "doc_ids": obs.get("doc_ids", [])})
        observations = "\n".join(f"{s['action']}({_short(s['args'], 300)}) -> {_short(s['observation'])}"
                                 for s in steps if s["action"] != "finish")
        ctx = Context(self.corpus, seen, extra_text=observations)
        v0 = validate(final, ctx)
        v, repairs, repair_log = v0, 0, []
        while not v.valid and repairs < self.max_repairs:
            repairs += 1
            prompt = REPAIR_PROMPT.format(violations="\n".join(f"- {x['constraint']}: {x['message']}" for x in v.violations),
                                          schema=SCHEMA_TEXT, question=question, observations=observations or "(none)",
                                          previous=_short(final, 2000))
            r = self.llm.generate(prompt, json_mode=True)
            calls += 1; ptok += r.prompt_tokens; otok += r.output_tokens
            final = parse_json_lenient(r.text)
            v = validate(final, ctx)
            repair_log.append({"attempt": repairs, "violations_after": v.constraint_ids()})
        abstained_by_csp = False
        if not v.valid:
            abstained_by_csp = True
            final = {"answer": "I could not produce an answer that satisfies the output constraints, so I abstain.",
                     "cited_courses": [], "can_waive": False, "instructor_permission": False, "credit_units": None,
                     "confidence": 0.0, "status": "abstained"}
            v = validate(final, ctx)
        return {"qid": qid, "system": "B", "k": None, "retrieved": seen, "context_docs": seen,
                "output": final, "raw": None, "json_valid": final is not None,
                "initial_validation": v0.to_dict(), "final_validation": v.to_dict(), "repairs": repairs,
                "repair_log": repair_log, "abstained_by_csp": abstained_by_csp, "finish_reason": finish_reason,
                "steps": steps, "n_steps": sum(1 for s in steps if s["action"] != "finish"),
                "llm_calls": calls, "prompt_tokens": ptok, "output_tokens": otok,
                "context_tokens": ptok, "latency_s": round(time.time() - t0, 3)}
