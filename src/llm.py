"""LLM backends: Google Gemini (free AI Studio key) with a disk cache, rate limiting and
retry/backoff, plus a deterministic MockLLM used only by the offline tests."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from typing import List, Optional

DEFAULT_MODELS = ["gemini-2.5-flash-lite", "gemini-flash-lite-latest", "gemini-2.0-flash-lite",
                  "gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool = False


class _Cache:
    def __init__(self, path: Optional[str]):
        self.path = path
        self.data = {}
        if path and os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                try:
                    r = json.loads(line)
                    self.data[r["key"]] = r
                except Exception:
                    pass

    def get(self, key):
        return self.data.get(key)

    def put(self, key, record):
        record = dict(record, key=key)
        self.data[key] = record
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")


class GeminiLLM:
    """temperature 0; responses cached on disk so a re-run (or a resumed run) costs no API calls."""

    def __init__(self, api_key: str, models: List[str] = None, min_interval_s: float = 4.5,
                 cache_path: str = "results/llm_cache.jsonl", max_retries: int = 8, verbose: bool = True):
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=api_key)
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.cache = _Cache(cache_path)
        self._last = 0.0
        self.calls = 0
        self.model = None
        self.model_switches = []
        self.candidates = list(models or DEFAULT_MODELS)
        for m in self.candidates:
            try:
                self._raw(m, "Reply with the single word OK.", False)
                self.model = m
                break
            except Exception as e:
                if verbose:
                    print(f"[llm] model {m} unavailable: {str(e)[:120]}")
        if not self.model:  # last resort: ask the API which flash models this key can use
            try:
                names = [m.name.split("/")[-1] for m in self.client.models.list()
                         if "flash" in m.name and "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])]
                for m in sorted(names, key=lambda n: ("lite" not in n, n)):
                    try:
                        self._raw(m, "Reply with the single word OK.", False)
                        self.model = m
                        self.candidates.append(m)
                        break
                    except Exception:
                        continue
            except Exception as e:
                print(f"[llm] could not list models: {str(e)[:120]}")
        if not self.model:
            raise RuntimeError("No Gemini model responded. Check the API key (Colab secret GEMINI_API_KEY) and quota.")
        if verbose:
            print(f"[llm] using {self.model} (temperature 0, cache: {cache_path})")

    def _raw(self, model, prompt, json_mode):
        wait = self.min_interval_s - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        cfg = self.types.GenerateContentConfig(
            temperature=0.0, response_mime_type="application/json" if json_mode else "text/plain")
        t0 = time.time()
        r = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
        self._last = time.time()
        um = getattr(r, "usage_metadata", None)
        return LLMResponse(text=r.text or "",
                           prompt_tokens=int(getattr(um, "prompt_token_count", 0) or 0),
                           output_tokens=int(getattr(um, "candidates_token_count", 0) or 0),
                           latency_s=time.time() - t0)

    def _next_model(self) -> bool:
        i = self.candidates.index(self.model) if self.model in self.candidates else -1
        for m in self.candidates[i + 1:]:
            try:
                self._raw(m, "Reply with the single word OK.", False)
                print(f"[llm] daily quota reached for {self.model}; switching to {m}")
                self.model_switches.append({"from": self.model, "to": m, "after_calls": self.calls})
                self.model = m
                return True
            except Exception:
                continue
        return False

    def generate(self, prompt: str, json_mode: bool = False) -> LLMResponse:
        key = hashlib.sha256(f"{self.model}|{json_mode}|{prompt}".encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            return LLMResponse(hit["text"], hit["prompt_tokens"], hit["output_tokens"], hit["latency_s"], True)
        delay = 10.0
        for attempt in range(self.max_retries):
            try:
                r = self._raw(self.model, prompt, json_mode)
                self.calls += 1
                self.cache.put(key, {"text": r.text, "prompt_tokens": r.prompt_tokens,
                                     "output_tokens": r.output_tokens, "latency_s": r.latency_s})
                return r
            except Exception as e:
                msg = str(e)
                if ("PerDay" in msg or "per day" in msg.lower() or "per_day" in msg.lower()) and self._next_model():
                    continue  # daily quota of this model is used up -> switch model and retry
                retryable = any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE",
                                                   "DEADLINE", "overloaded", "timeout"))
                if not retryable or attempt == self.max_retries - 1:
                    raise
                m = re.search(r"retry(?:Delay|_delay)?['\"]?:?\s*['\"]?(\d+)", msg)
                sleep_s = max(delay, float(m.group(1)) + 1) if m else delay
                print(f"[llm] {msg[:90]}... retrying in {sleep_s:.0f}s")
                time.sleep(sleep_s)
                delay = min(delay * 2, 120)
        raise RuntimeError("unreachable")


class LocalHFLLM:
    """Free local model on Colab's T4 GPU via HuggingFace transformers (no API key, no billing).
    Greedy decoding (the deterministic equivalent of temperature 0); responses cached like GeminiLLM."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct", cache_path: str = "results/llm_cache.jsonl",
                 max_new_tokens: int = 384, model=None, tokenizer=None, verbose: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model = model_name
        self.max_new_tokens = max_new_tokens
        self.cache = _Cache(cache_path)
        self.calls = 0
        self.model_switches = []
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        if model is None:
            if torch.cuda.is_available():
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
            else:
                print("[llm] WARNING: no GPU found - this will be very slow. In Colab: Runtime -> Change runtime type -> T4 GPU")
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.tok, self.lm = tokenizer, model
        self.lm.eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        if verbose:
            dev = next(self.lm.parameters()).device
            print(f"[llm] local model {model_name} on {dev} (greedy decoding, cache: {cache_path})")

    def _encode(self, prompt: str):
        msgs = [{"role": "user", "content": prompt}]
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = prompt + "\n"
        return self.tok(text, return_tensors="pt").to(next(self.lm.parameters()).device)

    def generate(self, prompt: str, json_mode: bool = False) -> LLMResponse:
        if json_mode:
            prompt = prompt + "\n\nReply with ONE valid JSON object and nothing else."
        key = hashlib.sha256(f"{self.model}|{json_mode}|{prompt}".encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            return LLMResponse(hit["text"], hit["prompt_tokens"], hit["output_tokens"], hit["latency_s"], True)
        t0 = time.time()
        enc = self._encode(prompt)
        with self.torch.no_grad():
            out = self.lm.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                   pad_token_id=self.tok.pad_token_id)
        gen = out[0][enc["input_ids"].shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True).strip()
        r = LLMResponse(text, int(enc["input_ids"].shape[1]), int(len(gen)), time.time() - t0)
        self.calls += 1
        self.cache.put(key, {"text": r.text, "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens,
                             "latency_s": r.latency_s})
        return r


class MockLLM:
    """Deterministic stand-in used ONLY by tests/test_pipeline.py to exercise every code path
    (tool calls, a CSP violation followed by repair, abstention) without network access."""

    model = "mock"

    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str, json_mode: bool = False) -> LLMResponse:
        self.calls += 1
        q = re.search(r"QUESTION:\s*(.+)", prompt)
        question = q.group(1).strip() if q else ""
        neg = re.search(r"tuition|GPA|CPSC|MATH 131|Economics", question)
        codes = re.findall(r"\b(BIOL|CHEM|AHIS|ANTH|AMST)\s*(\d{3})", question)
        if "REPAIR" in prompt:
            obs = re.findall(r"'course': '([A-Z]{4} \d{3})'|\"course\": \"([A-Z]{4} \d{3})\"", prompt)
            cited = [a or b for a, b in obs][:1]
            text = {"answer": f"See {cited[0]}." if cited else "The catalog does not contain this.",
                    "cited_courses": cited, "can_waive": False, "instructor_permission": False,
                    "credit_units": None, "confidence": 0.6, "status": "answered" if cited else "abstained"}
            return LLMResponse(json.dumps(text), len(prompt) // 4, 60, 0.01)
        if "SYSTEM A" in prompt:
            ids = re.findall(r"\[(trin_[a-z_]+\d+)\]", prompt)
            if neg:
                return LLMResponse("The provided catalog does not contain this information.", len(prompt) // 4, 20, 0.01)
            return LLMResponse(json.dumps({"answer": f"The relevant entry is {ids[0] if ids else 'unknown'}.",
                                           "cited_courses": ["BIOL 999"], "can_waive": False,
                                           "instructor_permission": False, "credit_units": None,
                                           "confidence": 0.7, "status": "answered"}), len(prompt) // 4, 40, 0.01)
        steps = prompt.count("\nOBSERVATION:")
        if neg and steps >= 1:
            action = {"thought": "Nothing relevant.", "action": "finish",
                      "args": {"answer": "The catalog does not contain this information.", "cited_courses": [],
                               "can_waive": False, "instructor_permission": False, "credit_units": None,
                               "confidence": 0.9, "status": "abstained"}}
        elif steps == 0:
            action = {"thought": "Search first.", "action": "search_catalog", "args": {"query": question}}
        elif steps == 1 and codes:
            action = {"thought": "Check prerequisites.", "action": "check_prerequisite",
                      "args": {"course_code": f"{codes[0][0]} {codes[0][1]}"}}
        else:
            action = {"thought": "Answer.", "action": "finish",
                      "args": {"answer": "BIOL 999 is the answer.", "cited_courses": ["BIOL 999"],
                               "can_waive": False, "instructor_permission": False, "credit_units": None,
                               "confidence": 0.8, "status": "answered"}}
        return LLMResponse(json.dumps(action), len(prompt) // 4, 50, 0.01)
