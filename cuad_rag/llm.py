"""Thin LLM client: disk-cached (reproducible, cheap re-runs), retrying, with a stub for offline tests.

Models are parameters, never hard-wired into the pipeline.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/cache/llm"


class QuotaExhausted(RuntimeError):
    """Daily quota is gone: retrying is pointless, stop the run (cached responses make the next run resume)."""


class LLM:
    """Gemini client (google-genai). Key comes from GEMINI_API_KEY in the environment or the git-ignored .env file."""

    def __init__(self, use_cache: bool = True, backend: str = "gemini"):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        self.backend = backend
        if backend == "openai":  # any OpenAI-compatible chat-completions gateway: LLM_BASE_URL + LLM_API_KEY in .env
            for k in ("LLM_BASE_URL", "LLM_API_KEY"):
                if not os.environ.get(k):
                    raise SystemExit(f"{k} not found (set it in cuad-rag/.env)")
            self.client, self.rpm = None, 900  # gateway allows large limits
        else:
            from google import genai
            if not os.environ.get("GEMINI_API_KEY"):
                raise SystemExit("GEMINI_API_KEY not found (set it in cuad-rag/.env), or use --stub for an offline plumbing test.")
            self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            self.rpm = 12  # free tier allows 15 requests/min/model; stay under it
        self.use_cache = use_cache
        self.usage = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0}
        self._lock, self._next = threading.Lock(), {}

    def _throttle(self, model: str) -> None:
        with self._lock:
            now = time.time()
            slot = max(now, self._next.get(model, 0))
            self._next[model] = slot + 60 / self.rpm
        time.sleep(max(0, slot - now))

    def complete(self, model: str, system: str, user: str, max_tokens: int = 700) -> str:
        key = hashlib.sha1(json.dumps([model, system, user, max_tokens]).encode()).hexdigest()
        path = CACHE / f"{key}.json"
        if self.use_cache and path.exists():
            self.usage["cached"] += 1
            return json.loads(path.read_text())["text"]
        if self.backend == "openai":
            text = self._openai(model, system, user, max_tokens)
            return self._store(path, model, text)
        from google.genai import types
        # JSON output is requested for every call here; headroom for any hidden reasoning tokens
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0, max_output_tokens=max(max_tokens * 4, 2048),
                                          response_mime_type="application/json")
        for attempt in range(6):
            self._throttle(model)
            try:
                r = self.client.models.generate_content(model=model, contents=user, config=cfg)
                text = r.text or ""
                break
            except Exception as e:  # per-minute limits / transient 5xx: back off; daily quota: stop the run
                msg = str(e)
                if "PerDay" in msg:
                    raise QuotaExhausted(f"daily quota exhausted for {model}") from e
                if attempt == 5 or not any(c in msg for c in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    raise
                self.usage["retries"] += 1
                m = re.search(r"retry in ([\d.]+)s", msg)
                time.sleep(float(m.group(1)) + 1 if m else 2 ** attempt * 3)
        u = r.usage_metadata
        self.usage["calls"] += 1
        self.usage["input_tokens"] += getattr(u, "prompt_token_count", 0) or 0
        self.usage["output_tokens"] += getattr(u, "candidates_token_count", 0) or 0
        return self._store(path, model, text)

    def _store(self, path: Path, model: str, text: str) -> str:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"text": text, "model": model, "ts": time.time()}))
        return text

    def _openai(self, model: str, system: str, user: str, max_tokens: int) -> str:
        import urllib.error
        import urllib.request
        url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
        body = json.dumps({"model": model, "temperature": 0, "max_tokens": max(max_tokens * 4, 2048),
                           "response_format": {"type": "json_object"},
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
        for attempt in range(6):
            self._throttle(model)
            req = urllib.request.Request(url, body, {"Authorization": "Bearer " + os.environ["LLM_API_KEY"],
                                                     "Content-Type": "application/json", "User-Agent": "cuad-rag"})
            try:
                d = json.load(urllib.request.urlopen(req, timeout=120))
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:300]
                if e.code in (401, 403):
                    raise QuotaExhausted(f"{model}: HTTP {e.code} {msg}") from e  # auth/permission: stop the run
                if attempt == 5 or e.code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {e.code}: {msg}") from e
            except (urllib.error.URLError, OSError):
                if attempt == 5:
                    raise
            self.usage["retries"] += 1
            time.sleep(2 ** attempt * 2)
        u = d.get("usage") or {}
        self.usage["calls"] += 1
        self.usage["input_tokens"] += u.get("prompt_tokens", 0) or 0
        self.usage["output_tokens"] += u.get("completion_tokens", 0) or 0
        return d["choices"][0]["message"]["content"] or ""


class StubLLM:
    """Offline stand-in: lets the pipeline run end-to-end without an API. Its outputs carry no meaning."""

    def __init__(self):
        self.usage = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0}

    def complete(self, model: str, system: str, user: str, max_tokens: int = 700) -> str:
        self.usage["calls"] += 1
        if "verdict" in system:
            return json.dumps({"claims": [{"claim": "stub", "supported": True}], "verdict": "incorrect", "reason": "stub"})
        quote = user.split("]", 1)[1].strip().split("\n", 1)[1][:60] if "[1]" in user else ""
        return json.dumps({"status": "answered", "answer": "stub answer", "citations": [{"id": 1, "quote": quote}]})
