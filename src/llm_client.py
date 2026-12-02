from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from src.config import LLMConfig


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    latency_ms: float = 0.0


class SQLiteLLMCache:
    """Thread-safe persistent cache so every API call is paid at most once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                model TEXT,
                response_text TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                created_at REAL
            )
            """
        )
        self._conn.commit()

    @staticmethod
    def make_key(model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_text, prompt_tokens, completion_tokens FROM llm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return LLMResponse(
            text=row[0],
            prompt_tokens=row[1] or 0,
            completion_tokens=row[2] or 0,
            cached=True,
            latency_ms=0.0,
        )

    def put(self, key: str, model: str, resp: LLMResponse) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (cache_key, model, response_text, prompt_tokens, completion_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, model, resp.text, resp.prompt_tokens, resp.completion_tokens, time.time()),
            )
            self._conn.commit()


class CachedLLMClient:
    """OpenAI-compatible client with automatic SQLite caching and exponential backoff."""

    def __init__(self, config: LLMConfig) -> None:
        if not config.api_key:
            raise ValueError(
                "LLM_API_KEY is empty. Copy .env.example to .env and set your API key, "
                "or run with --mock for an offline smoke test."
            )
        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )
        self.cache = SQLiteLLMCache(config.cache_path)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_retries: int = 4,
    ) -> LLMResponse:
        temp = self.config.temperature if temperature is None else temperature
        mtok = self.config.max_tokens if max_tokens is None else max_tokens
        key = self.cache.make_key(self.config.model, messages, temp, mtok)

        cached = self.cache.get(key)
        if cached is not None:
            return cached

        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                completion = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temp,
                    max_tokens=mtok,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                text = (completion.choices[0].message.content or "").strip()
                usage = getattr(completion, "usage", None)
                resp = LLMResponse(
                    text=text,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    cached=False,
                    latency_ms=latency_ms,
                )
                self.cache.put(key, self.config.model, resp)
                return resp
            except Exception as exc:  # pragma: no cover - network retry
                last_err = exc
                wait = min(2.0 ** attempt, 16.0)
                time.sleep(wait)

        raise RuntimeError(f"LLM API call failed after {max_retries} retries: {last_err}")


class MockLLMClient:
    """Deterministic zero-cost mock LLM to verify the entire Pilot + Controller pipeline offline.

    Simulates realistic multi-hop search, redundant search, and occasional context pollution.
    """

    def __init__(self) -> None:
        self.config = LLMConfig(api_key="mock", base_url="mock", model="mock-agent")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        user_msg = messages[-1]["content"]
        # Forced answer prompt detection
        if "Respond ONLY with the short final answer" in user_msg:
            return self._mock_forced_answer(user_msg)

        # Agent step prompt: count how many retrieval rounds already happened
        rounds = len(re.findall(r"\[Step \d+ Retrieval", user_msg))
        q_match = re.search(r"Question:\s*(.+)", user_msg)
        question = q_match.group(1).strip() if q_match else "unknown"
        q_hash = int(hashlib.md5(question.encode("utf-8")).hexdigest()[:8], 16)

        # Simulate diverse native stopping steps (2 to 4)
        target_stop = 2 + (q_hash % 3)
        if rounds >= target_stop and "FORCE_SEARCH_MODE" not in user_msg:
            ans = self._extract_answer_from_context(user_msg, rounds, q_hash)
            return LLMResponse(
                text=f"Thought: I have gathered enough evidence.\nANSWER: {ans}",
                prompt_tokens=len(user_msg) // 4,
                completion_tokens=20,
            )

        # Otherwise issue a search query
        words = [w for w in re.findall(r"[A-Za-z0-9\-]+", question) if len(w) > 3]
        if rounds == 0:
            proj = re.findall(r"Project Orion-\d+", question)
            query = proj[0] if proj else (" ".join(words[:5]) if words else question)
        elif rounds == 1:
            labs = re.findall(r"Institute Alpha-\d+", user_msg)
            query = f"{labs[0]} headquarters" if labs else " ".join(words[-3:])
        else:
            # Later rounds simulate drift / repetition
            query = f"Distractor Report {q_hash % 30} archival notes"

        return LLMResponse(
            text=f"Thought: I need more evidence to answer the question.\nSEARCH: {query}",
            prompt_tokens=len(user_msg) // 4,
            completion_tokens=24,
        )

    def _mock_forced_answer(self, user_msg: str) -> LLMResponse:
        rounds = len(re.findall(r"\[Step \d+ Retrieval", user_msg))
        q_match = re.search(r"Question:\s*(.+)", user_msg)
        question = q_match.group(1).strip() if q_match else "unknown"
        q_hash = int(hashlib.md5(question.encode("utf-8")).hexdigest()[:8], 16)
        ans = self._extract_answer_from_context(user_msg, rounds, q_hash)
        return LLMResponse(
            text=ans,
            prompt_tokens=len(user_msg) // 4,
            completion_tokens=8,
        )

    @staticmethod
    def _extract_answer_from_context(user_msg: str, rounds: int, q_hash: int) -> str:
        # In synthetic/mock tests, look for explicit fact markers in retrieved docs
        markers = re.findall(r"GOLD_FACT:\s*([^\.\n]+)", user_msg)
        if markers:
            # Simulate context pollution on ~30% of questions at later rounds (>=3)
            if rounds >= 3 and (q_hash % 10) < 3:
                return "Distractor Entity"
            return markers[0].strip()
        if rounds == 0:
            return "Unknown"
        # Fallback: pick a capitalized span from evidence
        ev_part = user_msg.split("Evidence so far:")[-1]
        caps = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", ev_part)
        return caps[0] if caps else "Unknown"
