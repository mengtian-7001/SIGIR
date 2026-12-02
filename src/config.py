from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: int = 60
    max_concurrency: int = 4
    cache_path: Path = PROJECT_ROOT / "cache" / "llm_cache.sqlite"

    @classmethod
    def from_env(
        cls,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> "LLMConfig":
        load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            api_key=api_key or os.getenv("LLM_API_KEY", ""),
            base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            model=model or os.getenv("LLM_MODEL", "deepseek-chat"),
            temperature=temperature,
            timeout=int(os.getenv("LLM_TIMEOUT", "60")),
            max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY", "4")),
        )


@dataclass
class PilotConfig:
    dataset: str = "hotpotqa"
    split: str = "validation"
    num_samples: int = 200
    seed: int = 42
    max_steps: int = 5
    top_k: int = 5
    probe_every_step: bool = True
    continue_after_wrong_stop: bool = True
    output_dir: Path = PROJECT_ROOT / "outputs" / "pilot"
