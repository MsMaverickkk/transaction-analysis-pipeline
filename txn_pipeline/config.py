"""All tunables in one place. Every value can be overridden per pipeline instance."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODELS = ("nvidia/nemotron-3.5-lightning:free,nvidia/nemotron-3.5-super-vl:free,"
                  "recursive/flint-v1.1:free")

# Filled by scripts/download_injection_model.py. Without it, only the patterns run.
DEFAULT_INJECTION_MODEL = str(Path(__file__).resolve().parents[1] / "models" / "prompt-injection")


def load_env_file(path: str | Path = ".env") -> None:
    """Read KEY=value lines for the command-line scripts. Non-empty environment variables win."""
    file = Path(path)
    for line in file.read_text().splitlines() if file.exists() else []:
        key, equals, value = line.strip().partition("=")
        if equals and not key.startswith("#") and not os.environ.get(key.strip()):
            os.environ[key.strip()] = value.strip().strip("\"'")


def _models() -> tuple[str, ...]:
    raw = os.getenv("OPENROUTER_MODELS") or DEFAULT_MODELS
    return tuple(m.strip() for m in raw.split(",") if m.strip())


@dataclass(frozen=True)
class Config:
    # LLM. repr=False keeps the key out of logs and tracebacks.
    api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""), repr=False)
    models: tuple[str, ...] = field(default_factory=_models)
    mock_llm: bool = field(default_factory=lambda: os.getenv("MOCK_LLM", "0") == "1")
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "30")))
    request_deadline_s: float = field(default_factory=lambda: float(os.getenv("REQUEST_DEADLINE_S", "75")))
    attempts_per_model: int = 2
    backoff_base_s: float = 0.5
    breaker_threshold: int = field(default_factory=lambda: int(os.getenv("BREAKER_THRESHOLD", "3")))
    breaker_cooldown_s: float = 60.0
    # Agent loop
    max_llm_rounds: int = 4
    max_tool_calls: int = 8
    max_output_tokens: int = 1500
    max_request_tokens: int = 20_000  # input + output, summed over all rounds
    # Input
    max_prompt_chars: int = 1000
    injection_model_dir: str = field(default_factory=lambda: os.getenv("INJECTION_MODEL_DIR", DEFAULT_INJECTION_MODEL))
    injection_threshold: float = 0.9999  # high on purpose: harmless questions scored up to 0.9998
    # Cache
    profile_ttl_s: float = 3600.0
    answer_ttl_s: float = 3600.0
    session_ttl_s: float = 86_400.0  # query history and viz state
    history_size: int = 5
    max_cache_entries: int = 10_000
    # Output
    low_data_threshold: int = 3  # fewer transactions than this => low confidence
    output_dir: str = "./output"
    audit_log_path: str = "./logs/audit.jsonl"
