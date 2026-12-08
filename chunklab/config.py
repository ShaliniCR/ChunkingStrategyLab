"""Experiment settings.

Every value that must stay fixed across the 25 chunk sets lives here, so the
same object is used for every strategy and is fingerprinted into every result.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional: load a local .env (never committed)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover - dotenv is optional
    pass

STRATEGIES = ["fixed", "semantic", "recursive", "structure", "llm"]
EXTRA_STRATEGIES = ["structure_recursive"]  # stretch goal, not in the core 5x5 matrix
ALL_STRATEGIES = STRATEGIES + EXTRA_STRATEGIES

STRATEGY_LABELS = {
    "fixed": "Fixed-size",
    "semantic": "Semantic",
    "recursive": "Recursive",
    "structure": "Structure-based",
    "llm": "LLM-based",
    "structure_recursive": "Structure + recursive",
}

EMBED_PROVIDERS = ["ollama", "openai", "gemini", "hash"]
CHAT_PROVIDERS = ["ollama", "openai", "gemini", "anthropic", "extractive"]

DEFAULT_MODELS = {
    "embed": {
        "ollama": "nomic-embed-text",
        "openai": "text-embedding-3-small",
        "gemini": "gemini-embedding-001",
        "hash": "hash-512",
    },
    "chat": {
        "ollama": "qwen2.5:3b",
        "openai": "gpt-4o-mini",
        "gemini": "gemini-3.5-flash-lite",
        "anthropic": "claude-haiku-5-5",
        "extractive": "extractive-baseline",
    },
}


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class Settings:
    # Models (identical for all 25 chunk sets)
    embed_provider: str = "ollama"
    embed_model: str = ""
    chat_provider: str = "ollama"
    chat_model: str = ""
    ollama_url: str = "http://localhost:11434"

    # Retrieval / generation controls (assignment 5.1)
    top_k: int = 3
    temperature: float = 0.0
    retrieval_mode: str = "dense"  # dense | hybrid (BM25 + dense, stretch goal)

    # Strategy parameters (assignment section 2)
    fixed_size: int = 400
    fixed_overlap: int = 80
    semantic_percentile: float = 90.0
    semantic_max_chars: int = 1500
    semantic_buffer: int = 1  # neighbouring sentences combined before embedding
    recursive_size: int = 500
    recursive_overlap: int = 50
    recursive_separators: list = field(default_factory=lambda: ["\n\n", "\n", ". ", " "])
    llm_prompt_version: str = "v2"  # v1 = assignment prompt verbatim, v2 = improved
    llm_max_output_tokens: int = 8192

    def __post_init__(self):
        if not self.embed_model:
            self.embed_model = DEFAULT_MODELS["embed"].get(self.embed_provider, "")
        if not self.chat_model:
            self.chat_model = DEFAULT_MODELS["chat"].get(self.chat_provider, "")
        self.validate()

    def validate(self) -> None:
        errors = []
        if self.embed_provider not in EMBED_PROVIDERS:
            errors.append(f"embed_provider must be one of {EMBED_PROVIDERS}")
        if self.chat_provider not in CHAT_PROVIDERS:
            errors.append(f"chat_provider must be one of {CHAT_PROVIDERS}")
        if self.top_k < 1:
            errors.append("top_k must be >= 1")
        if not 0 <= self.temperature <= 2:
            errors.append("temperature must be between 0 and 2")
        if self.retrieval_mode not in {"dense", "hybrid"}:
            errors.append("retrieval_mode must be 'dense' or 'hybrid'")
        for size, overlap, name in (
            (self.fixed_size, self.fixed_overlap, "fixed"),
            (self.recursive_size, self.recursive_overlap, "recursive"),
        ):
            if size < 20:
                errors.append(f"{name} size must be >= 20")
            if not 0 <= overlap < size:
                errors.append(f"{name} overlap must be >= 0 and smaller than the size")
        if not 0 < self.semantic_percentile < 100:
            errors.append("semantic_percentile must be between 0 and 100")
        if self.semantic_max_chars < 100:
            errors.append("semantic_max_chars must be >= 100")
        if self.semantic_buffer < 0:
            errors.append("semantic_buffer must be >= 0")
        if not self.recursive_separators:
            errors.append("recursive_separators must not be empty")
        if self.llm_prompt_version not in {"v1", "v2"}:
            errors.append("llm_prompt_version must be 'v1' or 'v2'")
        if errors:
            raise ValueError("Invalid settings: " + "; ".join(errors))

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        values = {}
        for f in fields(cls):
            if f.name == "recursive_separators":
                continue
            values[f.name] = _env("CHUNKLAB_" + f.name.upper(), f.default)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        """Short hash of everything that affects an answer."""
        blob = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:10]

    def strategy_params(self, strategy: str) -> dict:
        """Parameters that change the chunks a strategy produces (cache key)."""
        if strategy == "fixed":
            return {"size": self.fixed_size, "overlap": self.fixed_overlap}
        if strategy == "semantic":
            return {
                "percentile": self.semantic_percentile,
                "max_chars": self.semantic_max_chars,
                "buffer": self.semantic_buffer,
                "embed": f"{self.embed_provider}:{self.embed_model}",
            }
        if strategy == "recursive":
            return {
                "size": self.recursive_size,
                "overlap": self.recursive_overlap,
                "separators": self.recursive_separators,
            }
        if strategy == "structure":
            return {}
        if strategy == "structure_recursive":
            return {"size": self.recursive_size, "overlap": self.recursive_overlap}
        if strategy == "llm":
            return {
                "chat": f"{self.chat_provider}:{self.chat_model}",
                "prompt": self.llm_prompt_version,
                "temperature": self.temperature,
            }
        raise ValueError(f"Unknown strategy: {strategy}")


def workspace_dir() -> Path:
    """Resolved at call time so tests and deployments can redirect it."""
    return Path(os.environ.get("CHUNKLAB_WORKSPACE") or ROOT / "workspace")
SAMPLE_PDF_DIR = ROOT / "data" / "pdfs"
QUESTIONS_PATH = ROOT / "data" / "questions.json"
GROUND_TRUTH_PATH = ROOT / "data" / "ground_truth.json"
