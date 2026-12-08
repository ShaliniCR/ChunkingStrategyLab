"""Embedding and chat providers behind one small interface.

Supported: Ollama (local, no key), OpenAI, Gemini, Anthropic (chat only), an
offline 'hash' embedder and an offline 'extractive' answerer. The offline
options need no network and are meant for testing and demos; they are labelled
as such everywhere and must not be used for the graded run.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter

import numpy as np
import requests

from .cache import KVCache, make_key


class ProviderError(RuntimeError):
    """A provider is misconfigured or unreachable (shown to the user as-is)."""


def _retry(fn, attempts: int = 4, base: float = 1.5):
    """Retry transient failures (rate limits, timeouts, 5xx) with backoff."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except ProviderError:
            raise
        except Exception as exc:  # network/SDK errors
            last = exc
            msg = str(exc).lower()
            transient = any(
                t in msg for t in ("429", "rate", "timeout", "timed out", "503", "502", "500",
                                   "overloaded", "connection", "temporarily", "unavailable")
            )
            if not transient or i == attempts - 1:
                break
            time.sleep(base ** (i + 1))
    raise ProviderError(f"{type(last).__name__}: {last}")


def _normalise(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _need_key(env: str, provider: str) -> str:
    key = os.environ.get(env, "").strip()
    if not key:
        raise ProviderError(f"{provider} needs the {env} environment variable (or enter it in the sidebar).")
    return key


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
class Embedder:
    """Caches every vector; counts real API calls so costs can be reported."""

    provider = "base"
    batch_size = 64

    def __init__(self, model: str, cache: KVCache | None = None):
        self.model = model
        self.cache = cache or KVCache(None)
        self.api_calls = 0
        self.texts_sent = 0
        self.cache_hits = 0

    # subclasses implement this
    def _embed_batch(self, texts: list[str], kind: str) -> list[list[float]]:
        raise NotImplementedError

    def _prepare(self, text: str, kind: str) -> str:
        if "nomic" in self.model:  # nomic models expect task prefixes
            return ("search_query: " if kind == "query" else "search_document: ") + text
        return text

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        prepared = [self._prepare(t if t.strip() else " ", kind) for t in texts]
        keys = [make_key(self.provider, self.model, kind, t) for t in prepared]
        found = self.cache.get_many(list(set(keys)))
        self.cache_hits += sum(1 for k in keys if k in found)
        missing = list(dict.fromkeys(k for k in keys if k not in found))
        if missing:
            todo = {k: t for k, t in zip(keys, prepared) if k in set(missing)}
            items = list(todo.items())
            new: dict[str, bytes] = {}
            for i in range(0, len(items), self.batch_size):
                batch = items[i : i + self.batch_size]
                vecs = self._embed_batch([t for _, t in batch], kind)
                self.api_calls += 1
                self.texts_sent += len(batch)
                if len(vecs) != len(batch):
                    raise ProviderError("Embedding provider returned the wrong number of vectors")
                for (k, _), v in zip(batch, vecs):
                    new[k] = np.asarray(v, dtype=np.float32).tobytes()
            self.cache.set_many(new)
            found.update(new)
        mat = np.stack([np.frombuffer(found[k], dtype=np.float32) for k in keys])
        return _normalise(mat)

    def stats(self) -> dict:
        return {"api_calls": self.api_calls, "texts_sent": self.texts_sent, "cache_hits": self.cache_hits}


class HashEmbedder(Embedder):
    """Offline, deterministic bag-of-words embedder (unigrams + bigrams hashed
    into 512 dims, sublinear tf). For tests and keyless demos only."""

    provider = "hash"
    dims = 512

    def _prepare(self, text, kind):
        return text

    def _embed_batch(self, texts, kind):
        out = []
        for t in texts:
            words = re.findall(r"[a-z0-9]+", t.lower().replace(",", ""))
            grams = words + [a + "_" + b for a, b in zip(words, words[1:])]
            vec = np.zeros(self.dims, dtype=np.float32)
            for g, c in Counter(grams).items():
                h = int(make_key(g)[:16], 16)  # 64 bits of the SHA-256 digest
                vec[h % self.dims] += (1 if (h >> 20) & 1 else -1) * (1 + math.log(c))
            out.append(vec.tolist())
        return out


class OllamaEmbedder(Embedder):
    provider = "ollama"
    batch_size = 32

    def __init__(self, model, cache=None, url="http://localhost:11434"):
        super().__init__(model, cache)
        self.url = url.rstrip("/")

    def _embed_batch(self, texts, kind):
        def call():
            try:
                r = requests.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts},
                                  timeout=300)
            except requests.ConnectionError as exc:
                raise ProviderError(f"Cannot reach Ollama at {self.url}. Start it with 'ollama serve'.") from exc
            if r.status_code == 404:
                raise ProviderError(f"Ollama model '{self.model}' not found. Run: ollama pull {self.model}")
            if r.status_code >= 400:
                raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:300]}")
            return r.json()["embeddings"]

        return _retry(call)


class OpenAIEmbedder(Embedder):
    provider = "openai"

    def __init__(self, model, cache=None):
        super().__init__(model, cache)
        from openai import OpenAI

        self.client = OpenAI(api_key=_need_key("OPENAI_API_KEY", "OpenAI"))

    def _embed_batch(self, texts, kind):
        resp = _retry(lambda: self.client.embeddings.create(model=self.model, input=texts))
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


class GeminiEmbedder(Embedder):
    provider = "gemini"
    batch_size = 50

    def __init__(self, model, cache=None):
        super().__init__(model, cache)
        from google import genai

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ProviderError("Gemini needs GEMINI_API_KEY (or GOOGLE_API_KEY).")
        self.client = genai.Client(api_key=key)

    def _embed_batch(self, texts, kind):
        from google.genai import types

        task = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        resp = _retry(lambda: self.client.models.embed_content(
            model=self.model, contents=texts, config=types.EmbedContentConfig(task_type=task)))
        return [e.values for e in resp.embeddings]


def make_embedder(provider: str, model: str, cache: KVCache | None = None,
                  ollama_url: str = "http://localhost:11434") -> Embedder:
    if provider == "hash":
        return HashEmbedder(model, cache)
    if provider == "ollama":
        return OllamaEmbedder(model, cache, ollama_url)
    if provider == "openai":
        return OpenAIEmbedder(model, cache)
    if provider == "gemini":
        return GeminiEmbedder(model, cache)
    raise ProviderError(f"Unknown embedding provider: {provider}")


# --------------------------------------------------------------------------- #
# Chat models
# --------------------------------------------------------------------------- #
class ChatModel:
    provider = "base"

    def __init__(self, model: str, temperature: float = 0.0, cache: KVCache | None = None,
                 max_tokens: int = 8192):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = cache or KVCache(None)
        self.api_calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _complete(self, prompt: str) -> tuple[str, dict]:
        raise NotImplementedError

    def complete(self, prompt: str) -> tuple[str, dict]:
        """Returns (text, usage). Usage of a cached reply is the original usage,
        flagged with cached=True, so costs stay reportable after a rerun."""
        key = make_key(self.provider, self.model, self.temperature, self.max_tokens, prompt)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            payload = json.loads(hit.decode("utf-8"))
            usage = dict(payload["usage"], cached=True)
            return payload["text"], usage
        text, usage = self._complete(prompt)
        self.api_calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        text = text or ""
        self.cache.set(key, json.dumps({"text": text, "usage": usage}).encode("utf-8"))
        return text, dict(usage, cached=False)


class OllamaChat(ChatModel):
    provider = "ollama"

    def __init__(self, model, temperature=0.0, cache=None, max_tokens=8192, url="http://localhost:11434"):
        super().__init__(model, temperature, cache, max_tokens)
        self.url = url.rstrip("/")

    def _complete(self, prompt):
        def call():
            try:
                r = requests.post(
                    f"{self.url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "options": {"temperature": self.temperature, "seed": 0, "num_ctx": 8192,
                                    "num_predict": self.max_tokens},
                    },
                    timeout=1800,
                )
            except requests.ConnectionError as exc:
                raise ProviderError(f"Cannot reach Ollama at {self.url}. Start it with 'ollama serve'.") from exc
            if r.status_code == 404:
                raise ProviderError(f"Ollama model '{self.model}' not found. Run: ollama pull {self.model}")
            if r.status_code >= 400:
                raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:300]}")
            return r.json()

        data = _retry(call)
        return data["message"]["content"], {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
        }


class OpenAIChat(ChatModel):
    provider = "openai"

    def __init__(self, model, temperature=0.0, cache=None, max_tokens=8192):
        super().__init__(model, temperature, cache, max_tokens)
        from openai import OpenAI

        self.client = OpenAI(api_key=_need_key("OPENAI_API_KEY", "OpenAI"))

    def _complete(self, prompt):
        resp = _retry(lambda: self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_completion_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}]))
        u = resp.usage
        return resp.choices[0].message.content or "", {
            "prompt_tokens": getattr(u, "prompt_tokens", 0), "completion_tokens": getattr(u, "completion_tokens", 0)}


class GeminiChat(ChatModel):
    provider = "gemini"

    def __init__(self, model, temperature=0.0, cache=None, max_tokens=8192):
        super().__init__(model, temperature, cache, max_tokens)
        from google import genai

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ProviderError("Gemini needs GEMINI_API_KEY (or GOOGLE_API_KEY).")
        self.client = genai.Client(api_key=key)

    def _complete(self, prompt):
        from google.genai import types

        resp = _retry(lambda: self.client.models.generate_content(
            model=self.model, contents=prompt,
            config=types.GenerateContentConfig(temperature=self.temperature, max_output_tokens=self.max_tokens)))
        u = resp.usage_metadata
        return resp.text or "", {
            "prompt_tokens": getattr(u, "prompt_token_count", 0) or 0,
            "completion_tokens": getattr(u, "candidates_token_count", 0) or 0}


class AnthropicChat(ChatModel):
    provider = "anthropic"

    def __init__(self, model, temperature=0.0, cache=None, max_tokens=8192):
        super().__init__(model, temperature, cache, max_tokens)
        import anthropic

        self.client = anthropic.Anthropic(api_key=_need_key("ANTHROPIC_API_KEY", "Anthropic"))

    # Current Claude models reject non-default temperature/top_p/top_k (400) and
    # SDK 2.x no longer accepts them, so `temperature` is not sent. Effort is the
    # control instead: "low" keeps these short extraction tasks cheap and steady.
    effort = "low"

    def _complete(self, prompt):
        resp = _retry(lambda: self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": prompt}]))
        if resp.stop_reason == "refusal":
            raise ProviderError(f"Anthropic model {self.model} declined the request.")
        if resp.stop_reason == "max_tokens":
            raise ProviderError(f"Anthropic output hit max_tokens ({self.max_tokens}); raise llm_max_output_tokens.")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return text, {"prompt_tokens": resp.usage.input_tokens, "completion_tokens": resp.usage.output_tokens}


class ExtractiveChat(ChatModel):
    """Offline baseline with no LLM: answers with the context sentences that
    share the most words with the question. It cannot do LLM-based chunking."""

    provider = "extractive"

    def _complete(self, prompt):
        if "Context:" not in prompt or "Question:" not in prompt:
            raise ProviderError("The offline extractive baseline cannot perform LLM-based chunking. "
                                "Choose a real chat model (Ollama, OpenAI, Gemini or Anthropic).")
        context = prompt.split("Context:", 1)[1].rsplit("Question:", 1)[0]
        question = prompt.rsplit("Question:", 1)[1].split("Answer:", 1)[0]
        stop = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "what", "which", "how",
                "is", "was", "did", "does", "for", "by", "it", "be", "are", "were", "with", "they", "when"}
        q = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in stop}
        from .chunkers import split_sentences

        scored = []
        for s in split_sentences(context.replace("---", "\n")):
            words = set(re.findall(r"[a-z0-9]+", s.lower()))
            scored.append((len(q & words), s))
        best = [s for score, s in sorted(scored, key=lambda x: -x[0])[:2] if score > 0]
        text = " ".join(best) if best else "Not found in the retrieved context."
        return text, {"prompt_tokens": 0, "completion_tokens": 0}


def make_chat(provider: str, model: str, temperature: float = 0.0, cache: KVCache | None = None,
              max_tokens: int = 8192, ollama_url: str = "http://localhost:11434") -> ChatModel:
    if provider == "ollama":
        return OllamaChat(model, temperature, cache, max_tokens, ollama_url)
    if provider == "openai":
        return OpenAIChat(model, temperature, cache, max_tokens)
    if provider == "gemini":
        return GeminiChat(model, temperature, cache, max_tokens)
    if provider == "anthropic":
        return AnthropicChat(model, temperature, cache, max_tokens)
    if provider == "extractive":
        return ExtractiveChat(model, temperature, cache, max_tokens)
    raise ProviderError(f"Unknown chat provider: {provider}")
