"""A minimal vector store: one collection per (document, strategy), e.g.
``d2_semantic``. Exact cosine search with NumPy (the documents are small, so an
exact search is both simpler and more reliable than an ANN index), plus an
optional BM25 + dense hybrid (stretch goal) fused with reciprocal rank fusion."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunkers import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity (dense) - always reported
    rank: int
    bm25: float | None = None


def collection_name(doc_id: str, strategy: str) -> str:
    return f"{doc_id.lower()}_{strategy}"


_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t.replace(",", "") for t in _TOKEN.findall(text.lower())]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.tokens = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = (sum(len(t) for t in self.tokens) / len(self.tokens)) if self.tokens else 0
        df = Counter()
        for toks in self.tokens:
            df.update(set(toks))
        n = len(self.tokens)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(t) for t in self.tokens]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tokens), dtype=np.float32)
        for i, (tf, toks) in enumerate(zip(self.tf, self.tokens)):
            dl = len(toks) or 1
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


class Collection:
    def __init__(self, name: str, chunks: list[Chunk], vectors: np.ndarray, meta: dict | None = None):
        if len(chunks) != len(vectors):
            raise ValueError(f"{name}: {len(chunks)} chunks but {len(vectors)} vectors")
        self.name = name
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.meta = meta or {}
        self._bm25 = None

    def search(self, query_vec: np.ndarray, k: int = 3, mode: str = "dense", query_text: str = "") -> list[Hit]:
        if not self.chunks:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        sims = self.vectors @ q
        k = min(k, len(self.chunks))
        if mode == "dense":
            order = np.argsort(-sims, kind="stable")[:k]
            return [Hit(self.chunks[i], float(sims[i]), r + 1) for r, i in enumerate(order)]
        if mode != "hybrid":
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if self._bm25 is None:
            self._bm25 = BM25([c.text for c in self.chunks])
        bm = self._bm25.scores(query_text)
        dense_rank = {int(i): r for r, i in enumerate(np.argsort(-sims, kind="stable"))}
        # only chunks that actually match a query term enter the keyword ranking
        bm_rank = {int(i): r for r, i in enumerate(i for i in np.argsort(-bm, kind="stable") if bm[i] > 0)}
        fused = {i: 1 / (60 + dense_rank[i] + 1) + (1 / (60 + bm_rank[i] + 1) if i in bm_rank else 0.0)
                 for i in range(len(self.chunks))}
        order = sorted(fused, key=lambda i: (-fused[i], dense_rank[i]))[:k]
        return [Hit(self.chunks[i], float(sims[i]), r + 1, float(bm[i])) for r, i in enumerate(order)]

    # persistence ---------------------------------------------------------- #
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / f"{self.name}.npy", self.vectors)
        (folder / f"{self.name}.json").write_text(
            json.dumps({"meta": self.meta, "chunks": [c.to_dict() for c in self.chunks]}, ensure_ascii=False),
            encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, name: str) -> "Collection | None":
        vec_path, json_path = folder / f"{name}.npy", folder / f"{name}.json"
        if not vec_path.exists() or not json_path.exists():
            return None
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            return cls(name, [Chunk.from_dict(c) for c in data["chunks"]], np.load(vec_path), data.get("meta"))
        except Exception:
            return None  # corrupted index: caller rebuilds it
