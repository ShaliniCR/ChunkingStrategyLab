"""Orchestration: documents -> chunk sets -> collections -> retrieval -> answers.

Everything except the chunking strategy is held fixed: the same embedder,
store, top-k, chat model, temperature and answer prompt serve all chunk sets.
Chunk sets and indexes are persisted under the workspace keyed by their
parameters, so a rerun never pays twice and never mixes settings.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import chunkers as ck
from .cache import KVCache, make_key
from .config import ALL_STRATEGIES, QUESTIONS_PATH, Settings, workspace_dir
from .pdf_parse import ParsedDoc, parse_pdf
from .providers import ChatModel, Embedder, make_chat, make_embedder
from .store import Collection, Hit, collection_name

MAX_DOCS = 5

ANSWER_PROMPT = """You are answering questions about a single document. Use ONLY the context below. If the context does not contain the answer, say "Not found in the retrieved context." Quote numbers exactly as written.

Context:
{retrieved_chunks}

Question: {question}
Answer:"""


def format_context(hits: list[Hit]) -> str:
    return "\n\n---\n\n".join(h.chunk.text for h in hits)


def load_questions(path: Path = QUESTIONS_PATH) -> dict[str, list[dict]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class ChunkSet:
    doc_id: str
    strategy: str
    chunks: list[ck.Chunk]
    cost: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    @property
    def lengths(self) -> list[int]:
        return [len(c.text) for c in self.chunks]

    def summary(self) -> dict:
        lens = self.lengths
        return {
            "doc_id": self.doc_id,
            "strategy": self.strategy,
            "n_chunks": len(lens),
            "avg_chars": round(sum(lens) / len(lens), 1) if lens else 0,
            "max_chars": max(lens) if lens else 0,
            "min_chars": min(lens) if lens else 0,
            **{k: v for k, v in self.cost.items() if k != "numbers_not_in_source"},
        }

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "strategy": self.strategy, "params": self.params,
                "cost": self.cost, "chunks": [c.to_dict() for c in self.chunks]}

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkSet":
        return cls(d["doc_id"], d["strategy"], [ck.Chunk.from_dict(c) for c in d["chunks"]],
                   d.get("cost", {}), d.get("params", {}))


class Lab:
    def __init__(self, settings: Settings | None = None, workspace: Path | str | None = None,
                 embedder: Embedder | None = None, chat: ChatModel | None = None):
        self.settings = settings or Settings.from_env()
        self.ws = Path(workspace or workspace_dir())
        for sub in ("cache", "chunks", "indexes", "docs", "results"):
            (self.ws / sub).mkdir(parents=True, exist_ok=True)
        self.embed_cache = KVCache(self.ws / "cache" / "embeddings.sqlite")
        self.llm_cache = KVCache(self.ws / "cache" / "llm.sqlite")
        self._embedder = embedder
        self._chat = chat
        self.docs: dict[str, ParsedDoc] = {}
        self._collections: dict[str, Collection] = {}

    # ------------------------------------------------------------------ models
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            s = self.settings
            self._embedder = make_embedder(s.embed_provider, s.embed_model, self.embed_cache, s.ollama_url)
        return self._embedder

    @property
    def chat(self) -> ChatModel:
        if self._chat is None:
            s = self.settings
            self._chat = make_chat(s.chat_provider, s.chat_model, s.temperature, self.llm_cache,
                                   s.llm_max_output_tokens, s.ollama_url)
        return self._chat

    # --------------------------------------------------------------- documents
    def add_pdfs(self, files: list[tuple[str, bytes]], replace: bool = True) -> list[ParsedDoc]:
        """files: (name, bytes). Accepts up to five PDFs in one go (F1)."""
        if len(files) > MAX_DOCS:
            raise ValueError(f"Upload at most {MAX_DOCS} PDFs at a time (got {len(files)}).")
        if replace:
            self.docs.clear()
            for p in (self.ws / "docs").glob("*.pdf"):
                p.unlink()
        parsed = []
        for name, data in files:
            doc = parse_pdf(data, name)
            if not doc.text.strip():
                raise ValueError(f"{name}: no extractable text (scanned image PDF?). OCR it first.")
            parsed.append(doc)
        if len(self.docs) + len(parsed) > MAX_DOCS and not replace:
            raise ValueError(f"The lab holds at most {MAX_DOCS} documents.")
        pairs = list(zip(parsed, [data for _, data in files]))
        # files named DocN_... claim their number first; the rest fill free slots
        for doc, data in sorted(pairs, key=lambda p: p[0].doc_id == ""):
            self._register(doc, data)
        return parsed

    def _register(self, doc: ParsedDoc, data: bytes) -> None:
        # D-number from the file name (Doc3_... -> D3); otherwise next free slot.
        same = [k for k, d in self.docs.items() if d.name == doc.name]
        for k in same:
            del self.docs[k]
        if not doc.doc_id or doc.doc_id in self.docs:
            n = 1
            while f"D{n}" in self.docs:
                n += 1
            doc.doc_id = f"D{n}"
        self.docs[doc.doc_id] = doc
        (self.ws / "docs" / f"{doc.doc_id}__{Path(doc.name).name}").write_bytes(data)

    def load_saved_docs(self) -> list[ParsedDoc]:
        for path in sorted((self.ws / "docs").glob("*.pdf")):
            doc_id, _, name = path.name.partition("__")
            if doc_id in self.docs:
                continue
            try:
                doc = parse_pdf(path, name or path.name)
            except ValueError:
                continue
            doc.doc_id = doc_id
            self.docs[doc_id] = doc
        return list(self.docs.values())

    def sync_saved_docs(self) -> None:
        """Match the in-memory documents to those saved in the workspace."""
        saved = {p.name.partition("__")[0]: p.name.partition("__")[2] for p in (self.ws / "docs").glob("*.pdf")}
        current = {k: d.name for k, d in self.docs.items()}
        if saved != current:
            self.docs.clear()
            self.load_saved_docs()

    def load_sample_pdfs(self, folder: Path) -> list[ParsedDoc]:
        files = [(p.name, p.read_bytes()) for p in sorted(Path(folder).glob("*.pdf"))][:MAX_DOCS]
        if not files:
            raise FileNotFoundError(f"No PDFs found in {folder}")
        return self.add_pdfs(files)

    def doc(self, doc_id: str) -> ParsedDoc:
        if doc_id not in self.docs:
            raise KeyError(f"Unknown document {doc_id}. Loaded: {sorted(self.docs)}")
        return self.docs[doc_id]

    # ---------------------------------------------------------------- chunking
    def _chunk_key(self, doc: ParsedDoc, strategy: str) -> str:
        # For LLM chunking the key also covers the output checks, so a chunk set
        # accepted under weaker checks is rebuilt instead of reused.
        llm = (ck.LLM_PROMPTS[self.settings.llm_prompt_version], ck.MIN_NUMBER_COVERAGE, ck.LLM_ATTEMPTS)             if strategy == "llm" else ("",)
        return make_key(doc.sha256, strategy, json.dumps(self.settings.strategy_params(strategy), sort_keys=True),
                        *llm, "v3")[:16]

    def _chunk_path(self, doc: ParsedDoc, strategy: str) -> Path:
        return self.ws / "chunks" / f"{doc.doc_id.lower()}_{strategy}_{self._chunk_key(doc, strategy)}.json"

    def chunk(self, doc_id: str, strategy: str, force: bool = False) -> ChunkSet:
        if strategy not in ALL_STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy}")
        doc = self.doc(doc_id)
        path = self._chunk_path(doc, strategy)
        if path.exists() and not force:
            try:
                return ChunkSet.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                pass  # corrupted cache file: recompute
        s = self.settings
        cost = {"seconds": 0.0, "embedding_inputs": 0, "embedding_api_calls": 0, "llm_calls": 0,
                "prompt_tokens": 0, "completion_tokens": 0}
        t0 = time.perf_counter()
        if strategy == "fixed":
            chunks = ck.fixed_size_chunks(doc.text, s.fixed_size, s.fixed_overlap)
        elif strategy == "recursive":
            chunks = ck.recursive_chunks(doc.text, s.recursive_size, s.recursive_overlap, s.recursive_separators)
        elif strategy == "structure":
            chunks = ck.structure_chunks(doc)
        elif strategy == "structure_recursive":
            chunks = ck.structure_recursive_chunks(doc, s.recursive_size, s.recursive_overlap)
        elif strategy == "semantic":
            emb = self.embedder
            calls_before = emb.api_calls

            def embed_fn(texts):
                cost["embedding_inputs"] += len(texts)
                return emb.embed(texts, "document")

            chunks = ck.semantic_chunks(doc.text, embed_fn, s.semantic_percentile, s.semantic_max_chars,
                                        s.semantic_buffer)
            cost["embedding_api_calls"] = emb.api_calls - calls_before
        else:  # llm
            chunks, usage = ck.llm_chunks(doc, self.chat.complete, s.llm_prompt_version)
            cost.update({k: usage[k] for k in ("llm_calls", "prompt_tokens", "completion_tokens")})
            cost["numbers_not_in_source"] = usage.get("numbers_not_in_source", [])
        cost["seconds"] = round(time.perf_counter() - t0, 3)
        cost["computed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cs = ChunkSet(doc.doc_id, strategy, chunks, cost, s.strategy_params(strategy))
        path.write_text(json.dumps(cs.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return cs

    def cached_chunk_set(self, doc_id: str, strategy: str) -> ChunkSet | None:
        doc = self.doc(doc_id)
        path = self._chunk_path(doc, strategy)
        if not path.exists():
            return None
        try:
            return ChunkSet.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            return None

    # ---------------------------------------------------------------- indexing
    def _index_key(self, doc: ParsedDoc, strategy: str) -> str:
        s = self.settings
        return make_key(self._chunk_key(doc, strategy), s.embed_provider, s.embed_model)[:16]

    def index(self, doc_id: str, strategy: str) -> Collection:
        doc = self.doc(doc_id)
        name = collection_name(doc.doc_id, strategy)
        key = self._index_key(doc, strategy)
        mem_key = f"{name}:{key}"
        if mem_key in self._collections:
            return self._collections[mem_key]
        folder = self.ws / "indexes" / key
        col = Collection.load(folder, name)
        if col is None:
            cs = self.chunk(doc_id, strategy)
            t0 = time.perf_counter()
            vectors = self.embedder.embed([c.text for c in cs.chunks], "document")
            meta = {"doc_id": doc.doc_id, "strategy": strategy, "embed_model": self.settings.embed_model,
                    "embedding_inputs": len(cs.chunks), "seconds": round(time.perf_counter() - t0, 3)}
            col = Collection(name, cs.chunks, vectors, meta)
            col.save(folder)
        self._collections[mem_key] = col
        return col

    # ------------------------------------------------------- retrieval + answer
    def retrieve(self, doc_id: str, strategy: str, question: str) -> list[Hit]:
        if not question.strip():
            raise ValueError("The question is empty.")
        col = self.index(doc_id, strategy)
        qvec = self.embedder.embed([question], "query")[0]
        return col.search(qvec, self.settings.top_k, self.settings.retrieval_mode, question)

    def answer(self, doc_id: str, strategy: str, question: str) -> dict:
        t0 = time.perf_counter()
        hits = self.retrieve(doc_id, strategy, question)
        prompt = ANSWER_PROMPT.replace("{retrieved_chunks}", format_context(hits)).replace("{question}", question)
        text, usage = self.chat.complete(prompt)
        return {
            "doc_id": doc_id,
            "strategy": strategy,
            "question": question,
            "answer": text.strip(),
            "hits": hits,
            "usage": usage,
            "seconds": round(time.perf_counter() - t0, 3),
        }
