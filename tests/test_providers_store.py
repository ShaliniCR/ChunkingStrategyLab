import numpy as np
import pytest

from chunklab.cache import KVCache
from chunklab.chunkers import Chunk
from chunklab.providers import (ExtractiveChat, HashEmbedder, OllamaChat, OllamaEmbedder, ProviderError,
                                make_chat, make_embedder)
from chunklab.store import BM25, Collection, collection_name, tokenize

from conftest import FakeChat


def test_hash_embedder_deterministic_normalised_and_cached(tmp_path):
    cache = KVCache(tmp_path / "e.sqlite")
    e = HashEmbedder("hash-512", cache)
    a = e.embed(["The cap is $35,000.", "Leo runs the AV."])
    assert a.shape == (2, 512)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert e.api_calls == 1 and e.cache_hits == 0
    b = HashEmbedder("hash-512", cache).embed(["The cap is $35,000.", "Leo runs the AV."])
    assert np.allclose(a, b)
    e2 = HashEmbedder("hash-512", cache)
    e2.embed(["Leo runs the AV.", "Leo runs the AV."])
    assert e2.api_calls == 0 and e2.cache_hits == 2


def test_embed_empty_and_blank_text():
    e = HashEmbedder("hash-512")
    assert e.embed([]).shape[0] == 0
    assert e.embed([""]).shape == (1, 512)


def test_nomic_prefixes_are_applied():
    e = OllamaEmbedder("nomic-embed-text")
    assert e._prepare("x", "query") == "search_query: x"
    assert e._prepare("x", "document") == "search_document: x"


def test_unreachable_ollama_gives_a_clear_error():
    with pytest.raises(ProviderError, match="Cannot reach Ollama"):
        OllamaEmbedder("nomic-embed-text", url="http://127.0.0.1:9").embed(["hi"])
    with pytest.raises(ProviderError, match="Cannot reach Ollama"):
        OllamaChat("qwen2.5:3b", url="http://127.0.0.1:9").complete("hi")


@pytest.mark.parametrize("provider,env", [("openai", "OPENAI_API_KEY"), ("gemini", "GEMINI_API_KEY")])
def test_missing_api_key_is_reported(monkeypatch, provider, env):
    for k in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ProviderError, match=env):
        make_embedder(provider, "m")
    with pytest.raises(ProviderError, match=env):
        make_chat(provider, "m")


def test_unknown_providers():
    with pytest.raises(ProviderError):
        make_embedder("nope", "m")
    with pytest.raises(ProviderError):
        make_chat("nope", "m")


def test_chat_cache_keeps_original_usage(tmp_path):
    cache = KVCache(tmp_path / "llm.sqlite")
    c = FakeChat(["first reply"])
    c.cache = cache
    text, usage = c.complete("prompt")
    assert text == "first reply" and usage["cached"] is False and c.api_calls == 1
    c2 = FakeChat(["unused"])
    c2.cache = cache
    t2, u2 = c2.complete("prompt")
    assert t2 == "first reply" and u2["cached"] is True and c2.api_calls == 0
    assert u2["prompt_tokens"] == usage["prompt_tokens"]


def test_extractive_answers_and_refuses_chunking():
    chat = ExtractiveChat("extractive")
    prompt = ("Use ONLY the context below.\n\nContext:\nThe hotel rate is $300. Cats are nice.\n\n"
              "Question: What is the hotel rate?\nAnswer:")
    text, _ = chat.complete(prompt)
    assert "$300" in text
    with pytest.raises(ProviderError, match="cannot perform LLM-based chunking"):
        chat.complete("Split the document below into chunks.\nDocument:\nabc")


# ------------------------------------------------------------------------- store
def _collection(texts):
    e = HashEmbedder("hash-512")
    chunks = [Chunk(t, i) for i, t in enumerate(texts)]
    return Collection("d9_test", chunks, e.embed(texts)), e


def test_dense_search_ranks_and_scores():
    col, e = _collection(["dinner costs sixty dollars", "the ocean is blue and wide", "lunch costs thirty dollars"])
    hits = col.search(e.embed(["ocean blue"], "query")[0], k=3)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].chunk.text.startswith("the ocean")
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert len(col.search(e.embed(["x"])[0], k=10)) == 3  # k larger than the collection


def test_hybrid_search_uses_keywords():
    texts = ["meals are reimbursed daily", "the approval needs a vice president", "delta epsilon", "zeta eta"]
    vecs = np.array([[1, 0, 0], [0.8, 0.6, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)
    col = Collection("d9_h", [Chunk(t, i) for i, t in enumerate(texts)], vecs)
    q = np.array([1, 0, 0], dtype=np.float32)
    assert col.search(q, k=1)[0].chunk.index == 0  # dense alone prefers chunk 0
    hits = col.search(q, k=2, mode="hybrid", query_text="vice president approval")
    assert hits[0].chunk.index == 1 and hits[0].bm25 > 0  # keyword match lifts chunk 1
    assert hits[0].score == pytest.approx(0.8)  # the reported score is still cosine similarity
    with pytest.raises(ValueError):
        col.search(q, k=1, mode="sparse")


def test_empty_collection_and_mismatch():
    assert Collection("x", [], np.zeros((0, 4))).search(np.ones(4), 3) == []
    with pytest.raises(ValueError):
        Collection("x", [Chunk("a")], np.zeros((2, 4)))


def test_collection_roundtrip_and_corruption(tmp_path):
    col, _ = _collection(["one", "two"])
    col.save(tmp_path)
    loaded = Collection.load(tmp_path, "d9_test")
    assert [c.text for c in loaded.chunks] == ["one", "two"]
    assert np.allclose(loaded.vectors, col.vectors)
    (tmp_path / "d9_test.json").write_text("{broken", encoding="utf-8")
    assert Collection.load(tmp_path, "d9_test") is None
    assert Collection.load(tmp_path, "missing") is None


def test_collection_name_and_tokenize():
    assert collection_name("D2", "semantic") == "d2_semantic"
    assert tokenize("The cap is $35,000 (not 30,000).") == ["the", "cap", "is", "35000", "not", "30000"]
    assert BM25(["a b", "c"]).scores("a").tolist()[1] == 0


def _fake_anthropic(stop_reason="end_turn"):
    from types import SimpleNamespace as NS
    from chunklab.providers import AnthropicChat

    calls = []

    class Messages:
        def create(self, **kw):
            calls.append(kw)
            return NS(stop_reason=stop_reason, content=[NS(type="thinking", thinking=""), NS(type="text", text="ok")],
                      usage=NS(input_tokens=5, output_tokens=2))

    chat = AnthropicChat.__new__(AnthropicChat)
    chat.model, chat.temperature, chat.max_tokens = "claude-haiku-5-5", 0.0, 100
    chat.client = NS(messages=Messages())
    return chat, calls


def test_anthropic_request_sends_no_sampling_params():
    chat, calls = _fake_anthropic()
    text, usage = chat._complete("hi")
    assert text == "ok" and usage == {"prompt_tokens": 5, "completion_tokens": 2}
    assert not {"temperature", "top_p", "top_k"} & set(calls[0])
    assert calls[0]["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_anthropic_bad_stop_reasons_raise(reason):
    from chunklab.providers import ProviderError

    chat, _ = _fake_anthropic(reason)
    with pytest.raises(ProviderError):
        chat._complete("hi")
