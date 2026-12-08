import json

import pytest

from chunklab import chunkers as ck


# ------------------------------------------------------------------ fixed-size
def test_fixed_windows_and_overlap(docs):
    text = docs["D1"].text.strip()
    chunks = ck.fixed_size_chunks(text, 400, 80)
    assert all(len(c.text) <= 400 for c in chunks)
    starts = [c.meta["start"] for c in chunks]
    assert starts == list(range(0, starts[-1] + 1, 320))
    assert chunks[-1].meta["end"] == len(text), "the tail of the document must be covered"
    for a, b in zip(chunks, chunks[1:]):
        assert text[b.meta["start"]:a.meta["end"]] == text[a.meta["end"] - 80:a.meta["end"]]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1), (100, 150)])
def test_fixed_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        ck.fixed_size_chunks("abc", size, overlap)


def test_fixed_edge_cases():
    assert ck.fixed_size_chunks("   ", 10, 2) == []
    assert [c.text for c in ck.fixed_size_chunks("short", 400, 80)] == ["short"]


# ------------------------------------------------------------------- recursive
def test_recursive_respects_size_and_sentences(docs):
    d3 = docs["D3"]
    chunks = ck.recursive_chunks(d3.text, 500, 50)
    assert all(len(c.text) <= 500 for c in chunks)
    joined = [c.text for c in chunks]
    # every sentence of the mega-paragraphs survives whole inside one chunk
    for block in d3.blocks:
        if len(block.text) > 1000:
            for sentence in ck.split_sentences(block.text):
                if len(sentence) < 450:
                    assert any(sentence in c for c in joined), sentence[:60]
    uv = next(c for c in joined if "ultraviolet disinfection system" in c)
    assert "4.2 million dollars" in uv and "March 2025" in uv


def test_recursive_keeps_short_paragraphs_and_bullets_whole(docs):
    chunks = [c.text for c in ck.recursive_chunks(docs["D3"].text, 500, 50)]
    assert any("• Lead: 90th percentile 4.6 parts per billion (action level 15 parts per billion)." in c
               for c in chunks)


def test_recursive_pathological_input():
    text = "x" * 2000  # no separator at all
    chunks = ck.recursive_chunks(text, 300, 30)
    assert all(len(c.text) <= 300 for c in chunks)
    assert sum(len(c.text) for c in chunks) >= 2000


def test_recursive_rejects_bad_params():
    with pytest.raises(ValueError):
        ck.recursive_chunks("abc", 10, 10)


# --------------------------------------------------------------------- sentences
def test_sentence_splitting_handles_abbreviations_and_fragments():
    text = "Mrs. Rusk bought eggs at 4 pence. Dr. Smith agreed. 6. Contact\nQuestions about this report go here."
    s = ck.split_sentences(text)
    assert s[0] == "Mrs. Rusk bought eggs at 4 pence."
    assert s[1] == "Dr. Smith agreed."
    assert s[2].startswith("6. Contact") and len(s) == 3


def test_sentence_splitting_d1_dates():
    s = ck.split_sentences("A pair of curlews called over the bog until dusk. 4 June. Rain from dawn and no let-up.")
    assert s == ["A pair of curlews called over the bog until dusk.", "4 June. Rain from dawn and no let-up."]


# ---------------------------------------------------------------------- semantic
def test_semantic_breaks_at_topic_shift(topic_embed):
    text = ("I like apple pie. An apple a day is good. Apple trees bloom in spring. "
            "The engine roared loudly. An engine needs oil. The engine overheated. "
            "The ocean was calm. Ocean waves are blue. We swam in the ocean.")
    chunks = ck.semantic_chunks(text, topic_embed, percentile=70, max_chars=1500, buffer=0)
    assert len(chunks) == 3
    assert "apple" in chunks[0].text.lower() and "engine" not in chunks[0].text.lower()
    assert "ocean" in chunks[2].text.lower() and "engine" not in chunks[2].text.lower()


def test_semantic_max_chars_cap(topic_embed):
    text = " ".join(f"Apple sentence number {i} is right here." for i in range(80))
    chunks = ck.semantic_chunks(text, topic_embed, percentile=95, max_chars=300, buffer=1)
    assert all(len(c.text) <= 300 for c in chunks)
    assert sum(len(c.text) for c in chunks) >= len(text) - len(chunks)


def test_semantic_trivial_inputs(topic_embed):
    assert ck.semantic_chunks("", topic_embed) == []
    assert [c.text for c in ck.semantic_chunks("One apple sentence only.", topic_embed)] == ["One apple sentence only."]


# --------------------------------------------------------------------- structure
def test_structure_keeps_heading_with_text(docs):
    chunks = ck.structure_chunks(docs["D4"])
    meals = next(c.text for c in chunks if "5.2 International Meals" in c.text)
    assert meals.startswith("5. Meals and Per Diem > 5.2 International Meals")
    assert "$110" in meals and "$75" not in meals
    flights = next(c.text for c in chunks if "3.2 International Flights" in c.text)
    assert "exceeds 12 hours" in flights
    # parent headings with no body of their own do not become empty chunks
    assert not any(c.text.strip() == "5. Meals and Per Diem" for c in chunks)
    assert len(chunks) == 1 + 1 + 13 + 2  # preamble, 1., thirteen sub-sections, 8. and 9.


def test_structure_one_chunk_without_headings(docs):
    for d in ("D1", "D2", "D5"):
        chunks = ck.structure_chunks(docs[d])
        assert len(chunks) == 1, d
        assert len(chunks[0].text) >= docs[d].char_count - 5


def test_structure_d3_sections(docs):
    chunks = ck.structure_chunks(docs["D3"])
    assert len(chunks) == 7
    monitoring = next(c.text for c in chunks if c.text.startswith("3. Monitoring Results"))
    assert monitoring.count("•") == 5


def test_structure_recursive_splits_long_sections(docs):
    chunks = ck.structure_recursive_chunks(docs["D3"], 500, 50)
    assert all(len(c.text) <= 500 for c in chunks)
    treatment = [c.text for c in chunks if "Source Water and Treatment" in c.text]
    assert len(treatment) >= 3 and all(t.startswith("2. Source Water and Treatment") for t in treatment)


# --------------------------------------------------------------------------- llm
@pytest.mark.parametrize("raw,expected", [
    ('["a", "b"]', ["a", "b"]),
    ('```json\n["a", "b"]\n```', ["a", "b"]),
    ('Here are the chunks:\n["a", "b",]', ["a", "b"]),
    ('[{"text": "a"}, {"chunk": "b"}, 3]', ["a", "b"]),
    ('{"chunks": ["a"]}', ["a"]),
])
def test_parse_llm_chunks_variants(raw, expected):
    assert ck.parse_llm_chunks(raw) == expected


@pytest.mark.parametrize("raw", ["", "no json here", "[]", '["", "  "]', "[unclosed"])
def test_parse_llm_chunks_failures(raw):
    with pytest.raises(ck.LLMChunkingError):
        ck.parse_llm_chunks(raw)


def test_llm_chunks_retries_once_then_succeeds(docs):
    calls = []

    def complete(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return "Sorry, I cannot.", {"prompt_tokens": 10, "completion_tokens": 3}
        return json.dumps([docs["D5"].text]), {"prompt_tokens": 11, "completion_tokens": 5}

    chunks, usage = ck.llm_chunks(docs["D5"], complete, "v2")
    assert "".join(c.text for c in chunks).replace(" ", "") .startswith(docs["D5"].text[:50].replace(" ", ""))
    assert usage["llm_calls"] == 2 and usage["prompt_tokens"] == 21 and usage["completion_tokens"] == 8
    assert "Return ONLY the JSON array" in calls[1]
    assert docs["D5"].markdown in calls[0]


def test_llm_chunks_gives_up_after_three_failures(docs):
    with pytest.raises(ck.LLMChunkingError, match="after 3 attempts"):
        ck.llm_chunks(docs["D1"], lambda p: ("nope", {}), "v1")


def test_prompt_v1_is_the_assignment_prompt_verbatim():
    assert ck.LLM_PROMPT_V1.startswith("Split the document below into chunks for a retrieval system. Rules:")
    assert "6. Do not invent facts. Copy numbers exactly." in ck.LLM_PROMPT_V1
    assert ck.LLM_PROMPT_V1.endswith("Document:\n{document_text}")


def test_numbers_not_in_source():
    src = "The cap is $35,000 and dates are 25-26 September."
    assert ck.numbers_not_in_source(["cap $35000 on 26-27 September"], src) == ["27"]


def test_llm_chunks_rejects_heading_only_output_then_accepts_full(docs):
    """Regression: a model once returned only D4's headings with no body text."""
    d4 = docs["D4"]
    headings_only = json.dumps([f"# Policy\n## {h}" for h in ("1. Purpose", "2.1 Domestic", "2.2 International")])
    calls = []

    def complete(prompt):
        calls.append(prompt)
        out = headings_only if len(calls) == 1 else json.dumps([d4.text])
        return out, {"prompt_tokens": 1, "completion_tokens": 1}

    chunks, usage = ck.llm_chunks(d4, complete, "v2")
    assert usage["llm_calls"] == 2 and usage["number_coverage"] >= ck.MIN_NUMBER_COVERAGE
    assert "left out most of the document" in calls[1]


def test_llm_chunks_fails_loudly_when_content_keeps_being_dropped(docs):
    with pytest.raises(ck.LLMChunkingError, match="kept only"):
        ck.llm_chunks(docs["D4"], lambda p: (json.dumps(["# Policy\n## 1. Purpose"]), {}), "v2")


def test_number_coverage():
    src = "Caps: 35,000 and 120 and 9,000 and 60 and 14 days."
    assert ck.number_coverage(["35,000 120 9000 60 14"], src) == 1.0
    assert ck.number_coverage(["35,000"], src) == 0.2
    assert ck.number_coverage(["x"], "only 1 and 2") is None
