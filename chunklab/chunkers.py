"""The five chunking strategies (plus the structure + recursive stretch variant).

All sizes are in characters. Each function returns a list of ``Chunk`` objects;
cost accounting (time, embedding calls, LLM calls/tokens) is done by the caller
in ``pipeline.py`` so every strategy is measured the same way.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from .pdf_parse import ParsedDoc


@dataclass
class Chunk:
    text: str
    index: int = 0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"text": self.text, "index": self.index, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(text=d["text"], index=d.get("index", 0), meta=d.get("meta", {}))


def _finalise(texts: list[str], metas: list[dict] | None = None) -> list[Chunk]:
    out: list[Chunk] = []
    metas = metas or [{} for _ in texts]
    for text, meta in zip(texts, metas):
        text = text.strip()
        if text:
            out.append(Chunk(text=text, index=len(out), meta=meta))
    return out


# --------------------------------------------------------------------------- #
# 1. Fixed-size
# --------------------------------------------------------------------------- #
def fixed_size_chunks(text: str, size: int = 400, overlap: int = 80) -> list[Chunk]:
    """Character windows of ``size`` with ``overlap`` characters shared by neighbours."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    text = text.strip()
    if not text:
        return []
    step = size - overlap
    texts, metas = [], []
    start = 0
    while True:
        end = min(start + size, len(text))
        texts.append(text[start:end])
        metas.append({"start": start, "end": end})
        if end >= len(text):
            break
        start += step
    return _finalise(texts, metas)


# --------------------------------------------------------------------------- #
# 3. Recursive (LangChain RecursiveCharacterTextSplitter semantics)
# --------------------------------------------------------------------------- #
def _split_keep_separator(text: str, sep: str) -> list[str]:
    if sep == "":
        return list(text)
    parts = text.split(sep)
    pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
    return [p for p in pieces if p]


def _merge_pieces(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    total = 0
    for piece in pieces:
        if current and total + len(piece) > size:
            chunks.append("".join(current))
            # keep a tail of whole pieces (<= overlap chars) as the overlap
            while current and (total > overlap or total + len(piece) > size):
                total -= len(current[0])
                current.pop(0)
        current.append(piece)
        total += len(piece)
    if current:
        chunks.append("".join(current))
    return chunks


def _recursive_split(text: str, size: int, overlap: int, separators: list[str]) -> list[str]:
    separator, remaining = separators[-1], []
    for i, sep in enumerate(separators):
        if sep == "" or sep in text:
            separator, remaining = sep, separators[i + 1 :]
            break
    pieces = _split_keep_separator(text, separator)
    out: list[str] = []
    good: list[str] = []
    for piece in pieces:
        if len(piece) <= size:
            good.append(piece)
            continue
        if good:
            out.extend(_merge_pieces(good, size, overlap))
            good = []
        if remaining:
            out.extend(_recursive_split(piece, size, overlap, remaining))
        else:  # no separator left: hard cut
            out.extend(piece[i : i + size] for i in range(0, len(piece), size - overlap or size))
    if good:
        out.extend(_merge_pieces(good, size, overlap))
    return out


def recursive_chunks(
    text: str,
    size: int = 500,
    overlap: int = 50,
    separators: list[str] | None = None,
) -> list[Chunk]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    separators = list(separators or ["\n\n", "\n", ". ", " "])
    if separators[-1] != "":
        separators.append("")  # guaranteed termination for pathological input
    text = text.strip()
    if not text:
        return []
    return _finalise(_recursive_split(text, size, overlap, separators))


# --------------------------------------------------------------------------- #
# Sentence splitting (used by semantic chunking)
# --------------------------------------------------------------------------- #
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "no", "vs", "etc", "e.g", "i.e",
    "approx", "inc", "ltd", "co", "fig", "jan", "feb", "mar", "apr", "jun", "jul",
    "aug", "sep", "sept", "oct", "nov", "dec",
}
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9>•])")


def split_sentences(text: str) -> list[str]:
    """Split into sentences; paragraph and line breaks are always boundaries."""
    sentences: list[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        start = 0
        for m in _SENTENCE_END.finditer(block):
            candidate = block[start : m.start()]
            last_word = re.findall(r"([A-Za-z.]+)\.?$", candidate.rstrip("\"')]"))
            word = last_word[0].rstrip(".").lower() if last_word else ""
            if word in _ABBREVIATIONS or re.fullmatch(r"[A-Z]", word.upper()) and len(word) == 1:
                continue  # "Mrs. Rusk", initials such as "J. Smith"
            sentences.append(block[start : m.end()].strip())
            start = m.end()
        tail = block[start:].strip()
        if tail:
            sentences.append(tail)
    return _merge_fragments(sentences)


def _merge_fragments(sentences: list[str], min_chars: int = 15) -> list[str]:
    """Attach fragments such as "6." or "3 June." to the following sentence."""
    out: list[str] = []
    carry = ""
    for s in sentences:
        s = (carry + " " + s).strip() if carry else s
        if len(s) < min_chars:
            carry = s
            continue
        carry = ""
        out.append(s)
    if carry:
        if out:
            out[-1] = out[-1] + " " + carry
        else:
            out.append(carry)
    return out


# --------------------------------------------------------------------------- #
# 2. Semantic
# --------------------------------------------------------------------------- #
def semantic_chunks(
    text: str,
    embed_fn,
    percentile: float = 90.0,
    max_chars: int = 1500,
    buffer: int = 1,
) -> list[Chunk]:
    """Break where the cosine distance between neighbouring sentences is above
    the given percentile; split any group longer than ``max_chars`` at its
    largest internal distance (so the size cap also respects meaning).

    ``embed_fn(list[str]) -> np.ndarray`` (L2-normalised rows).
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    if len(sentences) == 1:
        return _cap_groups([[sentences[0]]], [], max_chars)
    # Combine each sentence with its neighbours before embedding (LangChain
    # SemanticChunker's buffer) so that one short sentence does not cause noise.
    windows = []
    for i in range(len(sentences)):
        lo, hi = max(0, i - buffer), min(len(sentences), i + buffer + 1)
        windows.append(" ".join(sentences[lo:hi]))
    vectors = np.asarray(embed_fn(windows), dtype=np.float32)
    sims = np.sum(vectors[:-1] * vectors[1:], axis=1)
    distances = 1.0 - sims
    threshold = float(np.percentile(distances, percentile))
    groups: list[list[str]] = [[sentences[0]]]
    group_distances: list[list[float]] = [[]]
    for i, dist in enumerate(distances, start=1):
        if dist > threshold:
            groups.append([sentences[i]])
            group_distances.append([])
        else:
            groups[-1].append(sentences[i])
            group_distances[-1].append(float(dist))
    chunks_text: list[str] = []
    metas: list[dict] = []
    for g, d in zip(groups, group_distances):
        for piece in _cap_group(g, d, max_chars):
            chunks_text.append(piece)
            metas.append({"threshold": round(threshold, 4)})
    return _finalise(chunks_text, metas)


def _cap_group(sentences: list[str], distances: list[float], max_chars: int) -> list[str]:
    joined = " ".join(sentences)
    if len(joined) <= max_chars or len(sentences) == 1:
        if len(joined) > max_chars:  # one giant sentence: fall back to recursive
            return [c.text for c in recursive_chunks(joined, max_chars, 0)]
        return [joined]
    cut = int(np.argmax(distances)) + 1  # split after the least similar pair
    return _cap_group(sentences[:cut], distances[: cut - 1], max_chars) + _cap_group(
        sentences[cut:], distances[cut:], max_chars
    )


def _cap_groups(groups, distances, max_chars):
    texts = []
    for g in groups:
        texts.extend(_cap_group(g, [0.0] * (len(g) - 1), max_chars))
    return _finalise(texts)


# --------------------------------------------------------------------------- #
# 4. Document structure-based
# --------------------------------------------------------------------------- #
def structure_sections(doc: ParsedDoc) -> list[dict]:
    """Group blocks into sections: each heading starts a section that runs to
    the next heading. Parent headings are kept as a breadcrumb so that
    '5.2 International Meals' also carries '5. Meals and Per Diem'."""
    sections: list[dict] = []
    stack: list[tuple[int, str]] = []  # (level, heading text)
    current = {"path": [], "body": []}
    title = ""
    for block in doc.blocks:
        if block.kind == "title":
            title = block.text if not title else title + " " + block.text
            continue
        if block.kind == "heading":
            if current["body"] or current["path"]:
                sections.append(current)
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text))
            current = {"path": [h for _, h in stack], "body": []}
            continue
        current["body"].append(block.text)
    if current["body"] or current["path"]:
        sections.append(current)
    for s in sections:
        s["title"] = title
    # A heading immediately followed by a sub-heading has no body of its own:
    # its text already travels in the child breadcrumb, so drop the empty one.
    return [s for s in sections if s["body"] or not _has_child(s, sections)]


def _has_child(section: dict, sections: list[dict]) -> bool:
    path = section["path"]
    return any(len(o["path"]) > len(path) and o["path"][: len(path)] == path for o in sections)


def _section_text(section: dict, include_title_when_no_path: bool = True) -> str:
    parts = []
    if section["path"]:
        parts.append(" > ".join(section["path"]))
    elif include_title_when_no_path and section.get("title"):
        parts.append(section["title"])
    parts.extend(section["body"])
    return "\n\n".join(parts)


def structure_chunks(doc: ParsedDoc) -> list[Chunk]:
    """One chunk per section, heading kept with its text, no size cap."""
    sections = structure_sections(doc)
    texts = [_section_text(s) for s in sections]
    metas = [{"heading": " > ".join(s["path"]) or "(no heading)"} for s in sections]
    return _finalise(texts, metas)


def structure_recursive_chunks(doc: ParsedDoc, size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Stretch goal: split by headings first, then recursively split any section
    over the size limit, repeating the heading breadcrumb on every piece."""
    texts, metas = [], []
    for s in structure_sections(doc):
        header = " > ".join(s["path"]) or s.get("title", "")
        body = "\n\n".join(s["body"])
        full = _section_text(s)
        if len(full) <= size or not body:
            texts.append(full)
            metas.append({"heading": header or "(no heading)"})
            continue
        budget = max(size - len(header) - 2, size // 2)
        for piece in recursive_chunks(body, budget, min(overlap, budget - 1)):
            texts.append(f"{header}\n\n{piece.text}" if header else piece.text)
            metas.append({"heading": header or "(no heading)"})
    return _finalise(texts, metas)


# --------------------------------------------------------------------------- #
# 5. LLM-based
# --------------------------------------------------------------------------- #
LLM_PROMPT_V1 = """Split the document below into chunks for a retrieval system. Rules:
1. Each chunk must be self-contained: replace pronouns and vague references ("the second option", "it") with the specific names they refer to.
2. Keep each chunk to a single idea, 300-600 characters.
3. Keep section headings or dates with the text they apply to.
4. Remove repeated boilerplate such as signatures, disclaimers and quoted duplicates.
5. If a later statement updates or corrects an earlier one, write a chunk that states the latest value and notes what it replaced.
6. Do not invent facts. Copy numbers exactly.
Return a JSON array of strings and nothing else.

Document:
{document_text}"""

# v2: the assignment prompt plus four reported changes (see README, "LLM prompt changes").
LLM_PROMPT_V2 = """Split the document below into chunks for a retrieval system. Rules:
1. Each chunk must be self-contained: replace pronouns and vague references ("the second option", "it") with the specific names they refer to.
2. Keep each chunk to a single idea, 300-600 characters.
3. Keep section headings or dates with the text they apply to. Lines starting with # are the document's own headings: start each chunk with the full text of the heading it falls under, exactly as written. If the document has no such headings, do not add any.
4. Remove repeated boilerplate such as signatures, disclaimers and quoted duplicates.
5. If a later statement updates or corrects an earlier one, write a chunk that states the latest value and notes what it replaced. Messages may be listed newest first: use their dates to decide which statement is the latest. When a change is described relatively (for example "one day later"), also state the resulting value explicitly.
6. Do not invent facts. Copy numbers exactly.
7. Cover every fact in the document; do not summarise lists away.
8. Rewrite rather than copy when the source is conversational: drop header lines such as From/Sent/To/Subject, and write each chunk as plain statements that name who said or decided what, and when.
Return a JSON array of strings and nothing else.

Document:
{document_text}"""

LLM_PROMPTS = {"v1": LLM_PROMPT_V1, "v2": LLM_PROMPT_V2}


class LLMChunkingError(RuntimeError):
    pass


def parse_llm_chunks(raw: str) -> list[str]:
    """Parse the model's reply into a list of strings, tolerating code fences,
    leading prose, objects instead of strings and trailing commas."""
    if raw is None:
        raise LLMChunkingError("Empty response from the LLM")
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        raise LLMChunkingError("The LLM response does not contain a JSON array")
    candidate = text[start : end + 1]
    data = None
    for attempt in (candidate, re.sub(r",\s*([\]}])", r"\1", candidate)):
        try:
            data = json.loads(attempt)
            break
        except json.JSONDecodeError:
            continue
    if data is None:
        raise LLMChunkingError("The LLM response is not valid JSON")
    if isinstance(data, dict):
        data = data.get("chunks", [])
    out = []
    for item in data:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            value = item.get("text") or item.get("chunk") or item.get("content")
            if isinstance(value, str):
                out.append(value)
    out = [o.strip() for o in out if isinstance(o, str) and o.strip()]
    if not out:
        raise LLMChunkingError("The LLM returned no usable chunks")
    return out


_NUMBER = re.compile(r"\d[\d,.:]*\d|\d")


def numbers_not_in_source(chunks: list[str], source: str) -> list[str]:
    """Numbers that appear in LLM chunks but nowhere verbatim in the source.
    A cheap check for the 'copy numbers exactly' rule (derived values such as
    a moved date are legitimate but are listed too, for the evaluator to judge)."""
    def norm(s):
        return s.replace(",", "").rstrip(".:")

    src = {norm(n) for n in _NUMBER.findall(source)}
    missing = []
    for chunk in chunks:
        for n in _NUMBER.findall(chunk):
            if norm(n) not in src and n not in missing:
                missing.append(n)
    return missing


MIN_NUMBER_COVERAGE = 0.8
LLM_ATTEMPTS = 3
_JSON_REMINDER = "\n\nReturn ONLY the JSON array of strings, with no other text."
_COVERAGE_REMINDER = ("\n\nYour previous answer left out most of the document's content (for example "
                      "chunks containing only headings). Every chunk must contain the body text it "
                      "covers, and together the chunks must cover every fact and number in the document.")


def number_coverage(chunks: list[str], source: str) -> float | None:
    """Share of the distinct numbers in ``source`` that appear in the chunks.
    None when the source has too few numbers for the check to mean anything."""
    def norm(s):
        return s.replace(",", "").rstrip(".:")

    src = {norm(n) for n in _NUMBER.findall(source)}
    if len(src) < 5:
        return None
    got = {norm(n) for n in _NUMBER.findall(" ".join(chunks))}
    return len(src & got) / len(src)


def llm_chunks(doc: ParsedDoc, complete_fn, prompt_version: str = "v2") -> tuple[list[Chunk], dict]:
    """``complete_fn(prompt) -> (text, usage)``. Retries on unparsable output and
    on output that drops document content (e.g. headings without their text)."""
    prompt = LLM_PROMPTS[prompt_version].replace("{document_text}", doc.markdown)
    usage_total = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    last_error, reminder = None, ""
    for attempt in range(LLM_ATTEMPTS):
        raw, usage = complete_fn(prompt + reminder)
        usage_total["llm_calls"] += 1
        usage_total["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        usage_total["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        try:
            texts = parse_llm_chunks(raw)
        except LLMChunkingError as exc:
            last_error, reminder = exc, _JSON_REMINDER
            continue
        cov = number_coverage(texts, doc.text)
        if cov is not None and cov < MIN_NUMBER_COVERAGE:
            last_error = LLMChunkingError(
                f"LLM chunks kept only {cov:.0%} of the document's numbers (content was dropped)")
            reminder = _COVERAGE_REMINDER
            continue
        usage_total["number_coverage"] = None if cov is None else round(cov, 3)
        break
    else:
        raise LLMChunkingError(f"{last_error} (after {LLM_ATTEMPTS} attempts)")
    usage_total["numbers_not_in_source"] = numbers_not_in_source(texts, doc.text)
    return _finalise(texts), usage_total
