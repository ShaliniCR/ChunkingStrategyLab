"""PDF parsing with layout information (PyMuPDF).

Plain text extraction is not enough for structure-based chunking (assignment
F2), so every line keeps its font size, bold flag and position. Lines are then
regrouped into paragraphs by vertical spacing and style, headings are detected
by font size / bold / numbering, and running page headers/footers are removed.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

HEADING_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")
BULLET = re.compile(r"^\s*([••●▪\-\*–])\s+")
RULE = re.compile(r"^[\s_\-–—=]{5,}$")
TERMINAL = re.compile(r"[.!?:;\"'”’)\]]\s*$")


@dataclass
class Line:
    text: str
    size: float
    bold: bool
    color: int
    x0: float
    x1: float
    y0: float
    y1: float
    page: int


@dataclass
class Block:
    text: str
    kind: str  # title | heading | paragraph | list_item
    level: int = 0  # heading level: 1 = top level
    page: int = 1
    size: float = 0.0
    bold: bool = False

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class ParsedDoc:
    name: str
    page_count: int
    blocks: list[Block] = field(default_factory=list)
    doc_id: str = ""
    sha256: str = ""

    @property
    def text(self) -> str:
        """Plain text: one paragraph per block, blank line between blocks."""
        return "\n\n".join(b.text for b in self.blocks)

    @property
    def markdown(self) -> str:
        """Text with headings marked (#), used as LLM chunker input."""
        out = []
        for b in self.blocks:
            if b.kind == "title":
                out.append("# " + b.text)
            elif b.kind == "heading":
                out.append("#" * (b.level + 1) + " " + b.text)
            else:
                out.append(b.text)
        return "\n\n".join(out)

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def headings(self) -> list[Block]:
        return [b for b in self.blocks if b.kind == "heading"]


def _is_bold(span: dict) -> bool:
    return bool(span.get("flags", 0) & 16) or "bold" in span.get("font", "").lower()


def _extract_lines(pdf: fitz.Document) -> list[Line]:
    lines: list[Line] = []
    for page_no, page in enumerate(pdf, start=1):
        height = page.rect.height
        data = page.get_text("dict", sort=True)
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in line["spans"]).strip()
                text = re.sub(r"\s+", " ", text)
                chars = Counter()
                bold_chars = 0
                for s in spans:
                    n = len(s["text"].strip())
                    chars[round(s["size"], 1)] += n
                    if _is_bold(s):
                        bold_chars += n
                total = sum(chars.values()) or 1
                x0, y0, x1, y1 = line["bbox"]
                # running header/footer: small text in the top/bottom 6% of the page
                if (y1 < height * 0.06 or y0 > height * 0.94) and max(chars) < 10:
                    continue
                lines.append(
                    Line(
                        text=text,
                        size=chars.most_common(1)[0][0],
                        bold=bold_chars / total > 0.9,
                        color=spans[0].get("color", 0),
                        x0=x0,
                        x1=x1,
                        y0=y0,
                        y1=y1,
                        page=page_no,
                    )
                )
    return lines


def _join(prev: str, nxt: str, hard_break: bool) -> str:
    if hard_break:
        return prev + "\n" + nxt
    if prev.endswith("-") and not prev.endswith(" -"):
        return prev + nxt  # word or range wrapped at a hyphen: keep the hyphen
    return prev + " " + nxt


def parse_pdf(source, name: str | None = None) -> ParsedDoc:
    """Parse a PDF from a path or raw bytes."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = path.read_bytes()
        name = name or path.name
    else:
        data = bytes(source)
        name = name or "document.pdf"
    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted or non-PDF upload
        raise ValueError(f"{name}: not a readable PDF ({exc})") from exc
    with pdf:
        if pdf.needs_pass:
            raise ValueError(f"{name}: the PDF is password-protected")
        page_count = pdf.page_count
        lines = _extract_lines(pdf)
    doc = ParsedDoc(name=name, page_count=page_count, sha256=hashlib.sha256(data).hexdigest())
    doc.doc_id = doc_id_from_name(name)
    if not lines:
        return doc  # e.g. a scanned PDF with no text layer: caller reports it
    doc.blocks = _lines_to_blocks(lines)
    return doc


def doc_id_from_name(name: str) -> str:
    m = re.search(r"doc\s*_?(\d+)", name, flags=re.IGNORECASE)
    return f"D{int(m.group(1))}" if m else ""


def _starts_new_block(prev: Line, ln: Line, st: str, prev_style: str | None, typical_gap: float,
                      hard_break_x: float) -> bool:
    if st != prev_style or abs(ln.size - prev.size) >= 0.5:
        return True
    new_page = ln.page != prev.page
    gap = ln.y0 - prev.y1
    if st != "body":
        # a wrapped title/heading continues only on the same page, right below
        return new_page or gap > typical_gap * 1.5 + 1.0
    if new_page:
        # a paragraph runs over the page break unless the page ended a sentence
        return bool(TERMINAL.search(prev.text))
    if BULLET.match(ln.text):
        return True
    if ln.text.startswith(">") and not prev.text.startswith(">"):
        return True  # quoted reply text starts
    if prev.text.startswith(">") and not ln.text.startswith(">") and prev.x1 < hard_break_x:
        return True  # the quote ended on a short line; a full-width line just wrapped
    return gap > typical_gap * 1.8 + 1.0


def _lines_to_blocks(lines: list[Line]) -> list[Block]:
    # Body size = font size carrying the most characters.
    weight = Counter()
    for ln in lines:
        weight[ln.size] += len(ln.text)
    body = weight.most_common(1)[0][0]
    max_size = max(ln.size for ln in lines)
    left = min(ln.x0 for ln in lines)
    right = max(ln.x1 for ln in lines)
    width = right - left

    def style(ln: Line) -> str:
        short = len(ln.text) <= 120
        if ln.size >= body * 1.5 and ln.size == max_size and short:
            return "title"
        # headings are bold and a bit larger, or bold and numbered, or much larger
        if short and (
            (ln.bold and (ln.size >= body * 1.05 or HEADING_NUMBER.match(ln.text)))
            or ln.size >= body * 1.3
        ):
            return "heading"
        return "body"

    # Typical gap between consecutive lines of one paragraph, per font size
    # (lower quartile, so that the larger gaps between paragraphs do not count).
    gaps_by_size: dict[float, list[float]] = {}
    for a, b in zip(lines, lines[1:]):
        if a.page == b.page and style(a) == style(b) == "body" and abs(a.size - b.size) < 0.2:
            gaps_by_size.setdefault(a.size, []).append(b.y0 - a.y1)
    all_gaps = sorted(g for gs in gaps_by_size.values() for g in gs)
    default_gap = all_gaps[len(all_gaps) // 4] if all_gaps else 2.0

    def typical_gap_for(size: float) -> float:
        gs = sorted(gaps_by_size.get(size, []))
        return gs[len(gs) // 4] if gs else default_gap

    blocks: list[Block] = []
    current: list[Line] = []
    current_style = None

    def flush():
        nonlocal current
        if not current:
            return
        st = current_style
        text = current[0].text
        for prev, ln in zip(current, current[1:]):
            hard = prev.x1 < left + width * 0.80 and not prev.text.endswith("-")
            text = _join(text, ln.text, hard)
        kind = {"title": "title", "heading": "heading"}.get(st, "paragraph")
        if kind == "paragraph" and BULLET.match(text):
            kind = "list_item"
            text = BULLET.sub("• ", text, count=1)
        blocks.append(
            Block(text=text.strip(), kind=kind, page=current[0].page, size=current[0].size,
                  bold=all(l.bold for l in current))
        )
        current = []

    for ln in lines:
        if RULE.match(ln.text):
            flush()
            current_style = None
            continue
        st = style(ln)
        if current and _starts_new_block(current[-1], ln, st, current_style, typical_gap_for(ln.size),
                                             left + width * 0.80):
            flush()
        current_style = st
        current.append(ln)
    flush()

    # Heading levels: larger font = higher level; numbering depth breaks ties.
    heading_sizes = sorted({round(b.size, 1) for b in blocks if b.kind == "heading"}, reverse=True)
    for b in blocks:
        if b.kind == "heading":
            level = heading_sizes.index(round(b.size, 1)) + 1
            m = HEADING_NUMBER.match(b.text)
            if m and len(heading_sizes) == 1:
                level = m.group(1).count(".") + 1
            b.level = level

    # Fallback: numbered short standalone paragraphs ("2.1 Domestic Travel")
    # count as headings when the font gave no headings at all.
    if not any(b.kind == "heading" for b in blocks):
        for b in blocks:
            if b.kind == "paragraph" and len(b.text) <= 80 and not TERMINAL.search(b.text):
                m = HEADING_NUMBER.match(b.text)
                if m and re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", b.text):
                    b.kind = "heading"
                    b.level = m.group(1).count(".") + 1
    return blocks
