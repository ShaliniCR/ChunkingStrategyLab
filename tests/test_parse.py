import pymupdf
import pytest

from chunklab.pdf_parse import doc_id_from_name, parse_pdf


def test_basic_metadata(docs):
    assert [docs[d].page_count for d in sorted(docs)] == [1, 2, 2, 2, 2]
    for d in docs.values():
        assert d.char_count > 3000
        assert d.blocks[0].kind == "title"
        assert "Sample document" not in d.text, "running footer must be removed"
        assert "Fictional content" not in d.text


def test_d1_is_one_unstructured_block(docs):
    d1 = docs["D1"]
    assert d1.headings == []
    body = [b for b in d1.blocks if b.kind == "paragraph"]
    assert max(len(b.text) for b in body) > 3000
    assert "\n" not in body[-1].text, "OCR block has no line breaks to split on"
    assert "3,020 feet" in d1.text and "11:45" in d1.text


def test_d2_has_paragraphs_but_no_headings(docs):
    d2 = docs["D2"]
    assert d2.headings == []
    paras = [b for b in d2.blocks if b.kind == "paragraph"]
    assert len(paras) == 20
    # the paragraph that runs over the page break is rejoined
    assert any("the same coffee becomes sharp and sour" in b.text for b in paras)


def test_d3_headings_bullets_and_mega_paragraphs(docs):
    d3 = docs["D3"]
    assert [h.text for h in d3.headings] == [
        "1. Overview", "2. Source Water and Treatment", "3. Monitoring Results",
        "4. Incidents and Notices", "5. Infrastructure and Finance", "6. Contact"]
    assert sum(b.kind == "list_item" for b in d3.blocks) == 5
    mega = sorted((len(b.text) for b in d3.blocks if b.kind == "paragraph"), reverse=True)[:3]
    assert all(m > 1200 for m in mega)
    incidents = next(b.text for b in d3.blocks if b.text.startswith("Two events affected"))
    assert "We received 311 taste and odour complaints" in incidents, "page-break continuation lost"


def test_d4_heading_levels(docs):
    d4 = docs["D4"]
    by_text = {h.text: h.level for h in d4.headings}
    assert by_text["5. Meals and Per Diem"] == 1
    assert by_text["5.2 International Meals"] == 2
    assert by_text["2.2 International Travel"] == 2
    assert len(d4.headings) == 9 + 13
    i = [b.text for b in d4.blocks].index("5.2 International Meals")
    assert "$110" in d4.blocks[i + 1].text  # body on the next page stays after its heading


def test_d5_messages_quotes_and_boilerplate(docs):
    d5 = docs["D5"]
    assert d5.headings == [], "message bodies are larger than the boilerplate but are not headings"
    texts = [b.text for b in d5.blocks]
    assert sum(t.startswith("CONFIDENTIALITY NOTICE") for t in texts) == 8
    assert sum(t.startswith(">") for t in texts) == 7
    # a wrapped quote stays in one block
    assert any(t.startswith("> Heads up") and "Everyone OK with that?" in t for t in texts)
    assert "Leo has offered to run the AV" in d5.text


def test_markdown_marks_headings(docs):
    md = docs["D4"].markdown
    assert "# Northwind Corp Travel & Expense Policy" in md
    assert "### 5.2 International Meals" in md


def test_doc_id_from_name():
    assert doc_id_from_name("Doc3_Riverbend.pdf") == "D3"
    assert doc_id_from_name("doc_12 report.pdf") == "D12"
    assert doc_id_from_name("report.pdf") == ""


def test_rejects_non_pdf():
    with pytest.raises(ValueError, match="not a readable PDF"):
        parse_pdf(b"this is not a pdf", "fake.pdf")


def test_rejects_encrypted_pdf(tmp_path):
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "secret")
    path = tmp_path / "locked.pdf"
    pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(ValueError, match="password"):
        parse_pdf(path)


def test_blank_pdf_parses_to_no_blocks():
    pdf = pymupdf.open()
    pdf.new_page()
    doc = parse_pdf(pdf.tobytes(), "blank.pdf")
    assert doc.blocks == [] and doc.text == ""


def test_generic_pdf_without_bold_numbered_headings(tmp_path):
    """Numbered short lines become headings even when fonts carry no signal."""
    pdf = pymupdf.open()
    page = pdf.new_page()
    y = 72
    for heading, body in [("1 Introduction", ["Body text one is here,", "and it wraps onto a second line."]),
                          ("2 Methods", ["Body text two is also here,", "and it also wraps onto a second line."])]:
        page.insert_text((72, y), heading, fontsize=11)
        y += 22
        for line in body:
            page.insert_text((72, y), line, fontsize=11)
            y += 14
        y += 14
    doc = parse_pdf(pdf.tobytes(), "plain.pdf")
    assert [h.text for h in doc.headings] == ["1 Introduction", "2 Methods"]
