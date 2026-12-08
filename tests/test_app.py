"""Headless UI test of the Streamlit app with offline providers."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNKLAB_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("CHUNKLAB_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("CHUNKLAB_EMBED_MODEL", "hash-512")
    monkeypatch.setenv("CHUNKLAB_CHAT_PROVIDER", "extractive")
    monkeypatch.setenv("CHUNKLAB_CHAT_MODEL", "extractive-baseline")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, label):
    btn = next(b for b in at.button if b.label == label)
    btn.click().run()
    assert not at.exception, at.exception
    return at


def texts(at):
    return " ".join(str(e.value) for e in list(at.success) + list(at.error) + list(at.info) + list(at.warning))


def test_app_starts_empty(app):
    assert "No documents loaded yet." in texts(app)
    assert "Offline test providers" in " ".join(str(w.value) for w in app.sidebar.warning)


def test_full_ui_flow(app):
    click(app, "Use the five sample PDFs")
    assert "Loaded the five sample PDFs." in texts(app)

    click(app, "Chunk all documents")  # LLM-based is unchecked with the offline baseline
    assert "chunk sets ready and indexed" in texts(app), texts(app)

    # inspector shows metrics for the default selection (D1, fixed-size)
    labels = [m.label for m in app.metric]
    assert {"Chunks", "Average length", "Max length"} <= set(labels)

    # compare: ask all strategies for D1-Q1 (LLM column fails with a clear message, the rest answer)
    click(app, "Ask all strategies")
    assert "cannot perform LLM-based chunking" in texts(app)
    assert any("Retrieval" in str(c.label) or "similarity" in str(c.label) for c in app.expander)

    # save a manual score in the first scoring form
    radio = app.radio[0]
    radio.set_value(2)
    submit = next(b for b in app.button if b.label == "Save score")
    submit.click().run()
    assert not app.exception
    assert "Saved" in texts(app)

    # batch run of all 125 (100 answer, 25 LLM-based fail clearly), then results
    click(app, "Run evaluation")
    t = texts(app)
    assert "of 125" in t and "chunking failed" in t
    assert any(d.label.startswith("Download results.csv") for d in app.get("download_button"))


def test_invalid_settings_are_rejected(app):
    fixed_overlap = next(n for n in app.sidebar.number_input if n.label == "Fixed: overlap")
    fixed_overlap.set_value(400)
    next(b for b in app.sidebar.button if b.label == "Apply settings").click().run()
    assert any("overlap" in str(e.value) for e in app.sidebar.error)


def test_too_many_uploads_message_exists():
    # the 5-file limit is enforced in Lab.add_pdfs too (see test_lab_rejects_more_than_five)
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "Please upload at most" in src
