import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chunklab.config import SAMPLE_PDF_DIR, Settings  # noqa: E402
from chunklab.pdf_parse import parse_pdf  # noqa: E402
from chunklab.pipeline import Lab  # noqa: E402
from chunklab.providers import ChatModel  # noqa: E402


@pytest.fixture(scope="session")
def docs():
    """The five sample PDFs, parsed once: {'D1': ParsedDoc, ...}."""
    out = {}
    for p in sorted(SAMPLE_PDF_DIR.glob("*.pdf")):
        d = parse_pdf(p)
        out[d.doc_id] = d
    assert sorted(out) == ["D1", "D2", "D3", "D4", "D5"]
    return out


class FakeChat(ChatModel):
    """Scripted chat model: returns queued replies, or a default JSON chunk list."""

    provider = "fake"

    def __init__(self, replies=None):
        super().__init__("fake-model")
        self.replies = list(replies or [])
        self.prompts = []

    def _complete(self, prompt):
        self.prompts.append(prompt)
        if self.replies:
            reply = self.replies.pop(0)
        elif "Split the document below" in prompt:
            doc = prompt.split("Document:", 1)[1]
            paras = [p.strip() for p in doc.split("\n\n") if p.strip() and not p.startswith("#")]
            reply = json.dumps(paras[:10])
        else:
            reply = "Not found in the retrieved context."
        return reply, {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(reply) // 4}


@pytest.fixture
def offline_settings():
    return Settings(embed_provider="hash", chat_provider="extractive")


@pytest.fixture
def lab(tmp_path, offline_settings):
    lab = Lab(offline_settings, tmp_path / "ws")
    lab.load_sample_pdfs(SAMPLE_PDF_DIR)
    return lab


@pytest.fixture
def topic_embed():
    """Embeds sentences by topic keyword so semantic breakpoints are predictable."""
    topics = ["apple", "engine", "ocean"]

    def embed(texts):
        rows = []
        for t in texts:
            v = np.array([t.lower().count(k) for k in topics], dtype=np.float32) + 1e-3
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)

    return embed
