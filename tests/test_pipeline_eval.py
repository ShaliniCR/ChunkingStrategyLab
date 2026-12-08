import csv
import json

import pytest

from chunklab.config import GROUND_TRUTH_PATH, SAMPLE_PDF_DIR, STRATEGIES, Settings
from chunklab.evaluation import (ResultsStore, contains, export_csvs, load_ground_truth, matrix, matrix_rows,
                                 normalise, suggest_scores, ungrounded_numbers)
from chunklab.pdf_parse import parse_pdf
from chunklab.pipeline import ANSWER_PROMPT, Lab, load_questions
from chunklab.runner import cost_rows, run_experiment

from conftest import FakeChat


# ---------------------------------------------------------------------- settings
def test_settings_validation_and_fingerprint():
    s = Settings(embed_provider="hash", chat_provider="extractive")
    assert s.embed_model == "hash-512" and s.top_k == 3 and s.temperature == 0
    assert s.fingerprint() == Settings(embed_provider="hash", chat_provider="extractive").fingerprint()
    assert s.fingerprint() != Settings(embed_provider="hash", chat_provider="extractive", top_k=4).fingerprint()
    for bad in ({"fixed_overlap": 400}, {"top_k": 0}, {"embed_provider": "x"}, {"retrieval_mode": "x"},
                {"semantic_percentile": 100}, {"llm_prompt_version": "v9"}):
        with pytest.raises(ValueError):
            Settings(**{"embed_provider": "hash", "chat_provider": "extractive", **bad})


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("CHUNKLAB_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("CHUNKLAB_CHAT_PROVIDER", "extractive")
    monkeypatch.setenv("CHUNKLAB_TOP_K", "3")
    s = Settings.from_env()
    assert (s.embed_provider, s.chat_provider, s.top_k) == ("hash", "extractive", 3)


def test_answer_prompt_is_the_assignment_prompt():
    assert ANSWER_PROMPT.startswith("You are answering questions about a single document. Use ONLY the context below.")
    assert 'say "Not found in the retrieved context." Quote numbers exactly as written.' in ANSWER_PROMPT
    assert ANSWER_PROMPT.endswith("Question: {question}\nAnswer:")


# ---------------------------------------------------------------------- pipeline
def test_lab_loads_documents_with_ids(lab):
    assert sorted(lab.docs) == ["D1", "D2", "D3", "D4", "D5"]
    assert len(list((lab.ws / "docs").glob("*.pdf"))) == 5


def test_lab_rejects_more_than_five(lab):
    files = [(p.name, p.read_bytes()) for p in sorted(SAMPLE_PDF_DIR.glob("*.pdf"))]
    with pytest.raises(ValueError, match="at most 5"):
        lab.add_pdfs(files + files[:1])


def test_lab_rejects_text_less_pdf(lab):
    import pymupdf

    pdf = pymupdf.open()
    pdf.new_page()
    with pytest.raises(ValueError, match="no extractable text"):
        lab.add_pdfs([("scan.pdf", pdf.tobytes())])


def test_unnamed_uploads_get_free_ids(tmp_path, offline_settings):
    lab = Lab(offline_settings, tmp_path)
    data = (SAMPLE_PDF_DIR / "Doc4_Northwind_Travel_Expense_Policy.pdf").read_bytes()
    lab.add_pdfs([("policy.pdf", data), ("Doc1_x.pdf", data), ("other.pdf", data)])
    assert sorted(lab.docs) == ["D1", "D2", "D3"]
    assert lab.docs["D1"].name == "Doc1_x.pdf"


def test_saved_docs_reload(lab, offline_settings):
    lab2 = Lab(offline_settings, lab.ws)
    lab2.load_saved_docs()
    assert sorted(lab2.docs) == sorted(lab.docs)
    lab2.add_pdfs([("Doc2_only.pdf", (SAMPLE_PDF_DIR / "Doc2_Notes_from_the_Roastery.pdf").read_bytes())])
    lab.sync_saved_docs()
    assert sorted(lab.docs) == ["D2"]


def test_chunk_index_retrieve_answer(lab):
    for s in ["fixed", "semantic", "recursive", "structure", "structure_recursive"]:
        cs = lab.chunk("D4", s)
        assert cs.chunks and cs.summary()["n_chunks"] == len(cs.chunks)
        col = lab.index("D4", s)
        assert col.name == f"d4_{s}" and len(col.chunks) == len(cs.chunks)
    res = lab.answer("D4", "structure", "What is the daily meal allowance for international travel?")
    assert len(res["hits"]) == 3 and res["answer"]
    assert (lab.ws / "chunks").glob("d4_structure_*.json")


def test_chunk_sets_are_cached_and_keyed_by_params(lab, offline_settings):
    first = lab.chunk("D1", "fixed")
    again = lab.chunk("D1", "fixed")
    assert first.cost["computed_at"] == again.cost["computed_at"]
    other = Lab(Settings(embed_provider="hash", chat_provider="extractive", fixed_overlap=0), lab.ws)
    other.load_saved_docs()
    no_overlap = other.chunk("D1", "fixed")
    assert len(no_overlap.chunks) < len(first.chunks)


def test_semantic_cost_is_logged(lab):
    cs = lab.chunk("D2", "semantic")
    assert cs.cost["embedding_inputs"] > 20 and cs.cost["seconds"] >= 0


def test_llm_strategy_with_fake_model(tmp_path, offline_settings):
    chat = FakeChat()
    lab = Lab(offline_settings, tmp_path, chat=chat)
    lab.load_sample_pdfs(SAMPLE_PDF_DIR)
    cs = lab.chunk("D3", "llm")
    assert cs.chunks and cs.cost["llm_calls"] == 1 and cs.cost["prompt_tokens"] > 0
    assert "numbers_not_in_source" in cs.cost
    assert lab.index("D3", "llm").name == "d3_llm"


def test_errors_are_clear(lab):
    with pytest.raises(KeyError, match="Unknown document"):
        lab.chunk("D9", "fixed")
    with pytest.raises(ValueError, match="Unknown strategy"):
        lab.chunk("D1", "magic")
    with pytest.raises(ValueError, match="empty"):
        lab.retrieve("D1", "fixed", "   ")


def test_corrupted_chunk_cache_is_rebuilt(lab):
    lab.chunk("D1", "recursive")
    path = next((lab.ws / "chunks").glob("d1_recursive_*.json"))
    path.write_text("{oops", encoding="utf-8")
    assert lab.chunk("D1", "recursive").chunks


# -------------------------------------------------------------------- evaluation
def test_normalise_and_contains():
    assert contains(normalise("It was 3,020 feet."), "3,020")
    assert contains(normalise("It was 3020 feet."), "3,020")
    assert not contains(normalise("limit of 150 dollars"), "15")
    assert not contains(normalise("we have gear"), "av")
    assert contains(normalise("the AV package"), "av")
    assert contains(normalise("26 – 27 September"), "26-27")
    assert contains(normalise("He sprained his ankle"), "sprain")


def test_ungrounded_numbers():
    assert ungrounded_numbers("The rate is $300 per night.", "rate is $300") == []
    assert ungrounded_numbers("The rate is $350.", "rate is $300") == ["350"]
    assert ungrounded_numbers("Section 2.2 requires a VP.", "a VP", "What does Section 2.2 require?") == []


SAMPLE_GT = {"D4-Q1": {
    "reference": "$110 per day: breakfast $20, lunch $30, dinner $60.",
    "facts": [{"label": "$110 per day", "answer": ["110"], "chunk": ["daily allowance of $110"]},
              {"label": "lunch $30", "answer": ["30"], "chunk": ["lunch $30"]},
              {"label": "dinner $60", "answer": ["60"], "chunk": ["dinner $60"]}],
    "traps": ["$75", "$15"]}}

needs_gt_file = pytest.mark.skipif(not GROUND_TRUTH_PATH.exists(),
                                   reason="data/ground_truth.json is local-only (not in the repo)")


def test_missing_ground_truth_file_means_manual_scoring(tmp_path):
    assert load_ground_truth(tmp_path / "absent.json") == {}
    assert suggest_scores("D4-Q1", "$110", ["x"], {}) == {}


def test_suggest_scores_cases():
    gt = SAMPLE_GT
    ctx = ["5.2 International Meals\n\nEmployees receive a daily allowance of $110, allocated as breakfast $20, "
           "lunch $30 and dinner $60."]
    good = suggest_scores("D4-Q1", "$110 per day: breakfast $20, lunch $30, dinner $60.", ctx, gt)
    assert (good["correctness"], good["completeness"], good["grounding"], good["retrieval_hit"]) == (2, 2, 1, True)
    twin = suggest_scores("D4-Q1", "The allowance is $75: breakfast $15, lunch $20, dinner $40.",
                          ["daily allowance of $75, allocated as breakfast $15, lunch $20 and dinner $40"], gt)
    assert twin["correctness"] == 0 and twin["retrieval_hit"] is False and twin["trap_values"]
    nf = suggest_scores("D4-Q1", "Not found in the retrieved context.", ctx, gt)
    assert (nf["correctness"], nf["completeness"], nf["grounding"]) == (0, 0, 1)
    partial = suggest_scores("D4-Q1", "It is $110 per day.", ctx, gt)
    assert partial["correctness"] == 1 and partial["completeness"] == 0
    assert suggest_scores("custom", "x", [], gt) == {}


def _rec(qid, strategy, total_parts=(2, 2, 1), hit=True, doc=None):
    c, m, g = total_parts
    return {"settings_fp": "fp", "qid": qid, "doc_id": doc or qid.split("-")[0], "question": "q?",
            "strategy": strategy, "answer": "a", "retrieved": [{"rank": 1, "score": 0.5, "text": "t"}],
            "correctness": c, "completeness": m, "grounding": g, "retrieval_hit": hit, "score_source": "auto",
            "settings": {"embed_model": "e"}}


def test_results_store_roundtrip_and_manual_scores(tmp_path):
    store = ResultsStore(tmp_path / "r.json")
    rec = store.upsert(_rec("D1-Q1", "fixed"))
    assert rec["total"] == 5
    store.set_scores("fp", "D1-Q1", "fixed", 1, 1, 0, False, "wrong station")
    again = store.upsert(_rec("D1-Q1", "fixed"))  # same answer re-recorded: manual scores kept
    assert (again["total"], again["score_source"], again["notes"]) == (2, "manual", "wrong station")
    assert ResultsStore(tmp_path / "r.json").get("fp", "D1-Q1", "fixed")["total"] == 2
    with pytest.raises(ValueError):
        store.set_scores("fp", "D1-Q1", "fixed", 3, 0, 0, False)
    with pytest.raises(KeyError):
        store.set_scores("fp", "D9-Q1", "fixed", 0, 0, 0, False)


def test_results_store_two_writers_do_not_clobber(tmp_path):
    a, b = ResultsStore(tmp_path / "r.json"), ResultsStore(tmp_path / "r.json")
    a.upsert(_rec("D1-Q1", "fixed"))
    b.upsert(_rec("D1-Q2", "fixed"))  # b was created before a wrote
    assert len(ResultsStore(tmp_path / "r.json").records) == 2


def test_corrupt_results_file_is_backed_up(tmp_path):
    p = tmp_path / "r.json"
    p.write_text("{not json", encoding="utf-8")
    store = ResultsStore(p)
    assert store.records == {} and (tmp_path / "r.corrupt.json").exists()


def test_matrix_winner_and_tie_breaks():
    recs = []
    for s in STRATEGIES:
        for q in range(1, 6):
            recs.append(_rec(f"D1-Q{q}", s, (2, 2, 1) if s in ("fixed", "recursive") else (1, 1, 1), hit=True))
    # fixed and recursive tie on score and hits: cheaper (fewer seconds) wins
    costs = {("D1", "fixed"): {"seconds": 0.01}, ("D1", "recursive"): {"seconds": 0.02}}
    m = matrix(recs, costs)
    assert m["totals"]["D1"]["fixed"] == 25 and m["totals"]["D1"]["semantic"] == 15
    assert m["winners"]["D1"]["winner"] == "fixed" and m["winners"]["D1"]["complete"]
    recs = [r if not (r["strategy"] == "fixed" and r["qid"] == "D1-Q1") else {**r, "retrieval_hit": False}
            for r in recs]
    assert matrix(recs, costs)["winners"]["D1"]["winner"] == "recursive"  # hits break the tie first
    row = matrix_rows(matrix(recs, costs))[0]
    assert row["Fixed-size"] == 25 and "tie on score" in row["Winner"]


def test_matrix_marks_incomplete():
    m = matrix([_rec("D2-Q1", "semantic")])
    assert m["winners"]["D2"]["complete"] is False
    assert "[incomplete]" in matrix_rows(m)[0]["Winner"]


def test_export_csvs(tmp_path):
    recs = [_rec(f"D{d}-Q{q}", s) for d in range(1, 6) for q in range(1, 6) for s in STRATEGIES]
    paths = export_csvs(recs, tmp_path, cost_rows=[{"doc_id": "D1", "strategy": "fixed", "seconds": 0.1}])
    with paths["results"].open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 125 and rows[0]["chunk1_text"] == "t" and "chunk3_score" in rows[0]
    with paths["matrix"].open(encoding="utf-8-sig") as f:
        m = list(csv.DictReader(f))
    assert len(m) == 5 and m[0]["Fixed-size"] == "25"
    assert paths["costs"].exists()


# ------------------------------------------------------------------------ runner
def test_run_experiment_resumes_and_isolates_failures(lab):
    store = ResultsStore(lab.ws / "results" / "results.json")
    gt = load_ground_truth()
    qs = load_questions()
    out = run_experiment(lab, store, gt, qs, STRATEGIES)
    # the extractive baseline cannot do LLM chunking: those 25 fail, the other 100 succeed
    assert out["total"] == 125 and out["answered"] == 100
    assert len(out["errors"]) == 5 and all("chunking failed" in e for e in out["errors"])
    recs = store.for_settings(lab.settings.fingerprint())
    assert len(recs) == 125
    assert sum(1 for r in recs if r["error"]) == 25
    sizes = {(r["doc_id"], r["strategy"]): len(r["retrieved"]) for r in recs if not r["error"]}
    assert all(1 <= n <= 3 for n in sizes.values())
    assert sizes[("D1", "structure")] == 1  # a single-chunk set can only return one chunk
    assert sizes[("D4", "structure")] == 3
    again = run_experiment(lab, store, gt, qs, ["fixed"])
    assert again["skipped"] == 25 and again["answered"] == 0
    rows = cost_rows(lab)
    assert {r["strategy"] for r in rows} == {"fixed", "semantic", "recursive", "structure"}


def test_questions_file_matches_assignment():
    qs = load_questions()
    assert sorted(qs) == ["D1", "D2", "D3", "D4", "D5"]
    assert all(len(v) == 5 for v in qs.values())
    assert qs["D4"][3]["question"] == "What does Section 2.2 require before international travel can be booked?"
    gt = load_ground_truth()
    if gt:  # local-only file: when present it must cover exactly the 25 questions
        assert sorted(gt) == sorted(q["id"] for v in qs.values() for q in v)


# ------------------------------------------------------- ground truth vs the PDFs
@needs_gt_file
@pytest.mark.parametrize("qid", [f"D{d}-Q{q}" for d in range(1, 6) for q in range(1, 6)])
def test_ground_truth_is_consistent_with_documents(docs, qid):
    """Every required fact can be found in its document (so a retrieval hit is
    achievable), and the reference answer scores full marks."""
    gt = load_ground_truth()
    doc = docs[qid.split("-")[0]]
    sugg = suggest_scores(qid, gt[qid]["reference"], [doc.text], gt, "")
    assert sugg["missing_in_chunks"] == [], sugg
    assert sugg["missing_in_answer"] == [], sugg
    assert sugg["correctness"] == 2 and sugg["completeness"] == 2
