"""Run the 5 documents x 5 questions x 5 strategies experiment (125 answers).

Resumable: an answer already stored for the current settings fingerprint is
skipped unless ``force=True``. A failure in one strategy (for example the LLM
chunker returning invalid JSON) is recorded and the run carries on.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from .config import STRATEGIES
from .evaluation import ResultsStore, suggest_scores
from .pipeline import Lab, load_questions


def cost_rows(lab: Lab, strategies: list[str] = STRATEGIES) -> list[dict]:
    rows = []
    for doc_id in sorted(lab.docs):
        for s in strategies:
            cs = lab.cached_chunk_set(doc_id, s)
            if cs is None:
                continue
            row = cs.summary()
            nn = cs.cost.get("numbers_not_in_source")
            if nn is not None:
                row["numbers_not_in_source"] = ", ".join(nn)
            rows.append(row)
    return rows


def costs_by_key(lab: Lab, strategies: list[str] = STRATEGIES) -> dict[tuple[str, str], dict]:
    out = {}
    for doc_id in lab.docs:
        for s in strategies:
            cs = lab.cached_chunk_set(doc_id, s)
            if cs is not None:
                out[(doc_id, s)] = cs.cost
    return out


def answer_and_record(lab: Lab, store: ResultsStore, gt: dict, doc_id: str, qid: str, question: str,
                      strategy: str) -> dict:
    res = lab.answer(doc_id, strategy, question)
    retrieved = [{"rank": h.rank, "score": h.score, "bm25": h.bm25, "text": h.chunk.text,
                  "chunk_index": h.chunk.index} for h in res["hits"]]
    sugg = suggest_scores(qid, res["answer"], [h["text"] for h in retrieved], gt, question)
    rec = {
        "settings_fp": lab.settings.fingerprint(),
        "settings": lab.settings.to_dict(),
        "doc_id": doc_id,
        "doc_name": lab.docs[doc_id].name,
        "qid": qid,
        "question": question,
        "strategy": strategy,
        "answer": res["answer"],
        "retrieved": retrieved,
        "usage": res["usage"],
        "seconds": res["seconds"],
        "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "suggested": sugg,
        "correctness": sugg.get("correctness"),
        "completeness": sugg.get("completeness"),
        "grounding": sugg.get("grounding"),
        "retrieval_hit": sugg.get("retrieval_hit"),
        "score_source": "auto" if sugg else "",
        "notes": "",
        "error": "",
    }
    return store.upsert(rec)


def run_experiment(
    lab: Lab,
    store: ResultsStore,
    gt: dict,
    questions: dict | None = None,
    strategies: list[str] = STRATEGIES,
    doc_ids: list[str] | None = None,
    force: bool = False,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    questions = questions or load_questions()
    doc_ids = [d for d in (doc_ids or sorted(lab.docs)) if d in questions]
    fp = lab.settings.fingerprint()
    jobs = [(d, q, s) for d in doc_ids for s in strategies for q in questions[d]]
    total = len(jobs)
    done = skipped = 0
    errors: list[str] = []
    failed_sets: set[tuple[str, str]] = set()
    for i, (doc_id, q, strategy) in enumerate(jobs, start=1):
        label = f"{q['id']} / {strategy}"
        if progress:
            progress(i - 1, total, label)
        if (doc_id, strategy) in failed_sets:
            continue
        existing = store.get(fp, q["id"], strategy)
        if existing and not existing.get("error") and not force:
            skipped += 1
            continue
        try:
            lab.chunk(doc_id, strategy)
        except Exception as exc:  # whole chunk set unusable: record once, move on
            failed_sets.add((doc_id, strategy))
            errors.append(f"{doc_id}/{strategy} chunking failed: {exc}")
            for qq in questions[doc_id]:
                _record_error(store, lab, doc_id, qq, strategy, f"Chunking failed: {exc}")
            continue
        try:
            answer_and_record(lab, store, gt, doc_id, q["id"], q["question"], strategy)
            done += 1
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            _record_error(store, lab, doc_id, q, strategy, str(exc))
    if progress:
        progress(total, total, "done")
    return {"answered": done, "skipped": skipped, "errors": errors, "total": total, "settings_fp": fp}


def _record_error(store, lab, doc_id, q, strategy, message):
    store.upsert({
        "settings_fp": lab.settings.fingerprint(), "settings": lab.settings.to_dict(),
        "doc_id": doc_id, "doc_name": lab.docs[doc_id].name, "qid": q["id"], "question": q["question"],
        "strategy": strategy, "answer": "", "retrieved": [], "usage": {}, "seconds": None,
        "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "suggested": {},
        "correctness": None, "completeness": None, "grounding": None, "retrieval_hit": None,
        "score_source": "", "notes": "", "error": message,
    })
