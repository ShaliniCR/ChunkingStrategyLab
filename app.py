"""Chunking Strategy Lab - Streamlit UI.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import streamlit as st

from chunklab.config import (ALL_STRATEGIES, CHAT_PROVIDERS, EMBED_PROVIDERS, ROOT,
                             SAMPLE_PDF_DIR, STRATEGIES, STRATEGY_LABELS, Settings)
from chunklab.evaluation import (ResultsStore, csv_bytes, load_ground_truth, matrix, matrix_rows,
                                 results_rows)
from chunklab.pipeline import MAX_DOCS, Lab, load_questions
from chunklab.providers import ProviderError
from chunklab.runner import answer_and_record, cost_rows, costs_by_key, run_experiment

st.set_page_config(page_title="Chunking Strategy Lab", page_icon="🧩", layout="wide")



# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _columnar(rows: list[dict]) -> list[dict]:
    """Make every column a single type so pyarrow accepts it."""
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    numeric = {}
    for k in keys:
        vals = [r.get(k) for r in rows if r.get(k) is not None and r.get(k) != ""]
        numeric[k] = bool(vals) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
    out = []
    for r in rows:
        row = {}
        for k in keys:
            v = r.get(k)
            if numeric[k]:
                row[k] = None if v in (None, "") else float(v) if isinstance(v, float) else int(v)
            else:
                row[k] = "" if v is None else ("; ".join(map(str, v)) if isinstance(v, list) else str(v))
        out.append(row)
    return out


def show_table(rows: list[dict], height: int | None = None) -> None:
    if not rows:
        st.info("Nothing to show yet.")
        return
    rows = _columnar(rows)
    try:
        import pyarrow as pa

        kwargs = {"hide_index": True, "use_container_width": True}
        if height:
            kwargs["height"] = height
        st.dataframe(pa.Table.from_pylist(rows), **kwargs)
    except Exception:  # e.g. pandas/pyarrow blocked on a locked-down machine
        head = "".join(f"<th>{html.escape(k)}</th>" for k in rows[0])
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values()) + "</tr>"
                       for r in rows)
        st.markdown(f"<div style='overflow-x:auto'><table>{head}{body}</table></div>", unsafe_allow_html=True)


def show_chart(spec: dict, height: int = 140) -> None:
    """Vega-Lite chart; falls back to a plain SVG (bars or line) when Streamlit's
    chart path cannot import pandas (blocked on some locked-down machines)."""
    try:
        st.vega_lite_chart(spec, use_container_width=True)
        return
    except Exception:
        pass
    enc = spec["encoding"]
    xs = [str(r[enc["x"]["field"]]) for r in spec["data"]["values"]]
    ys = [float(r[enc["y"]["field"]]) for r in spec["data"]["values"]]
    if not ys:
        return
    width, top = 700, max(max(ys), 1)
    step = width / len(ys)
    parts = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        h = (height - 20) * y / top
        parts.append(f"<rect x='{i * step + 1:.1f}' y='{height - 15 - h:.1f}' width='{max(step - 2, 1):.1f}' "
                     f"height='{h:.1f}' fill='#4c78a8'><title>{html.escape(x)}: {y:g}</title></rect>")
    st.markdown(f"<svg viewBox='0 0 {width} {height}' width='100%' height='{height}'>{''.join(parts)}"
                f"<text x='0' y='{height - 2}' font-size='11'>{html.escape(enc['x']['field'])} →  "
                f"max {enc['y']['field']} = {top:g}</text></svg>", unsafe_allow_html=True)


def settings_from_state() -> Settings:
    raw = st.session_state.get("settings_dict")
    if raw:
        return Settings(**raw)
    s = Settings.from_env()
    st.session_state["settings_dict"] = s.to_dict()
    return s


@st.cache_resource(show_spinner=False)
def _lab_for(settings_json: str, workspace: str) -> Lab:
    lab = Lab(Settings(**json.loads(settings_json)), workspace)
    lab.load_saved_docs()
    return lab


def get_lab() -> Lab:
    from chunklab.config import workspace_dir

    s = settings_from_state()
    lab = _lab_for(json.dumps(s.to_dict(), sort_keys=True), str(workspace_dir()))
    lab.sync_saved_docs()  # another settings profile may have replaced the documents
    return lab


def get_store(lab: Lab) -> ResultsStore:
    return ResultsStore(lab.ws / "results" / "results.json")


def predictions_path(lab: Lab) -> Path:
    return lab.ws / "predictions.json"


def load_predictions(lab: Lab) -> dict:
    p = predictions_path(lab)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except json.JSONDecodeError:
        return {}


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, ProviderError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# Sidebar: settings (identical for every chunk set)
# --------------------------------------------------------------------------- #
def sidebar() -> None:
    s = settings_from_state()
    st.sidebar.header("Experiment settings")
    st.sidebar.caption("Held constant for all 25 chunk sets. Changing them starts a separate result set "
                       f"(current fingerprint `{s.fingerprint()}`).")
    with st.sidebar.form("settings_form"):
        embed_provider = st.selectbox("Embedding provider", EMBED_PROVIDERS,
                                      index=EMBED_PROVIDERS.index(s.embed_provider),
                                      help="'hash' is an offline bag-of-words embedder for testing only.")
        embed_model = st.text_input("Embedding model", s.embed_model,
                                    help="Leave empty for the provider's default.")
        chat_provider = st.selectbox("Chat provider", CHAT_PROVIDERS, index=CHAT_PROVIDERS.index(s.chat_provider),
                                     help="'extractive' is an offline no-LLM baseline for testing only; "
                                          "it cannot run LLM-based chunking.")
        chat_model = st.text_input("Chat model", s.chat_model, help="Leave empty for the provider's default.")
        ollama_url = st.text_input("Ollama URL", s.ollama_url)
        top_k = st.number_input("Top-k (assignment: 3)", 1, 10, s.top_k)
        temperature = st.number_input("Temperature (assignment: 0; not sent to Anthropic, which rejects it)", 0.0, 2.0, float(s.temperature), 0.1)
        retrieval_mode = st.selectbox("Retrieval", ["dense", "hybrid"], index=["dense", "hybrid"].index(s.retrieval_mode),
                                      help="hybrid = BM25 + dense with reciprocal rank fusion (stretch goal).")
        llm_prompt = st.selectbox("LLM chunking prompt", ["v2", "v1"], index=["v2", "v1"].index(s.llm_prompt_version),
                                  help="v1 = assignment prompt verbatim; v2 = improved (changes listed in README).")
        with st.expander("Chunking parameters"):
            fixed_size = st.number_input("Fixed: size (chars)", 20, 5000, s.fixed_size)
            fixed_overlap = st.number_input("Fixed: overlap", 0, 4999, s.fixed_overlap)
            sem_pct = st.number_input("Semantic: breakpoint percentile", 1.0, 99.0, float(s.semantic_percentile))
            sem_max = st.number_input("Semantic: max chars", 100, 10000, s.semantic_max_chars)
            rec_size = st.number_input("Recursive: size (chars)", 20, 5000, s.recursive_size)
            rec_overlap = st.number_input("Recursive: overlap", 0, 4999, s.recursive_overlap)
        with st.expander("API keys (kept in memory for this session only)"):
            keys = {}
            for env in ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
                keys[env] = st.text_input(env, type="password",
                                          placeholder="set" if os.environ.get(env) else "not set")
        submitted = st.form_submit_button("Apply settings", type="primary")
    if submitted:
        for env, val in keys.items():
            if val.strip():
                os.environ[env] = val.strip()
        new = dict(s.to_dict())
        new.update(
            embed_provider=embed_provider,
            embed_model=embed_model.strip() if embed_provider == s.embed_provider else
            (embed_model.strip() if embed_model.strip() != s.embed_model else ""),
            chat_provider=chat_provider,
            chat_model=chat_model.strip() if chat_provider == s.chat_provider else
            (chat_model.strip() if chat_model.strip() != s.chat_model else ""),
            ollama_url=ollama_url.strip(), top_k=int(top_k), temperature=float(temperature),
            retrieval_mode=retrieval_mode, llm_prompt_version=llm_prompt,
            fixed_size=int(fixed_size), fixed_overlap=int(fixed_overlap),
            semantic_percentile=float(sem_pct), semantic_max_chars=int(sem_max),
            recursive_size=int(rec_size), recursive_overlap=int(rec_overlap),
        )
        try:
            st.session_state["settings_dict"] = Settings(**new).to_dict()
            st.sidebar.success("Settings applied.")
            st.rerun()
        except ValueError as exc:
            st.sidebar.error(str(exc))
    if st.sidebar.button("Test model connections"):
        lab = get_lab()
        try:
            v = lab.embedder.embed(["connection test"], "query")
            st.sidebar.success(f"Embeddings OK ({v.shape[1]} dims)")
        except Exception as exc:
            st.sidebar.error("Embeddings: " + friendly_error(exc))
        try:
            if lab.settings.chat_provider == "extractive":
                st.sidebar.info("Chat: offline extractive baseline (no model call).")
            else:
                text, _ = lab.chat.complete("Reply with the single word OK.")
                st.sidebar.success(f"Chat OK: {text.strip()[:40]}")
        except Exception as exc:
            st.sidebar.error("Chat: " + friendly_error(exc))
    if s.embed_provider == "hash" or s.chat_provider == "extractive":
        st.sidebar.warning("Offline test providers are selected. Use real models for the graded run.")


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def tab_upload(lab: Lab) -> None:
    st.subheader("F1 · Upload and parse")
    files = st.file_uploader(f"Upload up to {MAX_DOCS} PDFs", type=["pdf"], accept_multiple_files=True)
    c1, c2 = st.columns(2)
    if c1.button("Process uploaded files", disabled=not files, type="primary"):
        if len(files) > MAX_DOCS:
            st.error(f"Please upload at most {MAX_DOCS} PDFs at a time (you selected {len(files)}).")
        else:
            try:
                with st.spinner("Parsing..."):
                    lab.add_pdfs([(f.name, f.getvalue()) for f in files])
                st.success(f"Loaded {len(files)} document(s).")
            except Exception as exc:
                st.error(friendly_error(exc))
    if c2.button("Use the five sample PDFs"):
        try:
            lab.load_sample_pdfs(SAMPLE_PDF_DIR)
            st.success("Loaded the five sample PDFs.")
        except Exception as exc:
            st.error(friendly_error(exc))
    if not lab.docs:
        st.info("No documents loaded yet.")
        return
    rows = []
    for d in sorted(lab.docs.values(), key=lambda d: d.doc_id):
        kinds = [b.kind for b in d.blocks]
        rows.append({"id": d.doc_id, "file": d.name, "pages": d.page_count, "characters": d.char_count,
                     "headings": kinds.count("heading"), "paragraphs": kinds.count("paragraph"),
                     "list items": kinds.count("list_item")})
    show_table(rows)
    with st.expander("Parsed structure (F2: headings keep font size, bold and level)"):
        doc_id = st.selectbox("Document", sorted(lab.docs), key="parse_doc")
        show_table([{"#": i, "kind": b.kind, "level": b.level or "", "page": b.page, "font size": b.size,
                     "bold": b.bold, "text": b.text[:160]} for i, b in enumerate(lab.docs[doc_id].blocks)],
                   height=400)

    st.subheader("Predictions (record before running)")
    preds = load_predictions(lab)
    with st.form("predictions"):
        new = {}
        for d in sorted(lab.docs):
            c1, c2 = st.columns([1, 3])
            choice = preds.get(d, {}).get("strategy", "")
            opts = [""] + STRATEGIES
            new[d] = {
                "strategy": c1.selectbox(f"{d} winner", opts, index=opts.index(choice) if choice in opts else 0,
                                         format_func=lambda s: STRATEGY_LABELS.get(s, "—"), key=f"pred_s_{d}"),
                "why": c2.text_input(f"{d} why", preds.get(d, {}).get("why", ""), key=f"pred_w_{d}"),
            }
        if st.form_submit_button("Save predictions"):
            predictions_path(lab).write_text(json.dumps(new, indent=2), encoding="utf-8")
            st.success("Predictions saved.")


def tab_chunk(lab: Lab) -> None:
    st.subheader("F3 · Run all strategies on every document")
    if not lab.docs:
        st.info("Load documents first.")
        return
    c1, c2 = st.columns(2)
    include_llm = c1.checkbox("Include LLM-based chunking", value=lab.settings.chat_provider != "extractive")
    include_extra = c2.checkbox("Include stretch variant: Structure + recursive", value=True)
    strategies = [s for s in STRATEGIES if include_llm or s != "llm"] + (["structure_recursive"] if include_extra else [])
    if st.button("Chunk all documents", type="primary"):
        jobs = [(d, s) for d in sorted(lab.docs) for s in strategies]
        bar = st.progress(0.0, "Starting...")
        errors = []
        for i, (d, s) in enumerate(jobs, start=1):
            bar.progress((i - 1) / len(jobs), f"{d} · {STRATEGY_LABELS[s]}")
            try:
                lab.chunk(d, s)
                lab.index(d, s)
            except Exception as exc:
                errors.append(f"{d} / {STRATEGY_LABELS[s]}: {friendly_error(exc)}")
        bar.progress(1.0, "Done")
        for e in errors:
            st.error(e)
        if not errors:
            st.success(f"{len(jobs)} chunk sets ready and indexed (one collection each, e.g. d2_semantic).")
    st.markdown("**Cost per chunk set** (cached sets keep the cost measured when they were first built)")
    show_table(cost_rows(lab, ALL_STRATEGIES))


def tab_inspector(lab: Lab) -> None:
    st.subheader("F4 · Chunk inspector")
    if not lab.docs:
        st.info("Load documents first.")
        return
    c1, c2 = st.columns(2)
    doc_id = c1.selectbox("Document", sorted(lab.docs), key="insp_doc")
    strategy = c2.selectbox("Strategy", ALL_STRATEGIES, format_func=STRATEGY_LABELS.get, key="insp_strategy")
    cs = lab.cached_chunk_set(doc_id, strategy)
    if cs is None:
        st.info("This chunk set has not been built yet.")
        if st.button("Chunk now"):
            try:
                with st.spinner("Chunking..."):
                    cs = lab.chunk(doc_id, strategy)
            except Exception as exc:
                st.error(friendly_error(exc))
                return
        else:
            return
    summ = cs.summary()
    m = st.columns(5)
    m[0].metric("Chunks", summ["n_chunks"])
    m[1].metric("Average length", f"{summ['avg_chars']:.0f}")
    m[2].metric("Max length", summ["max_chars"])
    m[3].metric("Min length", summ["min_chars"])
    m[4].metric("Chunking time (s)", summ.get("seconds", 0))
    if cs.cost.get("numbers_not_in_source"):
        st.warning("Numbers in LLM chunks that do not appear verbatim in the source (check for paraphrasing "
                   "or legitimate derivations): " + ", ".join(cs.cost["numbers_not_in_source"]))
    if summ["n_chunks"] == 1:
        st.info("A single chunk: this strategy found no boundaries in this document. That is a valid result; "
                "record it rather than fixing it.")
    show_chart({
        "data": {"values": [{"chunk": c.index, "length": len(c.text)} for c in cs.chunks]},
        "mark": "bar", "height": 120,
        "encoding": {"x": {"field": "chunk", "type": "ordinal"}, "y": {"field": "length", "type": "quantitative"}},
    })
    with st.container(height=600):
        for c in cs.chunks:
            label = f"Chunk {c.index} · {len(c.text)} chars"
            if c.meta.get("heading"):
                label += f" · {c.meta['heading']}"
            st.markdown(f"**{html.escape(label)}**")
            st.text(c.text)
            st.divider()


def _score_widget(store: ResultsStore, rec: dict, key: str) -> None:
    sugg = rec.get("suggested") or {}
    if sugg:
        notes = []
        if sugg.get("missing_in_answer"):
            notes.append("missing in answer: " + ", ".join(sugg["missing_in_answer"]))
        if sugg.get("missing_in_chunks"):
            notes.append("missing in chunks: " + ", ".join(sugg["missing_in_chunks"]))
        if sugg.get("trap_values"):
            notes.append("trap values: " + ", ".join(sugg["trap_values"]))
        if sugg.get("ungrounded_numbers"):
            notes.append("numbers not in chunks: " + ", ".join(sugg["ungrounded_numbers"]))
        st.caption("Suggestion" + (" — " + "; ".join(notes) if notes else ": all required facts found."))
    with st.form(key):
        c = st.radio("Correctness", [0, 1, 2], index=rec.get("correctness") or 0, horizontal=True)
        m = st.radio("Completeness", [0, 1, 2], index=rec.get("completeness") or 0, horizontal=True)
        g = st.radio("Grounding", [0, 1], index=1 if rec.get("grounding", 1) in (1, None) else 0, horizontal=True)
        h = st.checkbox("Retrieval hit (top-k had everything needed)", value=bool(rec.get("retrieval_hit")))
        n = st.text_input("Notes", rec.get("notes", ""))
        if st.form_submit_button("Save score"):
            store.set_scores(rec["settings_fp"], rec["qid"], rec["strategy"], c, m, g, h, n)
            st.success("Saved")
    total = rec.get("total")
    st.caption(f"Total: {total if total is not None else '—'}/5 · source: {rec.get('score_source') or '—'}")


def tab_compare(lab: Lab) -> None:
    st.subheader("F6 · Compare strategies side by side · F7 · Score")
    if not lab.docs:
        st.info("Load documents first.")
        return
    questions = load_questions()
    gt = load_ground_truth()
    store = get_store(lab)
    fp = lab.settings.fingerprint()
    doc_id = st.selectbox("Document", sorted(lab.docs), key="cmp_doc")
    options = [(q["id"], q["question"]) for q in questions.get(doc_id, [])] + [("custom", "Custom question...")]
    qid, qtext = st.selectbox("Question", options, format_func=lambda o: f"{o[0]}: {o[1]}" if o[0] != "custom"
                              else o[1], key="cmp_q")
    if qid == "custom":
        qtext = st.text_input("Your question", key="cmp_custom")
    strategies = st.multiselect("Strategies", ALL_STRATEGIES, default=STRATEGIES, format_func=STRATEGY_LABELS.get)
    ask = st.button("Ask all strategies", type="primary", disabled=not qtext or not strategies)
    if qid != "custom" and gt.get(qid):
        with st.expander("Reference answer (for scoring)"):
            st.write(gt[qid]["reference"])
    cols = st.columns(max(len(strategies), 1))
    for col, strategy in zip(cols, strategies):
        with col:
            st.markdown(f"### {STRATEGY_LABELS[strategy]}")
            rec = store.get(fp, qid, strategy) if qid != "custom" else st.session_state.get(f"custom_{doc_id}_{strategy}")
            if ask:
                try:
                    with st.spinner("Retrieving and answering..."):
                        if qid != "custom":
                            rec = answer_and_record(lab, store, gt, doc_id, qid, qtext, strategy)
                        else:
                            res = lab.answer(doc_id, strategy, qtext)
                            rec = {"answer": res["answer"], "question": qtext, "retrieved": [
                                {"rank": h.rank, "score": h.score, "text": h.chunk.text} for h in res["hits"]]}
                            st.session_state[f"custom_{doc_id}_{strategy}"] = rec
                except Exception as exc:
                    st.error(friendly_error(exc))
                    continue
            if not rec or (qid == "custom" and rec.get("question") != qtext):
                st.caption("Not asked yet.")
                continue
            if rec.get("error"):
                st.error(rec["error"])
                continue
            st.markdown("**Answer**")
            st.info(rec["answer"] or "(empty)")
            for h in rec["retrieved"]:
                with st.expander(f"#{h['rank']} · similarity {h['score']:.3f} · {len(h['text'])} chars"):
                    st.text(h["text"])
            if qid != "custom":
                _score_widget(store, rec, key=f"score_{fp}_{qid}_{strategy}")


def tab_batch(lab: Lab) -> None:
    st.subheader("Run all 125 evaluation answers")
    if not lab.docs:
        st.info("Load documents first.")
        return
    st.write("Answers every question against its own document once per strategy. Answers already stored for "
             "the current settings are skipped, so an interrupted run can be resumed.")
    force = st.checkbox("Re-answer everything (ignore stored answers)")
    if st.button("Run evaluation", type="primary"):
        bar = st.progress(0.0, "Starting...")

        def progress(i, total, label):
            bar.progress(min(i / max(total, 1), 1.0), f"{i}/{total} · {label}")

        summary = run_experiment(lab, get_store(lab), load_ground_truth(), load_questions(), STRATEGIES,
                                 None, force, progress)
        st.success(f"Answered {summary['answered']}, skipped {summary['skipped']} of {summary['total']}.")
        for e in summary["errors"]:
            st.error(e)


def tab_results(lab: Lab) -> None:
    st.subheader("F8 · Results, 5 × 5 matrix and export")
    store = get_store(lab)
    fps = store.settings_fingerprints()
    current = lab.settings.fingerprint()
    if not fps:
        st.info("No answers recorded yet.")
        return
    choices = sorted(fps, key=lambda f: (f != current, f))
    fp = st.selectbox("Result set (settings fingerprint)", choices,
                      format_func=lambda f: f"{f} · {fps[f]} answers" + (" · current settings" if f == current else ""))
    records = store.for_settings(fp)
    settings = records[0].get("settings", {}) if records else {}
    st.caption("Settings: " + ", ".join(f"{k}={settings.get(k)}" for k in
                                        ("embed_provider", "embed_model", "chat_provider", "chat_model",
                                         "top_k", "temperature", "retrieval_mode", "llm_prompt_version")))
    auto = sum(1 for r in records if r.get("score_source") == "auto")
    errors = sum(1 for r in records if r.get("error"))
    if auto:
        st.warning(f"{auto} answer(s) still carry automatic suggested scores. Review them in the Compare tab "
                   "(or below) so the submitted scores are your own.")
    unscored = sum(1 for r in records if not r.get("error") and r.get("total") is None)
    if unscored:
        st.warning(f"{unscored} answer(s) have no score yet. Score them in the Compare tab or under "
                   "'Review scores' below; the matrix only counts scored answers.")
    if errors:
        st.error(f"{errors} answer(s) failed; rerun them from the 'Run all 125' tab.")
    costs = costs_by_key(lab) if fp == current else {}
    m = matrix(records, costs)
    st.markdown("**Total score per document and strategy** (max 25 = 5 questions × 5 points)")
    show_table(matrix_rows(m))
    preds = load_predictions(lab)
    if m["winners"]:
        st.markdown("**Predictions vs results**")
        show_table([{"document": d, "your prediction": STRATEGY_LABELS.get(preds.get(d, {}).get("strategy", ""), "—"),
                     "result": STRATEGY_LABELS[m["winners"][d]["winner"]],
                     "match": "yes" if preds.get(d, {}).get("strategy") == m["winners"][d]["winner"] else "no"}
                    for d in m["docs"] if d in m["winners"]])

    with st.expander("Review scores (edit and save one answer at a time)"):
        labels = [f"{r['qid']} · {STRATEGY_LABELS.get(r['strategy'], r['strategy'])} · {r.get('total')}/5 · "
                  f"{r.get('score_source') or 'error'}" for r in sorted(records, key=lambda r: (r["qid"], r["strategy"]))]
        ordered = sorted(records, key=lambda r: (r["qid"], r["strategy"]))
        idx = st.selectbox("Answer", range(len(ordered)), format_func=lambda i: labels[i])
        rec = ordered[idx]
        st.markdown(f"**{rec['qid']}** {rec['question']}")
        st.info(rec.get("answer") or rec.get("error") or "(empty)")
        for h in rec.get("retrieved", []):
            with st.expander(f"#{h['rank']} · {h['score']:.3f}"):
                st.text(h["text"])
        if not rec.get("error"):
            _score_widget(store, rec, key=f"review_{fp}_{rec['qid']}_{rec['strategy']}")

    rows = results_rows(records)
    show_table([{k: r[k] for k in ("qid", "strategy", "correctness", "completeness", "grounding", "total",
                                    "retrieval_hit", "score_source", "answer")} for r in rows], height=350)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download results.csv", csv_bytes(rows), "results.csv", "text/csv")
    c2.download_button("Download matrix.csv", csv_bytes(matrix_rows(m)), "matrix.csv", "text/csv")
    c3.download_button("Download costs.csv", csv_bytes(cost_rows(lab, ALL_STRATEGIES)), "costs.csv", "text/csv",
                       disabled=fp != current)
    abl = ROOT / "outputs" / "ablation_d1_overlap.csv"
    if abl.exists():
        import csv

        with abl.open(encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        st.markdown("**Stretch: D1 fixed-size overlap ablation**")
        show_chart({
            "data": {"values": [{"overlap": int(r["overlap"]), "total score": int(r["total_score"])} for r in data]},
            "mark": {"type": "line", "point": True}, "height": 200,
            "encoding": {"x": {"field": "overlap", "type": "ordinal"},
                         "y": {"field": "total score", "type": "quantitative", "scale": {"domain": [0, 25]}}},
        })


# --------------------------------------------------------------------------- #
def main() -> None:
    sidebar()
    st.title("🧩 Chunking Strategy Lab")
    st.caption("Five documents × five chunking strategies × five questions. Chunking is the only variable.")
    try:
        lab = get_lab()
    except Exception as exc:
        st.error("Could not start the lab: " + friendly_error(exc))
        return
    tabs = st.tabs(["1 · Upload", "2 · Chunk", "3 · Inspector", "4 · Compare & score", "5 · Run all 125",
                    "6 · Results & export"])
    with tabs[0]:
        tab_upload(lab)
    with tabs[1]:
        tab_chunk(lab)
    with tabs[2]:
        tab_inspector(lab)
    with tabs[3]:
        tab_compare(lab)
    with tabs[4]:
        tab_batch(lab)
    with tabs[5]:
        tab_results(lab)


main()
