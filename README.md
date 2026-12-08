# Chunking Strategy Lab

A small RAG app that chunks five PDFs five different ways (fixed-size, semantic, recursive, document-structure-based, LLM-based), retrieves with each chunk set side by side, and scores 125 answers (5 documents × 5 questions × 5 strategies) to show which strategy suits which document structure.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # choose providers and add an API key if you use a hosted model

streamlit run app.py            # the UI
python run_experiment.py        # or: run all 125 answers headless and write outputs/*.csv
python -m pytest                # fully offline
```

**No API key?** Use local models through [Ollama](https://ollama.com):

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
ollama serve
```

That is the default configuration. To use a hosted model instead, set for example `CHUNKLAB_EMBED_PROVIDER=openai`, `CHUNKLAB_CHAT_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`, or pick them in the app's sidebar. You can also paste keys in the sidebar; they stay in memory for that session only.

## What the app does (assignment features)

| # | Where | How |
|---|---|---|
| F1 Upload | Tab 1 | Up to 5 PDFs at once (enforced in the UI and the library), or the bundled samples. Shows file name, pages and character count. |
| F2 Parse | `chunklab/pdf_parse.py` | PyMuPDF `dict` extraction. Every line keeps font size, bold flag and position. Running headers and footers are removed, lines are regrouped into paragraphs, paragraphs that cross a page break are rejoined, and headings are detected by size, bold and numbering, with levels. The structure is visible under "Parsed structure". |
| F3 Chunk | Tab 2 | All strategies on every document (25 chunk sets, plus the optional sixth variant). |
| F4 Inspector | Tab 3 | Chunk count, average, max and min length, a length chart, and a scrollable list of the chunks. |
| F5 Index | `chunklab/store.py` | One collection per chunk set, named like `d2_semantic`. Documents and strategies never share a collection. |
| F6 Compare | Tab 4 | One column per strategy: the answer plus the top-k chunks with cosine similarity scores. |
| F7 Score | Tabs 4 and 6 | Rubric widgets (correctness 0–2, completeness 0–2, grounding 0–1, retrieval hit). |
| F8 Export | Tab 6 and `run_experiment.py` | `results.csv` (every question, answer, the 3 retrieved chunks with scores, rubric scores, retrieval hit and settings), `matrix.csv` (5 × 5 totals, winner and hits), `costs.csv`. |

## Fixed experiment settings (assignment 5.1)

Chunking is the only variable. One `Settings` object (`chunklab/config.py`) serves all 25 chunk sets, and its fingerprint is stored with every answer. Changing any setting starts a separate result set, so results from different settings are never mixed.

| Setting | Value used for the included run |
|---|---|
| Embedding model | `gemini-embedding-001` via the Gemini API (3,072 dims; task type `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) |
| Vector store | Exact cosine search with NumPy, one collection per chunk set |
| Top-k | 3 |
| Chat model | `gemini-3.5-flash-lite` via the Gemini API, temperature 0 (used both for answers and for LLM-based chunking) |
| Answer prompt | Assignment 5.2, verbatim (`chunklab/pipeline.py`) |
| Retrieval | Dense (hybrid BM25 + dense is an optional stretch setting) |

Temperature 0 is the reason the run uses Gemini for chat: with `CHUNKLAB_CHAT_PROVIDER=anthropic`, temperature is not sent: current Claude models reject sampling parameters (anthropic SDK 2.x removed them). Requests use `output_config.effort = "low"` instead, and a refusal or a `max_tokens` cut-off is recorded as an error, not as an answer.

### Strategy parameters

| Strategy | Implementation | Parameters |
|---|---|---|
| Fixed-size | Character windows | 400 chars, overlap 80 |
| Semantic | Sentences (abbreviation-aware; fragments like "6." merged), each embedded with one neighbour on each side; a break where the cosine distance exceeds the 90th percentile; groups over the cap are split at their least-similar boundary | 90th percentile, max 1,500 chars, buffer 1 |
| Recursive | LangChain `RecursiveCharacterTextSplitter` semantics, re-implemented | 500 chars, overlap 50, separators `\n\n`, `\n`, `. `, ` ` |
| Structure-based | One chunk per section, starting with a heading breadcrumb (`5. Meals and Per Diem > 5.2 International Meals`); no size cap in the core run. A document without headings becomes one chunk, recorded as is (D1, D2, D5). | — |
| LLM-based | The document is sent as Markdown (headings marked `#`) with the chunking prompt; JSON reply parsed robustly. Up to 3 attempts: a retry if the reply is not a JSON array, or if the chunks keep under 80% of the document's distinct numbers (content dropped). Retries are counted in the cost log | Prompt v2 (below), 300–600 chars |
| *Structure + recursive* (stretch) | Split by headings, then split any section over 500 chars recursively, repeating the heading on every piece | 500 / 50 |

### LLM chunking prompt changes (assignment 5.3 asks to report them)

`v1` is the assignment prompt verbatim. The run uses `v2`, which adds:

1. **Rule 3:** lines starting with `#` are headings, and each chunk starts with its heading. If the document has no headings, none are added. This keeps "International" attached to D4's numbers.
2. **Rule 5:** messages may be newest-first, so use their dates to decide what is latest. A relative change (e.g. "one day later") must also be stated as the resulting value.
3. **Rule 7:** cover every fact; don't summarise lists away (the answer key warns that LLM chunking can drop list items).
4. **Rule 8:** for conversational text, drop From/Sent/To/Subject header lines and write plain statements naming who decided what and when.

An earlier v2 draft used "5.2 International Meals" as its example heading. The small local model then copied that heading onto every email chunk, so the example was removed. In the Gemini run, `gemini-3.5-flash-lite` first returned only D4's headings with no body text; the number-coverage check now rejects that and retries (D4 took 2 calls). Switch back to v1 in the sidebar or with `--llm-prompt v1`.

## Cost logging (assignment 5.4)

`costs.csv` and the Chunk tab log, per document and strategy:

- chunking time
- embedding inputs and API calls (semantic)
- LLM calls and prompt/completion tokens (LLM-based)
- chunk statistics
- for LLM-based, every number that appears in the chunks but not verbatim in the source, to catch paraphrased figures

Chunk sets, embeddings and LLM outputs are cached in `workspace/`, keyed by document hash, parameters and prompt text. A rerun doesn't pay twice, and the logged cost stays the cost measured the first time.

## Scoring

The rubric is assignment section 7, with a retrieval hit recorded per answer. The winner per document is the highest total, with ties broken by retrieval hits and then by cost (LLM tokens, then embedding inputs, then seconds).

Answers are scored by hand in the app. **Optional:** if you place a `data/ground_truth.json` with the required facts per question on your own machine (it is git-ignored and not in this repo), every answer also gets a **suggested** score. A suggestion includes:

- which facts are missing from the answer and from the chunks
- "trap" values, such as the domestic twin in D4 or a superseded figure
- numbers in the answer that aren't in the retrieved chunks

Suggestions are stored as `score_source = auto`. Saving a score in the UI makes it `manual`, and rerunning the same answer never overwrites a manual score. **Review the suggestions before submitting**: the results page warns while any `auto` scores remain.

## Results

`outputs/` holds the CSVs from the included local run (`qwen2.5:3b` + `nomic-embed-text` on a CPU laptop). A 3B model is much weaker than a hosted model, at LLM-based chunking especially: it drops boilerplate and resolves some references, but doesn't always derive values such as the moved offsite dates. Rerun with a stronger model for a fair LLM-based column. Changing the model creates a new result set; it doesn't overwrite this one.

## Stretch goals included

- **Structure + recursive** as a sixth strategy (Chunk tab, Inspector, Compare; not in the core matrix).
- **Hybrid retrieval** (BM25 + dense, reciprocal rank fusion): sidebar or `CHUNKLAB_RETRIEVAL_MODE=hybrid`.
- **Overlap ablation** for D1 fixed-size (0/40/80/160): `python run_experiment.py --ablation`, charted on the Results tab.

## Robustness notes

- Clear errors for an unreachable Ollama, a missing model, a missing API key, a non-PDF, a password-protected PDF, a scanned PDF with no text layer, invalid settings, and more than 5 files.
- An LLM chunking failure (invalid JSON twice) is recorded for that chunk set only; the run continues and can be resumed.
- `results.json` is written atomically and re-read before every write, so the app and the CLI can run at the same time. A corrupt file is backed up rather than lost.
- **No pandas at runtime.** Some locked-down Windows machines block pandas' compiled files through Application Control. Tables use pyarrow, with an HTML fallback; charts fall back to plain SVG; CSVs use the `csv` module (UTF-8 with BOM, so Excel opens them correctly).

## Project layout

```
app.py                 Streamlit UI
run_experiment.py      headless runner (--docs, --strategies, --force, --chunk-only, --ablation)
chunklab/
  config.py            settings, defaults, fingerprint
  pdf_parse.py         layout-aware parsing and heading detection
  chunkers.py          the five strategies, plus structure + recursive
  providers.py         Ollama / OpenAI / Gemini / Anthropic, plus offline test providers
  cache.py             SQLite cache for embeddings and LLM output
  store.py             vector collections, dense and hybrid search
  pipeline.py          Lab: documents -> chunks -> index -> retrieve -> answer
  evaluation.py        suggested scores, results store, matrix, CSV export
  runner.py            resumable 125-answer run
data/pdfs/             the five sample PDFs (unchanged)
data/questions.json    the 25 evaluation questions
data/ground_truth.json optional, local-only, git-ignored: required facts for suggested scores
tests/                 parser, chunkers, providers, store, pipeline, scoring, runner, UI (AppTest)
```
