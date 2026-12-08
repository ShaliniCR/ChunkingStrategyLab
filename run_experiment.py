"""Headless runner: chunk, index and answer all 125 questions, then export.

Examples
  python run_experiment.py                                  # settings from env/.env (default: local Ollama)
  python run_experiment.py --embed-provider openai --chat-provider openai
  python run_experiment.py --docs D4 --strategies structure recursive
  python run_experiment.py --ablation                       # stretch: D1 fixed-size overlap 0/40/80/160
  python run_experiment.py --chunk-only                     # build the 25 chunk sets and the cost table only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from chunklab.config import ALL_STRATEGIES, ROOT, SAMPLE_PDF_DIR, STRATEGIES, Settings
from chunklab.evaluation import ResultsStore, export_csvs, load_ground_truth, write_csv
from chunklab.pipeline import Lab, load_questions
from chunklab.runner import cost_rows, costs_by_key, run_experiment


def build_settings(args) -> Settings:
    return Settings.from_env(
        embed_provider=args.embed_provider, embed_model=args.embed_model,
        chat_provider=args.chat_provider, chat_model=args.chat_model,
        retrieval_mode=args.retrieval_mode, llm_prompt_version=args.llm_prompt,
    )


def progress(i, total, label):
    if i < total:
        print(f"[{i + 1:>3}/{total}] {label}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", default=str(SAMPLE_PDF_DIR))
    ap.add_argument("--embed-provider")
    ap.add_argument("--embed-model")
    ap.add_argument("--chat-provider")
    ap.add_argument("--chat-model")
    ap.add_argument("--retrieval-mode", choices=["dense", "hybrid"])
    ap.add_argument("--llm-prompt", choices=["v1", "v2"])
    ap.add_argument("--strategies", nargs="+", choices=ALL_STRATEGIES, default=STRATEGIES)
    ap.add_argument("--docs", nargs="+", help="e.g. D1 D4 (default: all)")
    ap.add_argument("--force", action="store_true", help="re-answer even if a result exists")
    ap.add_argument("--chunk-only", action="store_true")
    ap.add_argument("--ablation", action="store_true", help="D1 fixed-size overlap ablation")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--workspace", default=None)
    args = ap.parse_args(argv)

    settings = build_settings(args)
    lab = Lab(settings, args.workspace)
    docs = lab.load_sample_pdfs(Path(args.pdf_dir))
    print("Documents:", ", ".join(f"{d.doc_id}={d.name} ({d.page_count}p, {d.char_count} chars)" for d in docs))
    print("Settings:", json.dumps(settings.to_dict()), "fingerprint", settings.fingerprint())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.ablation:
        return run_ablation(args, out)

    doc_ids = args.docs or sorted(lab.docs)
    t0 = time.time()
    for d in doc_ids:
        for s in args.strategies:
            try:
                cs = lab.chunk(d, s)
                print(f"chunked {d}/{s}: {len(cs.chunks)} chunks in {cs.cost.get('seconds')}s")
            except Exception as exc:
                print(f"chunking FAILED {d}/{s}: {exc}", file=sys.stderr)
    if args.chunk_only:
        rows = cost_rows(lab, args.strategies)
        write_csv(rows, out / "costs.csv")
        print("wrote", out / "costs.csv")
        return 0

    store = ResultsStore(lab.ws / "results" / "results.json")
    gt = load_ground_truth()
    summary = run_experiment(lab, store, gt, load_questions(), args.strategies, doc_ids, args.force, progress)
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}), f"in {time.time() - t0:.0f}s")
    for e in summary["errors"]:
        print("ERROR:", e, file=sys.stderr)
    records = store.for_settings(settings.fingerprint())
    paths = export_csvs(records, out, costs_by_key(lab), cost_rows(lab, ALL_STRATEGIES))
    (out / "run_settings.json").write_text(json.dumps(
        {"settings": settings.to_dict(), "fingerprint": settings.fingerprint(),
         "documents": {d.doc_id: d.name for d in docs}}, indent=2), encoding="utf-8")
    for k, p in paths.items():
        print(f"wrote {k}: {p}")
    return 1 if summary["errors"] else 0


def run_ablation(args, out: Path) -> int:
    """Stretch goal: fixed-size overlap 0/40/80/160 on D1, everything else fixed."""
    gt = load_ground_truth()
    questions = load_questions()
    rows = []
    for overlap in (0, 40, 80, 160):
        settings = Settings.from_env(
            embed_provider=args.embed_provider, embed_model=args.embed_model,
            chat_provider=args.chat_provider, chat_model=args.chat_model, fixed_overlap=overlap)
        lab = Lab(settings, args.workspace)
        lab.load_sample_pdfs(Path(args.pdf_dir))
        store = ResultsStore(lab.ws / "results" / "ablation.json")
        run_experiment(lab, store, gt, questions, ["fixed"], ["D1"], args.force, progress)
        recs = store.for_settings(settings.fingerprint())
        rows.append({"overlap": overlap, "n_chunks": len(lab.chunk("D1", "fixed").chunks),
                     "total_score": sum(r.get("total") or 0 for r in recs),
                     "retrieval_hits": sum(bool(r.get("retrieval_hit")) for r in recs),
                     "answers": len(recs)})
        print(rows[-1])
    write_csv(rows, out / "ablation_d1_overlap.csv")
    print("wrote", out / "ablation_d1_overlap.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
