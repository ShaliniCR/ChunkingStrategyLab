"""Scoring (assignment section 7), results storage and export (F7, F8).

Scores come from the human evaluator. To make 125 answers practical, each
answer also gets a *suggested* score from the required facts in
data/ground_truth.json; a suggestion is stored with score_source='auto' and
becomes 'manual' as soon as the evaluator saves a score.
"""
from __future__ import annotations

import codecs
import csv
import io
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path


from .config import ALL_STRATEGIES, GROUND_TRUTH_PATH, STRATEGIES, STRATEGY_LABELS

NOT_FOUND = "not found in the retrieved context"


# --------------------------------------------------------------------------- #
# Fact matching
# --------------------------------------------------------------------------- #
def normalise(text: str) -> str:
    t = text.lower()
    t = t.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    t = t.replace(" ", " ").replace("**", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # 3,020 -> 3020
    t = re.sub(r"(?<=\d)\s*-\s*(?=\d)", "-", t)  # 26 - 27 -> 26-27
    return re.sub(r"\s+", " ", t)


def contains(text_norm: str, needle: str) -> bool:
    n = normalise(needle).strip()
    if not n:
        return False
    pattern = re.escape(n)
    if n[0].isalnum():
        pattern = r"(?<![a-z0-9])" + pattern  # "15" must not match "150"
    if n[-1].isdigit():
        pattern += r"(?![0-9])"
    elif n[-1].isalpha() and len(n) <= 3:
        pattern += r"(?![a-z])"  # short words ("av", "vp", "leo") must be whole words
    return re.search(pattern, text_norm) is not None


def _alt_present(text_norm: str, alternatives: list) -> bool:
    for alt in alternatives:
        if isinstance(alt, list):
            if all(contains(text_norm, a) for a in alt):
                return True
        elif contains(text_norm, alt):
            return True
    return False


_NUM = re.compile(r"\d+(?:\.\d+)?")


def ungrounded_numbers(answer: str, context: str, question: str = "") -> list[str]:
    """Numbers in the answer that occur neither in the retrieved chunks nor in the question."""
    ctx = set(_NUM.findall(normalise(context))) | set(_NUM.findall(normalise(question)))
    out = []
    for n in _NUM.findall(normalise(answer)):
        if n not in ctx and n not in out:
            out.append(n)
    return out


def load_ground_truth(path: Path = GROUND_TRUTH_PATH) -> dict:
    """Optional file. Without it, no scores are suggested and every answer is
    scored by hand in the app (score_source stays empty until scored)."""
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def suggest_scores(qid: str, answer: str, retrieved_texts: list[str], gt: dict, question: str = "") -> dict:
    """Suggested rubric scores + retrieval hit for one answer."""
    spec = gt.get(qid)
    context = "\n".join(retrieved_texts)
    ctx_norm = normalise(context)
    ans_norm = normalise(answer or "")
    if not spec:
        return {}
    facts = spec["facts"]
    in_answer = [_alt_present(ans_norm, f["answer"]) for f in facts]
    in_chunks = [_alt_present(ctx_norm, f.get("chunk", f["answer"])) for f in facts]
    traps = [t for t in spec.get("traps", []) if contains(ans_norm, t)]
    n, got = len(facts), sum(in_answer)
    not_found = NOT_FOUND in ans_norm or not ans_norm.strip()
    if not_found or got == 0:
        correctness = 0
    elif got == n and not traps:
        correctness = 2
    else:
        correctness = 1
    if got == n:
        completeness = 2
    elif got >= n / 2 and got > 0:
        completeness = 1
    else:
        completeness = 0
    ungrounded = ungrounded_numbers(answer or "", context, question)
    grounding = 0 if ungrounded and not not_found else 1
    return {
        "correctness": correctness,
        "completeness": completeness,
        "grounding": grounding,
        "retrieval_hit": all(in_chunks),
        "missing_in_answer": [f["label"] for f, ok in zip(facts, in_answer) if not ok],
        "missing_in_chunks": [f["label"] for f, ok in zip(facts, in_chunks) if not ok],
        "trap_values": traps,
        "ungrounded_numbers": ungrounded,
    }


# --------------------------------------------------------------------------- #
# Results store
# --------------------------------------------------------------------------- #
SCORE_FIELDS = ("correctness", "completeness", "grounding", "retrieval_hit")


def record_key(settings_fp: str, qid: str, strategy: str) -> str:
    return f"{settings_fp}|{qid}|{strategy}"


class ResultsStore:
    """JSON file of answer records; written atomically after every change."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.records: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        """(Re)read from disk so the app and the CLI never overwrite each other's answers."""
        if not self.path.exists():
            return
        try:
            self.records = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            backup = self.path.with_suffix(".corrupt.json")
            self.path.replace(backup)
            self.records = {}

    def _save(self) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def get(self, settings_fp: str, qid: str, strategy: str) -> dict | None:
        return self.records.get(record_key(settings_fp, qid, strategy))

    def upsert(self, rec: dict) -> dict:
        key = record_key(rec["settings_fp"], rec["qid"], rec["strategy"])
        with self._lock:
            self._load()
            old = self.records.get(key, {})
            # a fresh answer never overwrites scores a human already entered for the same answer
            if old.get("score_source") == "manual" and old.get("answer") == rec.get("answer"):
                for f in SCORE_FIELDS + ("score_source", "notes"):
                    rec[f] = old.get(f, rec.get(f))
            rec["total"] = total_score(rec)
            rec["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.records[key] = rec
            self._save()
        return rec

    def set_scores(self, settings_fp: str, qid: str, strategy: str, correctness: int, completeness: int,
                   grounding: int, retrieval_hit: bool, notes: str = "") -> dict:
        _check_score("correctness", correctness, 2)
        _check_score("completeness", completeness, 2)
        _check_score("grounding", grounding, 1)
        key = record_key(settings_fp, qid, strategy)
        with self._lock:
            self._load()
            if key not in self.records:
                raise KeyError(f"No answer recorded for {qid} / {strategy}")
            rec = self.records[key]
            rec.update({"correctness": int(correctness), "completeness": int(completeness),
                        "grounding": int(grounding), "retrieval_hit": bool(retrieval_hit),
                        "notes": notes, "score_source": "manual"})
            rec["total"] = total_score(rec)
            rec["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._save()
            return rec

    def for_settings(self, settings_fp: str) -> list[dict]:
        return [r for r in self.records.values() if r.get("settings_fp") == settings_fp]

    def settings_fingerprints(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.records.values():
            out[r["settings_fp"]] = out.get(r["settings_fp"], 0) + 1
        return out


def _check_score(name: str, value, maximum: int) -> None:
    if value is None or int(value) != value or not 0 <= int(value) <= maximum:
        raise ValueError(f"{name} must be an integer between 0 and {maximum}")


def total_score(rec: dict) -> int | None:
    vals = [rec.get("correctness"), rec.get("completeness"), rec.get("grounding")]
    if any(v is None for v in vals):
        return None
    return int(sum(int(v) for v in vals))


# --------------------------------------------------------------------------- #
# Tables and export (plain Python + csv: no pandas, which some locked-down
# Windows machines block via Application Control)
# --------------------------------------------------------------------------- #
def _strategy_order(s: str) -> int:
    return ALL_STRATEGIES.index(s) if s in ALL_STRATEGIES else 99


def results_rows(records: list[dict]) -> list[dict]:
    rows = []
    for r in sorted(records, key=lambda r: (r["qid"], _strategy_order(r["strategy"]))):
        st = r.get("settings", {})
        row = {
            "doc_id": r["doc_id"], "qid": r["qid"], "question": r["question"],
            "strategy": r["strategy"], "answer": r.get("answer", ""),
            "correctness": r.get("correctness"), "completeness": r.get("completeness"),
            "grounding": r.get("grounding"), "total": r.get("total"),
            "retrieval_hit": r.get("retrieval_hit"), "score_source": r.get("score_source", ""),
            "notes": r.get("notes", ""), "error": r.get("error", ""),
        }
        retrieved = r.get("retrieved", [])
        for i in range(1, max(3, len(retrieved)) + 1):
            h = retrieved[i - 1] if i <= len(retrieved) else None
            row[f"chunk{i}_score"] = round(h["score"], 4) if h else ""
            row[f"chunk{i}_text"] = h["text"] if h else ""
        row.update({
            "answer_seconds": r.get("seconds"),
            "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
            "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
            "embed_model": f"{st.get('embed_provider')}:{st.get('embed_model')}",
            "chat_model": f"{st.get('chat_provider')}:{st.get('chat_model')}",
            "top_k": st.get("top_k"), "temperature": st.get("temperature"),
            "retrieval_mode": st.get("retrieval_mode"),
            "settings_fp": r["settings_fp"], "answered_at": r.get("answered_at"),
        })
        rows.append(row)
    return rows


def cost_rank_value(cost: dict) -> tuple:
    """Lower is cheaper: LLM tokens, then embedding inputs, then seconds."""
    tokens = (cost.get("prompt_tokens") or 0) + (cost.get("completion_tokens") or 0)
    return (tokens, cost.get("embedding_inputs") or 0, cost.get("seconds") or 0.0)


def matrix(records: list[dict], costs: dict | None = None, strategies: list[str] = STRATEGIES) -> dict:
    """Totals and retrieval hits per (document, strategy) plus the winner per
    document: highest total, ties broken by retrieval hits, then by cost
    (assignment section 7). Cells with no scored answer are None."""
    costs = costs or {}
    docs = sorted({r["doc_id"] for r in records})
    totals = {d: {s: None for s in strategies} for d in docs}
    hits = {d: {s: None for s in strategies} for d in docs}
    scored = {d: {s: 0 for s in strategies} for d in docs}
    for r in records:
        d, s = r["doc_id"], r["strategy"]
        if s not in strategies:
            continue
        total = r.get("total") if r.get("total") is not None else total_score(r)
        if total is not None:
            totals[d][s] = (totals[d][s] or 0) + total
            scored[d][s] += 1
        if r.get("retrieval_hit") is not None:
            hits[d][s] = (hits[d][s] or 0) + int(bool(r["retrieval_hit"]))
    winners = {}
    for d in docs:
        cands = [s for s in strategies if totals[d][s] is not None]
        if not cands:
            continue
        ranked = sorted(cands, key=lambda s: (-totals[d][s], -(hits[d][s] or 0),
                                              cost_rank_value(costs.get((d, s), {})), _strategy_order(s)))
        top = ranked[0]
        tied = [s for s in ranked if totals[d][s] == totals[d][top]]
        winners[d] = {
            "winner": top,
            "tied_on_score": tied if len(tied) > 1 else [],
            "complete": len(cands) == len(strategies) and all(scored[d][s] >= 5 for s in strategies),
        }
    return {"docs": docs, "strategies": strategies, "totals": totals, "hits": hits, "winners": winners}


def matrix_rows(m: dict) -> list[dict]:
    rows = []
    for d in m["docs"]:
        row = {"document": d}
        for s in m["strategies"]:
            row[STRATEGY_LABELS.get(s, s)] = m["totals"][d][s]
        w = m["winners"].get(d, {})
        row["Winner"] = STRATEGY_LABELS.get(w.get("winner", ""), "")
        if w.get("tied_on_score"):
            row["Winner"] += " (tie on score with " + ", ".join(
                STRATEGY_LABELS[s] for s in w["tied_on_score"] if s != w["winner"]) + ")"
        if w and not w.get("complete"):
            row["Winner"] += " [incomplete]"
        for s in m["strategies"]:
            row[f"hits: {STRATEGY_LABELS.get(s, s)}"] = m["hits"][d][s]
        rows.append(row)
    return rows


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x) for x in v)
    return v


def csv_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({k: _cell(r.get(k)) for k in fields})
    return buf.getvalue()


def csv_bytes(rows: list[dict]) -> bytes:
    # UTF-8 with BOM so that Excel shows accented text and symbols correctly
    return codecs.BOM_UTF8 + csv_text(rows).encode("utf-8")


def write_csv(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv_bytes(rows))
    return path


def export_csvs(records: list[dict], out_dir: Path, costs: dict | None = None,
                cost_rows: list[dict] | None = None) -> dict[str, Path]:
    out_dir = Path(out_dir)
    paths = {"results": write_csv(results_rows(records), out_dir / "results.csv"),
             "matrix": write_csv(matrix_rows(matrix(records, costs)), out_dir / "matrix.csv")}
    if cost_rows:
        paths["costs"] = write_csv(cost_rows, out_dir / "costs.csv")
    return paths
