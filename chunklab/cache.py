"""Tiny SQLite key/value cache for embeddings and LLM outputs (assignment tip:
'cache embeddings and LLM chunk output so you do not pay twice')."""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path


def make_key(*parts) -> str:
    return hashlib.sha256("␟".join(str(p) for p in parts).encode("utf-8")).hexdigest()


class KVCache:
    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._mem: dict[str, bytes] = {}
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as con:
                con.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v BLOB)")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str) -> bytes | None:
        if not self.path:
            return self._mem.get(key)
        with self._lock, self._connect() as con:
            row = con.execute("SELECT v FROM kv WHERE k = ?", (key,)).fetchone()
        return row[0] if row else None

    def get_many(self, keys: list[str]) -> dict[str, bytes]:
        if not self.path:
            return {k: self._mem[k] for k in keys if k in self._mem}
        out: dict[str, bytes] = {}
        with self._lock, self._connect() as con:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                q = "SELECT k, v FROM kv WHERE k IN (%s)" % ",".join("?" * len(batch))
                out.update(dict(con.execute(q, batch).fetchall()))
        return out

    def set_many(self, items: dict[str, bytes]) -> None:
        if not items:
            return
        if not self.path:
            self._mem.update(items)
            return
        with self._lock, self._connect() as con:
            con.executemany("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", list(items.items()))

    def set(self, key: str, value: bytes) -> None:
        self.set_many({key: value})
