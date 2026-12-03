"""SQLite-lagring for Bannefilter: ordliste, opptak, programmer, transkripsjoner og treff.

Én delt tilkobling (WAL-modus) beskyttet av en lås, slik at både event-loopen,
FastAPI sin trådpool og bakgrunnsarbeideren kan bruke den trygt.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

MATCH_TYPES = ("stem", "exact", "allow")
REPLACEMENTS = ("beep", "silence", "recording")
REPLACEMENT_MODES = ("word", "category", "random")
DEFAULT_REPLACEMENT_MODE = "word"
STATUSES = (
    "queued",
    "fetching",
    "downloading",
    "transcribing",
    "matching",
    "building",
    "ready",
    "error",
)
BUSY_STATUSES = ("queued", "fetching", "downloading", "transcribing", "matching", "building")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS recordings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    duration_s REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    category   TEXT
);
CREATE TABLE IF NOT EXISTS words (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    word         TEXT NOT NULL UNIQUE COLLATE NOCASE,
    match        TEXT NOT NULL DEFAULT 'stem',
    replacement  TEXT NOT NULL DEFAULT 'beep',
    recording_id INTEGER REFERENCES recordings(id) ON DELETE SET NULL,
    enabled      INTEGER NOT NULL DEFAULT 1,
    category     TEXT
);
CREATE TABLE IF NOT EXISTS programs (
    id         TEXT PRIMARY KEY,
    url        TEXT NOT NULL,
    title      TEXT,
    duration_s REAL,
    hls_url    TEXT,
    status     TEXT NOT NULL DEFAULT 'queued',
    progress   REAL NOT NULL DEFAULT 0,
    error      TEXT,
    dirty      INTEGER NOT NULL DEFAULT 0,
    built_at   REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS transcripts (
    program_id TEXT PRIMARY KEY REFERENCES programs(id) ON DELETE CASCADE,
    data       TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS hits (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    program_id TEXT NOT NULL REFERENCES programs(id) ON DELETE CASCADE,
    word       TEXT NOT NULL,
    norm       TEXT,
    rule       TEXT,
    start      REAL NOT NULL,
    "end"      REAL NOT NULL,
    p          REAL,
    segment    INTEGER,
    context    TEXT,
    enabled    INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS hits_program ON hits(program_id, start);
"""


def clean_category(value: str | None) -> str | None:
    """Tom type (None, tom streng, bare mellomrom) lagres som NULL."""
    v = (value or "").strip()
    return v or None


def hit_key(start: float, word: str) -> tuple[float, str]:
    """Nøkkel for å kjenne igjen «samme» treff etter ny matching."""
    return (round(float(start), 2), (word or "").strip().lower())


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None, timeout=30
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Legger til kolonner som eldre databaser mangler."""
        for table, col, decl in (("words", "category", "TEXT"), ("recordings", "category", "TEXT")):
            cols = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if col not in cols:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------ helpers
    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _all(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def _one(self, sql: str, args: tuple = ()) -> dict | None:
        with self._lock:
            row = self._conn.execute(sql, args).fetchone()
            return dict(row) if row else None

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, args)

    # --------------------------------------------------------------- meta
    def get_meta(self, key: str) -> str | None:
        row = self._one("SELECT value FROM meta WHERE key=?", (key,))
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self._exec(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def get_replacement_mode(self) -> str:
        mode = self.get_meta("replacement_mode")
        return mode if mode in REPLACEMENT_MODES else DEFAULT_REPLACEMENT_MODE

    def set_replacement_mode(self, mode: str) -> None:
        self.set_meta("replacement_mode", mode)

    def categories(self) -> list[str]:
        """Typer som er i bruk (ord og opptak), sortert uten hensyn til store/små bokstaver."""
        rows = self._all("SELECT category FROM words WHERE category IS NOT NULL AND category<>'' "
                         "UNION SELECT category FROM recordings WHERE category IS NOT NULL AND category<>''")
        seen: dict[str, str] = {}
        for r in rows:
            seen.setdefault(r["category"].casefold(), r["category"])
        return sorted(seen.values(), key=str.casefold)

    # ----------------------------------------------------------- wordlist
    @staticmethod
    def _word(row: dict) -> dict:
        row["enabled"] = bool(row["enabled"])
        return row

    def list_words(self) -> list[dict]:
        return [self._word(r) for r in self._all("SELECT * FROM words ORDER BY word COLLATE NOCASE")]

    def get_word(self, word_id: int) -> dict | None:
        row = self._one("SELECT * FROM words WHERE id=?", (word_id,))
        return self._word(row) if row else None

    def find_word(self, word: str) -> dict | None:
        row = self._one("SELECT * FROM words WHERE word=? COLLATE NOCASE", (word.strip(),))
        return self._word(row) if row else None

    def add_word(self, word: str, match: str = "stem", replacement: str = "beep",
                 recording_id: int | None = None, enabled: bool = True,
                 category: str | None = None) -> dict:
        cur = self._exec(
            "INSERT INTO words(word, match, replacement, recording_id, enabled, category) "
            "VALUES(?,?,?,?,?,?)",
            (word.strip(), match, replacement, recording_id, int(enabled), clean_category(category)),
        )
        return self.get_word(cur.lastrowid)  # type: ignore[return-value]

    def update_word(self, word_id: int, **fields: Any) -> dict | None:
        allowed = {"word", "match", "replacement", "recording_id", "enabled", "category"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if "category" in sets:
            sets["category"] = clean_category(sets["category"])
        if "enabled" in sets:
            sets["enabled"] = int(bool(sets["enabled"]))
        if "word" in sets:
            sets["word"] = str(sets["word"]).strip()
        if sets:
            cols = ", ".join(f"{k}=?" for k in sets)
            self._exec(f"UPDATE words SET {cols} WHERE id=?", (*sets.values(), word_id))
        return self.get_word(word_id)

    def delete_word(self, word_id: int) -> bool:
        return self._exec("DELETE FROM words WHERE id=?", (word_id,)).rowcount > 0

    def seed_words(self, entries: list[dict]) -> None:
        with self.tx() as c:
            for e in entries:
                c.execute(
                    "INSERT OR IGNORE INTO words(word, match, replacement, category) "
                    "VALUES(?,?, 'beep', ?)",
                    (str(e["word"]).strip(), e.get("match", "stem"), clean_category(e.get("category"))),
                )

    def fill_missing_categories(self, entries: list[dict]) -> int:
        """Fyller inn type for ord uten type som finnes i standardlisten (migrering)."""
        n = 0
        with self.tx() as c:
            for e in entries:
                cat = clean_category(e.get("category"))
                if not cat:
                    continue
                n += c.execute(
                    "UPDATE words SET category=? WHERE word=? COLLATE NOCASE "
                    "AND (category IS NULL OR category='')",
                    (cat, str(e["word"]).strip()),
                ).rowcount
        return n

    # --------------------------------------------------------- recordings
    def list_recordings(self) -> list[dict]:
        return self._all("SELECT * FROM recordings ORDER BY id")

    def get_recording(self, rec_id: int) -> dict | None:
        return self._one("SELECT * FROM recordings WHERE id=?", (rec_id,))

    def add_recording(self, name: str, category: str | None = None) -> int:
        cur = self._exec(
            "INSERT INTO recordings(name, duration_s, created_at, category) VALUES(?, 0, ?, ?)",
            (name, time.time(), clean_category(category)),
        )
        return int(cur.lastrowid)

    def update_recording(self, rec_id: int, **fields: Any) -> dict | None:
        sets = {k: v for k, v in fields.items() if k in {"name", "category"}}
        if "category" in sets:
            sets["category"] = clean_category(sets["category"])
        if sets:
            cols = ", ".join(f"{k}=?" for k in sets)
            self._exec(f"UPDATE recordings SET {cols} WHERE id=?", (*sets.values(), rec_id))
        return self.get_recording(rec_id)

    def set_recording_duration(self, rec_id: int, duration_s: float) -> None:
        self._exec("UPDATE recordings SET duration_s=? WHERE id=?", (float(duration_s), rec_id))

    def delete_recording(self, rec_id: int) -> bool:
        """Sletter opptaket; ord som brukte det faller tilbake til pip."""
        with self.tx() as c:
            c.execute(
                "UPDATE words SET replacement='beep', recording_id=NULL WHERE recording_id=?",
                (rec_id,),
            )
            n = c.execute("DELETE FROM recordings WHERE id=?", (rec_id,)).rowcount
        return n > 0

    # ----------------------------------------------------------- programs
    @staticmethod
    def _program(row: dict) -> dict:
        row["dirty"] = bool(row["dirty"])
        return row

    def get_program(self, pid: str) -> dict | None:
        row = self._one(
            """SELECT p.*,
                      (SELECT COUNT(*) FROM hits h WHERE h.program_id=p.id) AS hits_total,
                      (SELECT COUNT(*) FROM hits h WHERE h.program_id=p.id AND h.enabled=1) AS hits_enabled
               FROM programs p WHERE p.id=?""",
            (pid,),
        )
        return self._program(row) if row else None

    def list_programs(self) -> list[dict]:
        rows = self._all(
            """SELECT p.*,
                      (SELECT COUNT(*) FROM hits h WHERE h.program_id=p.id) AS hits_total,
                      (SELECT COUNT(*) FROM hits h WHERE h.program_id=p.id AND h.enabled=1) AS hits_enabled
               FROM programs p ORDER BY p.created_at DESC"""
        )
        return [self._program(r) for r in rows]

    def add_program(self, pid: str, url: str) -> dict:
        now = time.time()
        self._exec(
            "INSERT INTO programs(id, url, status, progress, created_at, updated_at) "
            "VALUES(?, ?, 'queued', 0, ?, ?)",
            (pid, url, now, now),
        )
        return self.get_program(pid)  # type: ignore[return-value]

    def update_program(self, pid: str, **fields: Any) -> None:
        allowed = {"url", "title", "duration_s", "hls_url", "status", "progress",
                   "error", "dirty", "built_at"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if "dirty" in sets:
            sets["dirty"] = int(bool(sets["dirty"]))
        sets["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in sets)
        self._exec(f"UPDATE programs SET {cols} WHERE id=?", (*sets.values(), pid))

    def delete_program(self, pid: str) -> bool:
        with self.tx() as c:
            c.execute("DELETE FROM hits WHERE program_id=?", (pid,))
            c.execute("DELETE FROM transcripts WHERE program_id=?", (pid,))
            n = c.execute("DELETE FROM programs WHERE id=?", (pid,)).rowcount
        return n > 0

    def mark_all_dirty(self) -> None:
        self._exec("UPDATE programs SET dirty=1")

    def busy_program_ids(self) -> list[str]:
        q = ",".join("?" for _ in BUSY_STATUSES)
        rows = self._all(
            f"SELECT id FROM programs WHERE status IN ({q}) ORDER BY created_at", BUSY_STATUSES
        )
        return [r["id"] for r in rows]

    # -------------------------------------------------------- transcripts
    def get_transcript(self, pid: str) -> dict | None:
        row = self._one("SELECT data FROM transcripts WHERE program_id=?", (pid,))
        return json.loads(row["data"]) if row else None

    def has_transcript(self, pid: str) -> bool:
        """True bare for en fullstendig transkripsjon (en delvis fra fortløpende
        behandling har complete=false)."""
        t = self.get_transcript(pid)
        return t is not None and t.get("complete", True) is not False

    def save_transcript(self, pid: str, transcript: dict) -> None:
        self._exec(
            "INSERT INTO transcripts(program_id, data, created_at) VALUES(?,?,?) "
            "ON CONFLICT(program_id) DO UPDATE SET data=excluded.data, created_at=excluded.created_at",
            (pid, json.dumps(transcript, ensure_ascii=False), time.time()),
        )

    # --------------------------------------------------------------- hits
    @staticmethod
    def _hit(row: dict) -> dict:
        row["enabled"] = bool(row["enabled"])
        return row

    def list_hits(self, pid: str) -> list[dict]:
        return [self._hit(r) for r in self._all(
            "SELECT * FROM hits WHERE program_id=? ORDER BY start, id", (pid,))]

    def get_hit(self, hit_id: int) -> dict | None:
        row = self._one("SELECT * FROM hits WHERE id=?", (hit_id,))
        return self._hit(row) if row else None

    def set_hit_enabled(self, hit_id: int, enabled: bool) -> dict | None:
        hit = self.get_hit(hit_id)
        if not hit:
            return None
        with self.tx() as c:
            c.execute("UPDATE hits SET enabled=? WHERE id=?", (int(bool(enabled)), hit_id))
            c.execute("UPDATE programs SET dirty=1, updated_at=? WHERE id=?",
                      (time.time(), hit["program_id"]))
        return self.get_hit(hit_id)

    def replace_hits(self, pid: str, hits: list[dict]) -> list[dict]:
        """Erstatter treffene for et program, men beholder brukerens av/på-valg
        for treff som fortsatt finnes (samme start-tid + ord). Treff som ble
        beholdt får også samme id."""
        with self.tx() as c:
            # Gjenkjenn «samme» treff på ord + omtrent samme tid. Toleransen trengs
            # fordi finjustering av tidskoder kan flytte starten noen tideler.
            old = [dict(r) for r in c.execute(
                "SELECT id, start, word, enabled FROM hits WHERE program_id=?", (pid,)).fetchall()]
            c.execute("DELETE FROM hits WHERE program_id=?", (pid,))
            for h in hits:
                word = (h.get("word") or "").strip().lower()
                cands = [r for r in old if (r["word"] or "").strip().lower() == word
                         and abs(r["start"] - float(h["start"])) <= 0.6]
                prev = None
                if cands:
                    best = min(cands, key=lambda r: abs(r["start"] - float(h["start"])))
                    old.remove(best)
                    prev = (best["id"], best["enabled"])
                hit_id, enabled = prev if prev else (None, 1)
                c.execute(
                    'INSERT INTO hits(id, program_id, word, norm, rule, start, "end", p, segment, '
                    "context, enabled) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (hit_id, pid, h.get("word", ""), h.get("norm"), h.get("rule"),
                     float(h["start"]), float(h["end"]), h.get("p"), h.get("segment"),
                     h.get("context"), enabled),
                )
        return self.list_hits(pid)
