"""
src/database.py
───────────────
All SQLite database interactions for Résonance.

Tables:
  instruments  — name, family (woodwind / brass / string / percussion)
  fingerprints — hash → instrument_id mapping

Usage:
  from src.database import setup_db, insert_instrument, insert_fingerprints, query_matches
"""

import os
import sqlite3

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "instrument_fingerprints.db")


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def setup_db():
    """Create tables and indexes if they don't exist."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS instruments (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            name    TEXT NOT NULL,
            family  TEXT NOT NULL,
            UNIQUE(name)
        );

        CREATE TABLE IF NOT EXISTS fingerprints (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            instrument_id INTEGER NOT NULL,
            hash          INTEGER NOT NULL,
            time_bin      INTEGER NOT NULL,
            freq_bin      INTEGER NOT NULL,
            FOREIGN KEY(instrument_id) REFERENCES instruments(id)
        );

        CREATE INDEX IF NOT EXISTS idx_hash ON fingerprints(hash);
    """)
    conn.commit()
    conn.close()


def insert_instrument(name: str, family: str) -> int:
    """Insert instrument if not present, return its id."""
    conn = get_connection()
    conn.execute(
        "INSERT OR IGNORE INTO instruments(name, family) VALUES (?, ?)",
        (name, family)
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM instruments WHERE name = ?", (name,)
    ).fetchone()
    conn.close()
    return row[0]


def insert_fingerprints(instrument_id: int, fingerprints: list):
    """Bulk insert fingerprints for one instrument."""
    conn = get_connection()
    conn.executemany(
        "INSERT INTO fingerprints(instrument_id, hash, time_bin, freq_bin) VALUES (?,?,?,?)",
        [(instrument_id, h, t, f) for h, t, f in fingerprints]
    )
    conn.commit()
    conn.close()


def query_matches(hashes: list[int], batch_size: int = 500) -> dict[tuple, int]:
    """
    Search fingerprint hashes against the database in batches.
    Returns dict of {(name, family): match_count}, sorted best first.
    """
    match_counts = {}
    conn = get_connection()

    for i in range(0, len(hashes), batch_size):
        batch        = hashes[i:i + batch_size]
        placeholders = ",".join("?" * len(batch))
        rows = conn.execute(f"""
            SELECT i.name, i.family, COUNT(*) as matches
            FROM fingerprints fp
            JOIN instruments i ON fp.instrument_id = i.id
            WHERE fp.hash IN ({placeholders})
            GROUP BY i.id
        """, batch).fetchall()

        for name, family, count in rows:
            key = (name, family)
            match_counts[key] = match_counts.get(key, 0) + count

    conn.close()
    return dict(sorted(match_counts.items(), key=lambda x: x[1], reverse=True))


def db_exists() -> bool:
    return os.path.exists(DB_PATH)


def get_all_instruments() -> list[tuple]:
    """Return list of (name, family) for all instruments in DB."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT name, family FROM instruments ORDER BY family, name"
    ).fetchall()
    conn.close()
    return rows


def get_fingerprint_count() -> int:
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) FROM fingerprints").fetchone()[0]
    conn.close()
    return count
