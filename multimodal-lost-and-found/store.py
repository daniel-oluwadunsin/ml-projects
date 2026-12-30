"""SQLite storage and cosine ranking for lost and found reports."""

import json
import os
import sqlite3
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

from encoders import fuse

DB_PATH = Path(os.environ.get(
    "LOST_FOUND_DB", Path(__file__).resolve().parent / "data" / "items.sqlite3"
))


def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('lost', 'found')),
            description TEXT NOT NULL,
            transcript TEXT NOT NULL,
            image BLOB,
            audio BLOB,
            vector TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS reviews (
            lost_id INTEGER NOT NULL REFERENCES reports(id),
            found_id INTEGER NOT NULL REFERENCES reports(id),
            decision TEXT NOT NULL CHECK (decision IN ('confirmed', 'dismissed')),
            PRIMARY KEY (lost_id, found_id)
        );
    """)
    return connection


def add_report(connection, kind, description, transcript, image, audio, vectors):
    vector = fuse(vectors).tolist()
    cursor = connection.execute(
        """INSERT INTO reports (kind, description, transcript, image, audio, vector)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (kind, description, transcript, image, audio, json.dumps(vector)),
    )
    connection.commit()
    return cursor.lastrowid


def reports(connection, kind=None):
    if kind:
        rows = connection.execute("SELECT * FROM reports WHERE kind = ? ORDER BY id DESC", (kind,))
    else:
        rows = connection.execute("SELECT * FROM reports ORDER BY id DESC")
    return [dict(row) for row in rows]


def matches(connection, report_id, limit=5):
    records = reports(connection)
    query = next((record for record in records if record["id"] == report_id), None)
    if query is None:
        raise ValueError("Report not found.")
    candidates = [record for record in records if record["kind"] != query["kind"]]
    if not candidates:
        return []
    scores = cosine_similarity(
        [json.loads(query["vector"])], [json.loads(record["vector"]) for record in candidates]
    )[0]
    ranked = sorted(zip(candidates, scores, strict=True), key=lambda pair: (-pair[1], pair[0]["id"]))
    return [(record, float(score)) for record, score in ranked[:limit]]


def review(connection, lost_id, found_id, decision):
    connection.execute(
        """INSERT INTO reviews (lost_id, found_id, decision) VALUES (?, ?, ?)
           ON CONFLICT(lost_id, found_id) DO UPDATE SET decision = excluded.decision""",
        (lost_id, found_id, decision),
    )
    connection.commit()


def decision_for(connection, lost_id, found_id):
    row = connection.execute(
        "SELECT decision FROM reviews WHERE lost_id = ? AND found_id = ?", (lost_id, found_id)
    ).fetchone()
    return row["decision"] if row else None
