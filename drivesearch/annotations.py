"""Human review history, kept independently of replaceable model indexes."""
from __future__ import annotations

import sqlite3

KEY = ("path", "size", "modified", "timestamp_us", "predicted_label", "x1", "y1", "x2", "y2")
KEY_SQL = ", ".join(KEY)
FIELDS = KEY_SQL + ", confidence, status, corrected_label, revision, updated_at"
MATCH = " AND ".join(f"{name}=?" for name in KEY)
SAME_BOX = " AND ".join(f"newer.{name}=h.{name}" for name in KEY)
COLUMNS = """
    path TEXT NOT NULL, size INTEGER NOT NULL, modified INTEGER NOT NULL, timestamp_us INTEGER NOT NULL,
    predicted_label TEXT NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    confidence REAL NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','correct','relabeled','false_positive')),
    corrected_label TEXT, revision INTEGER NOT NULL, updated_at TEXT NOT NULL,
    CHECK ((status='relabeled') = (corrected_label IS NOT NULL))
"""


def attach(db, path):
    db.execute("ATTACH DATABASE ? AS annotations", (str(path),))
    db.execute("PRAGMA annotations.synchronous=FULL")


def initialize(db, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    attach(db, path)
    db.execute("BEGIN IMMEDIATE")
    db.execute(f"""CREATE TABLE IF NOT EXISTS annotations.decision_history (
        {COLUMNS}, PRIMARY KEY ({KEY_SQL}, revision)
    ) WITHOUT ROWID""")
    db.execute(f"""CREATE VIEW IF NOT EXISTS annotations.latest_decisions AS
        SELECT h.*, CASE h.status WHEN 'correct' THEN h.predicted_label
                                  WHEN 'relabeled' THEN h.corrected_label END AS human_label
        FROM decision_history h WHERE NOT EXISTS (
            SELECT 1 FROM decision_history newer WHERE {SAME_BOX} AND newer.revision>h.revision)""")

    legacy = db.execute("SELECT type FROM main.sqlite_schema WHERE name='review_decisions'").fetchone()
    if legacy and legacy[0] == "table":
        db.execute("ALTER TABLE main.review_decisions RENAME TO review_decision_cache")
    db.execute(f"""CREATE TABLE IF NOT EXISTS main.review_decision_cache (
        {COLUMNS}, PRIMARY KEY ({KEY_SQL})
    ) WITHOUT ROWID""")
    # Seed legacy decisions and recover either side of an interrupted cross-file commit.
    db.execute(f"""INSERT INTO annotations.decision_history ({FIELDS})
        SELECT {FIELDS} FROM main.review_decision_cache WHERE true
        ON CONFLICT ({KEY_SQL}, revision) DO NOTHING""")
    db.execute(f"""INSERT OR REPLACE INTO main.review_decision_cache ({FIELDS})
        SELECT {FIELDS} FROM annotations.latest_decisions EXCEPT
        SELECT {FIELDS} FROM main.review_decision_cache""")
    # Older editors can still read this view. Only the version that saves history can write.
    db.execute("CREATE VIEW IF NOT EXISTS main.review_decisions AS SELECT * FROM review_decision_cache")


def record(db, row, change, corrected):
    from fastapi import HTTPException

    key = (row["path"], row["size"], row["modified"], row["timestamp_us"], change.label, *change.box)
    latest = db.execute(f"""SELECT status, corrected_label, revision FROM annotations.decision_history
                            WHERE {MATCH} ORDER BY revision DESC LIMIT 1""", key).fetchone()
    state = dict(latest) if latest else dict(status="pending", corrected_label=None, revision=0)
    if (state["status"], state["corrected_label"]) == (change.status, corrected):
        return state
    if state["revision"] != change.revision:
        raise HTTPException(409, detail=dict(message="This box was edited in another tab. Its latest decision is shown.",
                                             **state))
    revision = state["revision"] + 1
    db.execute(f"""INSERT INTO annotations.decision_history ({FIELDS})
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))""",
               (*key, row["confidence"], change.status, corrected, revision))
    db.execute(f"""INSERT OR REPLACE INTO main.review_decision_cache ({FIELDS})
                   SELECT {FIELDS} FROM annotations.decision_history WHERE {MATCH} AND revision=?""",
               (*key, revision))
    return dict(status=change.status, corrected_label=corrected, revision=revision)


def report(store):
    with store.connect() as db:
        attach(db, store.annotations)
        db.execute("BEGIN")
        classes = [dict(r) for r in db.execute("""SELECT label, COUNT(*) AS reviewed,
            SUM(status='correct') AS correct, SUM(status='relabeled') AS relabeled,
            SUM(status='false_positive') AS false_positive FROM review_predictions
            WHERE status!='pending' GROUP BY label ORDER BY reviewed DESC, label""")]
        changes = [dict(r) for r in db.execute("""SELECT label, corrected_label, COUNT(*) AS count
            FROM review_predictions WHERE status='relabeled' GROUP BY label, corrected_label
            ORDER BY count DESC, label, corrected_label""")]
        stored = db.execute("SELECT COUNT(*) FROM annotations.latest_decisions WHERE status!='pending'").fetchone()[0]
        revisions = db.execute("SELECT COUNT(*) FROM annotations.decision_history").fetchone()[0]
        return dict(classes=classes, relabels=changes, saved=stored, revisions=revisions,
                    in_index=sum(r["reviewed"] for r in classes))


def backup(source, destination):
    from contextlib import closing

    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(destination)) as dst:
            src.backup(dst)
