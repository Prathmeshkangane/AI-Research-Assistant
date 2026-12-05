"""
One-time, idempotent schema update for Phase 3 (run it on your REAL MySQL database).

    python scripts/migrate_phase3.py --dry-run     # show what would happen
    python scripts/migrate_phase3.py               # do it

What it does
  1. db.create_all(): creates the NEW tables (search_history, paper_qa, reading_notes).
     It never alters existing tables, which is why step 3 exists.
  2. Finds duplicate saved papers (same user + paper) and keeps the oldest row.
  3. Adds the unique index uq_saved_user_paper on saved_papers(user_id, paper_id).

Safe to run repeatedly.  Take a database backup first (mysqldump).
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from sqlalchemy import inspect, text

INDEX_NAME = "uq_saved_user_paper"


def has_unique(inspector, table, columns):
    wanted = set(columns)

    for idx in inspector.get_indexes(table):
        if idx.get("unique") and set(idx["column_names"]) == wanted:
            return True

    for con in inspector.get_unique_constraints(table):
        if set(con["column_names"]) == wanted:
            return True

    return False


def duplicate_saved_ids(connection):
    """Row ids to delete: every saved paper after the first for each (user, paper)."""

    rows = connection.execute(text(
        "SELECT id, user_id, paper_id FROM saved_papers ORDER BY id"
    )).fetchall()

    seen, extra = set(), []

    for row_id, user_id, paper_id in rows:
        key = (user_id, paper_id)

        if key in seen:
            extra.append(row_id)
        else:
            seen.add(key)

    return extra


def migrate(db, dry_run=False):
    report = {"created_tables": [], "duplicates_removed": 0, "unique_index_added": False, "already_unique": False}

    inspector = inspect(db.engine)
    before = set(inspector.get_table_names())

    if not dry_run:
        db.create_all()

    after = set(inspect(db.engine).get_table_names()) if not dry_run else before
    report["created_tables"] = sorted(after - before)

    inspector = inspect(db.engine)

    if "saved_papers" not in inspector.get_table_names():
        return report

    if has_unique(inspector, "saved_papers", ["user_id", "paper_id"]):
        report["already_unique"] = True
        return report

    with db.engine.begin() as connection:
        extra = duplicate_saved_ids(connection)
        report["duplicates_removed"] = len(extra)

        if dry_run:
            return report

        for row_id in extra:
            connection.execute(text("DELETE FROM saved_papers WHERE id = :i"), {"i": row_id})

        connection.execute(text(
            f"CREATE UNIQUE INDEX {INDEX_NAME} ON saved_papers (user_id, paper_id)"
        ))
        report["unique_index_added"] = True

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from app import app
    from models import db

    with app.app_context():
        report = migrate(db, dry_run=args.dry_run)

    print(("[dry-run] " if args.dry_run else "") + str(report))


if __name__ == "__main__":
    main()
