"""Evidence store: every tool result is saved with an ID like E1, E2, ... scoped to one run.

Agents must cite these IDs. The critic later re-reads the stored evidence to check each claim.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from .config import DATA

DB = Path(os.environ.get("VERISIGNAL_EVIDENCE_DB", DATA / "evidence.sqlite"))  # override to analyse another machine's runs


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB, timeout=30)
    c.execute("""CREATE TABLE IF NOT EXISTS evidence (
        run_id TEXT, eid TEXT, tool TEXT, args TEXT, result TEXT, created REAL, PRIMARY KEY (run_id, eid))""")
    return c


def add(run_id: str, tool: str, args: dict, result: dict) -> str:
    with _conn() as c:
        n = c.execute("SELECT COUNT(*) FROM evidence WHERE run_id=?", (run_id,)).fetchone()[0]
        eid = f"E{n + 1}"
        c.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?)", (run_id, eid, tool, json.dumps(args), json.dumps(result), time.time()))
    return eid


def get(run_id: str, eid: str) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT tool, args, result FROM evidence WHERE run_id=? AND eid=?", (run_id, eid.strip("[] "))).fetchone()
    return None if row is None else {"eid": eid, "tool": row[0], "args": json.loads(row[1]), "result": json.loads(row[2])}


def all_for(run_id: str) -> list[dict]:
    with _conn() as c:
        rows = c.execute("SELECT eid, tool, args, result FROM evidence WHERE run_id=? ORDER BY created", (run_id,)).fetchall()
    return [{"eid": r[0], "tool": r[1], "args": json.loads(r[2]), "result": json.loads(r[3])} for r in rows]
