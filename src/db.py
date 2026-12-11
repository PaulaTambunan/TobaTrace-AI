"""Milestone 4: basis data SQLite untuk server MCP.

Skema 3NF dengan primary key dan foreign key (operators, lots, labels, documents). Data diisi dari
CSV Milestone 2, tetapi server MCP membaca lewat SQL, sehingga lapisan data dapat diganti dengan
basis data operasional tanpa mengubah alat. Basis data dibuka read-only bila berupa berkas.

Bangun berkas: ``python -m src.db`` -> data/tobatrace.db
Bila berkas tidak ada, ``open_connection`` membangun basis data di memori dari CSV.
"""
from __future__ import annotations

import csv
import sqlite3
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from .dataset import DATA_DIR, Dataset
from .models import Document

DB_NAME = "tobatrace.db"

SCHEMA = """
CREATE TABLE operators (
    operator_id   TEXT PRIMARY KEY,
    operator_name TEXT NOT NULL UNIQUE
);
CREATE TABLE lots (
    lot_id TEXT PRIMARY KEY CHECK (lot_id GLOB 'LOT-[0-9][0-9][0-9][0-9]-[0-9][0-9][0-9][0-9]'),
    as_of  TEXT NOT NULL
);
CREATE TABLE labels (
    lot_id          TEXT PRIMARY KEY REFERENCES lots(lot_id),
    expected_status TEXT NOT NULL
        CHECK (expected_status IN ('VALID','INCOMPLETE','INVALID_DOCUMENT','INCONSISTENT')),
    defect          TEXT NOT NULL
);
CREATE TABLE documents (
    doc_id         TEXT PRIMARY KEY,
    lot_id         TEXT NOT NULL REFERENCES lots(lot_id),
    doc_type       TEXT NOT NULL,
    version        INTEGER NOT NULL CHECK (version >= 1),
    operator_id    TEXT REFERENCES operators(operator_id),
    issue_date     TEXT NOT NULL,
    valid_until    TEXT,
    signed         INTEGER NOT NULL CHECK (signed IN (0,1)),
    quality        REAL NOT NULL CHECK (quality BETWEEN 0 AND 1),
    hs_code        TEXT,
    country        TEXT,
    quantity_kg    REAL,
    risk_level     TEXT,
    reference_date TEXT,
    UNIQUE (lot_id, doc_type, version)
);
CREATE INDEX idx_documents_lot ON documents(lot_id);
"""


def _rows(path: Path) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _n(v: str) -> Optional[str]:
    return v if v != "" else None


def populate(conn: sqlite3.Connection, data_dir: Path) -> None:
    """Buat skema dan isi dari CSV (urutan baris CSV dipertahankan lewat rowid)."""
    data_dir = Path(data_dir)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO operators VALUES (?,?)",
                     [(r["operator_id"], r["operator_name"]) for r in _rows(data_dir / "operators.csv")])
    conn.executemany("INSERT INTO lots VALUES (?,?)",
                     [(r["lot_id"], r["as_of"]) for r in _rows(data_dir / "lots.csv")])
    if (data_dir / "labels.csv").exists():
        conn.executemany("INSERT INTO labels VALUES (?,?,?)",
                         [(r["lot_id"], r["expected_status"], r["defect"])
                          for r in _rows(data_dir / "labels.csv")])
    conn.executemany(
        "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(r["doc_id"], r["lot_id"], r["doc_type"], int(r["version"]), _n(r["operator_id"]),
          r["issue_date"], _n(r["valid_until"]), int(r["signed"]), float(r["quality"]),
          _n(r["hs_code"]), _n(r["country"]),
          float(r["quantity_kg"]) if r["quantity_kg"] else None,
          _n(r["risk_level"]), _n(r["reference_date"]))
         for r in _rows(data_dir / "documents.csv")])
    conn.commit()


def build_db(data_dir: Path = DATA_DIR, db_path: Optional[Path] = None) -> Path:
    """Bangun berkas SQLite baru dari CSV (menimpa berkas lama)."""
    data_dir = Path(data_dir)
    db_path = Path(db_path) if db_path else data_dir / DB_NAME
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        populate(conn, data_dir)
    finally:
        conn.close()
    return db_path


def open_connection(data_dir: Path = DATA_DIR) -> sqlite3.Connection:
    """Buka berkas ``tobatrace.db`` (read-only) bila ada; jika tidak, bangun di memori dari CSV."""
    data_dir = Path(data_dir)
    path = data_dir / DB_NAME
    if path.is_file():
        return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn = sqlite3.connect(":memory:")
    populate(conn, data_dir)
    return conn


def _d(s: Optional[str]) -> Optional[date]:
    return date.fromisoformat(s) if s else None


def load_dataset_sql(data_dir: Path = DATA_DIR) -> Dataset:
    """Padanan ``load_dataset`` yang membaca lewat SQL (hasil identik dengan jalur CSV)."""
    conn = open_connection(data_dir)
    try:
        operators: Dict[str, str] = dict(conn.execute(
            "SELECT operator_id, operator_name FROM operators ORDER BY rowid"))
        as_of = {k: date.fromisoformat(v) for k, v in conn.execute(
            "SELECT lot_id, as_of FROM lots ORDER BY rowid")}
        labels, defects = {}, {}
        for lot, status, defect in conn.execute(
                "SELECT lot_id, expected_status, defect FROM labels ORDER BY rowid"):
            labels[lot], defects[lot] = status, defect
        by_lot: Dict[str, List[Document]] = {lot: [] for lot in as_of}
        for (doc_id, lot, dtype, ver, op, issue, until, signed, quality, hs, country, qty, risk,
             ref) in conn.execute(
                "SELECT doc_id, lot_id, doc_type, version, operator_id, issue_date, valid_until, "
                "signed, quality, hs_code, country, quantity_kg, risk_level, reference_date "
                "FROM documents ORDER BY rowid"):
            by_lot[lot].append(Document(
                doc_id=doc_id, doc_type=dtype, lot_id=lot, issue_date=date.fromisoformat(issue),
                operator_name=operators.get(op, ""), hs_code=hs, country=country,
                quantity_kg=qty, valid_until=_d(until), signed=bool(signed), quality=quality,
                version=ver, risk_level=risk, reference_date=_d(ref)))
        return Dataset(operators, as_of, by_lot, labels, defects)
    finally:
        conn.close()


if __name__ == "__main__":  # python -m src.db [folder_data]
    import sys
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR
    out = build_db(folder)
    c = sqlite3.connect(out)
    print(f"{out}: " + ", ".join(
        f"{t}={c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]}"
        for t in ("operators", "lots", "labels", "documents")))
