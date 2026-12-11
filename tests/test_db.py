"""Basis data SQLite harus setara dengan jalur CSV dan menegakkan integritas."""
import sqlite3

import pytest

from src.dataset import DATA_DIR, evaluate, load_dataset
from src.db import build_db, load_dataset_sql, populate


def test_sql_loader_equals_csv_loader():
    a, b = load_dataset(), load_dataset_sql()
    assert a.operators == b.operators and a.as_of == b.as_of
    assert a.labels == b.labels and a.defects == b.defects
    assert a.docs_by_lot == b.docs_by_lot


def test_sql_dataset_matches_labels_for_all_300_lots():
    ds = load_dataset_sql()
    res = evaluate(ds)
    assert len(res) == 300
    assert all(rep.status == ds.labels[lot] for lot, (rep, _) in res.items())


def test_file_db_is_read_only_and_equal(tmp_path):
    import shutil
    for f in DATA_DIR.glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    path = build_db(tmp_path)
    assert load_dataset_sql(tmp_path).docs_by_lot == load_dataset().docs_by_lot
    ro = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("DELETE FROM documents")


def test_foreign_key_and_check_constraints():
    conn = sqlite3.connect(":memory:")
    populate(conn, DATA_DIR)
    conn.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO lots VALUES ('LOT-2026-0001', '2026-01-01')")  # PK duplikat
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO lots VALUES ('x; DROP TABLE lots', '2026-01-01')")  # CHECK
