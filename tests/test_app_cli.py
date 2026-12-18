"""Tes peluncur app.py: pengecekan prasyarat mode live dan pemilihan mode (tanpa meluncurkan server)."""
import importlib

import pytest


@pytest.fixture()
def app(monkeypatch):
    mod = importlib.import_module("app")
    monkeypatch.setattr(mod, "load_dotenv", lambda *a, **k: None)  # jangan baca .env milik developer
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return mod


def test_preflight_reports_missing_key_and_index(app, tmp_path):
    issues = app.preflight_live(tmp_path / "tidak-ada")
    assert len(issues) == 2 and "GEMINI_API_KEY" in issues[0] and "ingest.py" in issues[1]


def test_preflight_passes_with_key_and_index(app, tmp_path, monkeypatch):
    from src.offline import LexicalEmbedder
    from src.rag import index_with_embedder
    index_with_embedder(LexicalEmbedder(), db_path=tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert app.preflight_live(tmp_path) == []


def test_explicit_live_without_prerequisites_exits_2_with_help(app, capsys):
    assert app.main(["--mode", "live", "--no-browser"]) == 2
    err = capsys.readouterr().err
    assert "GEMINI_API_KEY" in err and "belum dapat dijalankan" in err
