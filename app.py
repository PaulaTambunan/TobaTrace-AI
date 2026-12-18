"""TobaTrace AI, Milestone 5: aplikasi web Gradio (dashboard copilot kepatuhan EUDR).

Jalankan dari akar repositori:

    uv run python app.py                 # mode otomatis: LIVE bila GEMINI_API_KEY ada, selain itu DEMO
    uv run python app.py --mode live     # wajib live: butuh GEMINI_API_KEY dan indeks `python src/ingest.py`
    uv run python app.py --mode demo     # latihan tanpa API (LLM berbasis aturan, ditandai MODE DEMO)
    uv run python app.py --port 8000 --no-browser

Tekan Ctrl+C untuk berhenti.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # agar `python app.py` dapat mengimpor paket src

from src.llm_clients import DEFAULT_GEMINI_MODEL, load_dotenv  # noqa: E402
from src.webapp import AppConfig, Backend  # noqa: E402


def preflight_live(chroma_path: Path) -> list[str]:
    """Daftar masalah yang menghalangi mode live (kosong = siap)."""
    issues = []
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        issues.append("GEMINI_API_KEY belum diatur. Salin .env.example menjadi .env lalu isi kunci dari "
                      "https://aistudio.google.com/apikey")
    try:
        import chromadb

        chromadb.PersistentClient(path=str(chroma_path)).get_collection("enterprise_kb")
    except Exception:  # noqa: BLE001
        issues.append(f"Indeks ChromaDB belum ada di {chroma_path}. Jalankan: uv run python src/ingest.py")
    return issues


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TobaTrace AI web (Gradio)", formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", choices=["auto", "live", "demo"], default="auto", help="auto: live bila ada API key")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="jangan buka browser otomatis")
    ap.add_argument("--share", action="store_true", help="buat tautan publik sementara Gradio (hati-hati data)")
    ap.add_argument("--rpm", type=int, default=12, help="batas panggilan LLM per menit (kuota gratis Gemini: 15)")
    ap.add_argument("--demo-latency", type=float, default=0.35,
                    help="latensi simulasi per panggilan LLM pada MODE DEMO (detik), agar streaming terlihat")
    ap.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    args = ap.parse_args(argv)

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "mcp", "fastmcp", "FastMCP", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = AppConfig(mode="demo", model=args.model, rpm=args.rpm, chroma_path=ROOT / "data" / "chroma_db",
                    demo_latency=args.demo_latency)
    has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    mode = args.mode if args.mode != "auto" else ("live" if has_key else "demo")
    if mode == "live":
        issues = preflight_live(cfg.chroma_path)
        if issues and args.mode == "live":
            print("Mode live belum dapat dijalankan:\n  - " + "\n  - ".join(issues), file=sys.stderr)
            return 2
        if issues:  # auto: turun ke demo dengan pemberitahuan jelas
            print("Peringatan: beralih ke MODE DEMO karena:\n  - " + "\n  - ".join(issues), file=sys.stderr)
            mode = "demo"
    cfg.mode = mode
    print(f"TobaTrace AI: mode {mode.upper()}" + (f", model {cfg.model}" if mode == "live" else
                                                  " (LLM berbasis aturan; bukan Gemini)"))

    import gradio as gr  # impor lambat setelah validasi argumen

    from src.ui import build_ui, launch_kwargs

    backend = Backend(cfg)
    demo = build_ui(backend)
    try:
        demo.launch(server_name=args.host, server_port=args.port, inbrowser=not args.no_browser, share=args.share,
                    show_error=False, quiet=False, **launch_kwargs())
    except KeyboardInterrupt:
        pass
    finally:
        print("\nTobaTrace AI dihentikan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
