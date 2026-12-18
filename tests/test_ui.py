"""Tes antarmuka Gradio (Milestone 5): UI diluncurkan sungguhan di port acak dan dipanggil lewat klien HTTP.
Tanpa jaringan eksternal dan tanpa browser (uji browser ada di benchmarks/ui_e2e.py)."""
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

gradio = pytest.importorskip("gradio")
from gradio_client import Client  # noqa: E402

from src.mcp_server import mcp  # noqa: E402
from src.offline import OFFLINE_THRESHOLD, LexicalEmbedder  # noqa: E402
from src.rag import Retriever  # noqa: E402
from src.ui import CSS, EXAMPLES, build_ui, launch_kwargs  # noqa: E402
from src.webapp import AppConfig, Backend  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(kb_dir, tmp_path_factory):
    logs = tmp_path_factory.mktemp("uilogs")
    backend = Backend(AppConfig(mode="demo", log_dir=Path(logs), stream_delay=0),
                      retriever=Retriever(kb_dir, threshold=OFFLINE_THRESHOLD, embed_fn=LexicalEmbedder()),
                      transport=mcp)
    demo = build_ui(backend)
    port = free_port()
    demo.launch(prevent_thread_lock=True, quiet=True, server_name="127.0.0.1", server_port=port, **launch_kwargs())
    yield f"http://127.0.0.1:{port}/", backend, demo
    demo.close()


def client(url):
    return Client(url, verbose=False)


def ask(c, text, history=None):
    return c.predict(text, history or [], api_name="/respond")


def last_text(out):
    msg = out[1][-1]["content"]
    return msg if isinstance(msg, str) else "".join(p.get("text", "") for p in msg)


def test_ui_declares_required_panels_and_controls(server):
    cfg = json.dumps(server[2].get_config_file(), ensure_ascii=False, default=str)
    for expected in ["Jejak penalaran (ReAct)", "Sumber terverifikasi", "Status alat", "Hentikan", "Percakapan baru",
                     "Siapkan transkrip", "MODE DEMO"]:
        assert expected in cfg, expected
    assert len(EXAMPLES) == 5 and all(len(e) == 2 for e in EXAMPLES)  # skenario bisnis siap klik


def test_streaming_endpoint_returns_answer_trace_and_sources(server):
    out = ask(client(server[0]), "Bagaimana status paket dokumen LOT-2026-0001?")
    assert "VALID" in last_text(out) and "[T1]" in last_text(out)
    trace, sources, tools, status = out[2], out[3], out[4], out[5]
    assert "validate_lot" in trace and "tt-final" in trace
    assert "tt-verified" in sources and "T1" in sources
    assert "MCP: terhubung" in tools and "Selesai" in status


def test_rag_question_gets_document_sources_with_scores(server):
    out = ask(client(server[0]), "Apa yang harus dilakukan jika kebun terindikasi deforestasi?")
    assert "[S1]" in last_text(out) and "dikutip" in out[3] and "tt-score" in out[3] and "SOP-07" in out[3]


def test_empty_input_warns_without_error(server):
    out = ask(client(server[0]), "   ")
    assert "Tulis pertanyaan" in out[5]


def test_out_of_domain_is_refused_over_http(server):
    out = ask(client(server[0]), "Bagaimana resep rendang padang?")
    assert "tidak ditemukan" in last_text(out) and "[S1]" not in last_text(out)


def test_html_panels_never_contain_injected_markup(server):
    out = ask(client(server[0]), "<script>alert(1)</script><img src=x onerror=alert(1)> status LOT-2026-0001")
    for panel in out[2:7]:
        assert "<script>" not in panel and "<img" not in panel


def test_two_clients_have_isolated_context(server):
    a, b = client(server[0]), client(server[0])
    out_a1 = ask(a, "Bagaimana status LOT-2026-0010?")
    out_a2 = ask(a, "Dokumen apa saja yang dimiliki lot tadi?", out_a1[1])
    out_b = ask(b, "Dokumen apa saja yang dimiliki lot tadi?")
    assert "dokumen terdaftar" in last_text(out_a2) and "LOT-2026-0010" in out_a2[2]
    assert "LOT-2026-0010" not in out_b[2] and "dokumen terdaftar" not in last_text(out_b)


def test_eight_simultaneous_clients_all_succeed(server):
    qs = ["Status LOT-2026-0001?", "Status LOT-2026-0010?", "Berapa lot yang belum lengkap?", "Halo",
          "Apa yang harus dilakukan jika kebun terindikasi deforestasi?", "Masa berlaku dokumen LOT-2026-0006",
          "Resep rendang", "Status LOT-2026-0023?"]
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda q: ask(client(server[0]), q), qs))
    assert len(outs) == 8 and all(last_text(o).strip() and "Selesai" in o[5] for o in outs)


def test_new_conversation_and_transcript_endpoints(server):
    c = client(server[0])
    ask(c, "Status LOT-2026-0001?")
    exp = c.predict(api_name="/on_export")
    assert "Transkrip siap" in exp[1]
    path = Path(exp[0]["value"])  # Gradio menyalin berkas ke folder sementaranya dan mengembalikan jalurnya
    assert exp[0]["visible"] is True and path.exists() and "Transkrip TobaTrace AI" in path.read_text(encoding="utf-8")
    new = c.predict(api_name="/on_new")
    assert new[0] == [] and "Percakapan baru" in new[4]
    assert "Belum ada percakapan" in c.predict(api_name="/on_export")[1]  # sesi baru kosong


def test_launch_kwargs_and_css_contract():
    kw = launch_kwargs()
    assert kw == {} or {"theme", "css"} <= set(kw)
    from src.ui import SRC_JS
    assert 'a[href^="#src-"]' in SRC_JS and ".open = true" in SRC_JS.replace("card.open = true", ".open = true")
    assert ("head" in kw) or kw == {}  # Gradio 6: JS lewat launch(head=...); Gradio 5: lewat Blocks(head=...)
    for cls in [".tt-step", ".tt-src", ".tt-tool", ".tt-status", ".tt-header", "@media (max-width: 860px)",
                "prefers-reduced-motion"]:
        assert cls in CSS
