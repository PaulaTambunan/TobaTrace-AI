"""Milestone 5: antarmuka web Gradio untuk TobaTrace AI.

Seluruh logika ada di src/webapp.py; berkas ini hanya menyusun tampilan dan menyambungkan event.

Tata letak (human-in-the-loop dan transparansi):
  kiri  : dialog (gr.Chatbot) dengan jawaban yang dialirkan, contoh skenario bisnis, kotak input,
          tombol Hentikan / Percakapan baru / Transkrip;
  kanan : accordion "Jejak penalaran ReAct" (<details> per langkah), "Sumber terverifikasi"
          (kartu sitasi dapat dibuka), "Status alat MCP", dan "Sesi".
Pengguna dapat menghentikan agen, menilai jawaban (👍/👎), membuka bukti, dan mengunduh transkrip.
"""
from __future__ import annotations

import inspect
from typing import Optional

import gradio as gr

from .webapp import (DISCLAIMER, AppConfig, Backend, SessionStore, TraceStep, neutralize_markup, render_header,
                     render_session, render_sources, render_status, render_tools, render_trace)

EXAMPLES = [
    ("🔎 Status lot", "Bagaimana status paket dokumen LOT-2026-0001? Apakah sudah siap diajukan?"),
    ("📚 Prosedur", "Apa yang harus dilakukan koperasi jika sebuah kebun terindikasi mengalami deforestasi?"),
    ("🧩 Lot bermasalah", "Lot LOT-2026-0010 gagal validasi. Apa masalahnya dan prosedur internal apa yang relevan untuk melengkapinya?"),
    ("🔗 Dokumen bertentangan", "Jelaskan dokumen yang saling bertentangan pada LOT-2026-0031."),
    ("📊 Ringkasan", "Berapa lot yang belum lengkap dokumennya?"),
]

CSS = """
:root { --tt-green:#2f6f4e; --tt-green-soft:#e6f2ea; --tt-coffee:#a8581a; --tt-amber:#f5a524; --tt-red:#c0392b;
        --tt-border:#d6d3d1; --tt-card:var(--block-background-fill,#fff); }
.gradio-container { max-width: 1480px !important; overflow-x: hidden; }
.tt-main-row { align-items: flex-start; gap: 16px; }
.tt-header { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap;
  padding:16px 22px; border-radius:16px; color:#fff;
  background:linear-gradient(120deg,#244f3a 0%,#2f6f4e 55%,#8a5a2b 130%); box-shadow:0 2px 10px rgba(0,0,0,.15); }
.tt-header h1 { margin:0; font-size:1.55rem; letter-spacing:.2px; color:#fff; }
.tt-header p { margin:2px 0 0; opacity:.9; font-size:.92rem; color:#fff; }
.tt-modebox { display:flex; flex-direction:column; gap:4px; align-items:flex-end; max-width:520px; }
.tt-mode { padding:3px 12px; border-radius:999px; font-weight:700; font-size:.78rem; letter-spacing:.8px; }
.tt-live { background:#d6f5e1; color:#14532d; } .tt-demo { background:#ffe3a3; color:#7a4a00; }
.tt-modenote { font-size:.78rem; opacity:.92; text-align:right; color:#fff; }
.tt-trace,.tt-sources,.tt-tools,.tt-sess { display:flex; flex-direction:column; gap:6px; }
.tt-empty { padding:14px; border:1px dashed var(--tt-border); border-radius:10px; font-size:.88rem; opacity:.75; }
details.tt-step,details.tt-src { border:1px solid var(--tt-border); border-left-width:4px; border-style:solid;
  border-radius:10px; background:var(--tt-card); padding:0; box-shadow:0 1px 2px rgba(0,0,0,.04); }
details.tt-step > summary,details.tt-src > summary { cursor:pointer; padding:8px 10px; list-style:none; display:flex;
  gap:8px; align-items:center; font-size:.86rem; }
details.tt-src > summary > b { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
details.tt-step > summary::-webkit-details-marker,details.tt-src > summary::-webkit-details-marker { display:none; }
details[open] > summary { border-bottom:1px solid var(--tt-border); }
details pre { margin:0; padding:10px; white-space:pre-wrap; word-break:break-word; font-size:.78rem; max-height:260px;
  overflow:auto; background:transparent; border:0; }
.tt-ico { font-size:1.05rem; } .tt-no { opacity:.55; font-variant-numeric:tabular-nums; }
.tt-sum { opacity:.75; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; flex:1; }
.tt-thought { border-left-color:#6b7bd6; } .tt-action { border-left-color:var(--tt-amber); }
.tt-observation { border-left-color:#8a8a8a; } .tt-guard { border-left-color:var(--tt-red); }
.tt-error { border-left-color:var(--tt-red); } .tt-final { border-left-color:var(--tt-green); }
.tt-src.tt-doc { border-left-color:var(--tt-green); } .tt-src.tt-tool { border-left-color:var(--tt-coffee); }
.tt-label { background:var(--tt-green); color:#fff; border-radius:6px; padding:1px 7px; font-weight:700; font-size:.78rem; }
.tt-src.tt-tool .tt-label { background:var(--tt-coffee); }
.tt-meta { padding:6px 10px 0; font-size:.78rem; opacity:.75; }
.tt-badge { font-size:.68rem; padding:1px 7px; border-radius:999px; margin-left:auto; }
.tt-cited { background:var(--tt-green-soft); color:#14532d; } .tt-read { background:#eee; color:#555; }
.tt-score { width:54px; height:6px; background:#e5e5e5; border-radius:4px; overflow:hidden; flex:none; }
.tt-score i { display:block; height:100%; background:var(--tt-green); }
.tt-verified { color:#14532d; background:var(--tt-green-soft); padding:6px 10px; border-radius:8px; font-size:.82rem; }
.tt-unverified { color:#7a4a00; background:#fff0cc; padding:6px 10px; border-radius:8px; font-size:.82rem; }
.tt-pills { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:2px; }
.tt-pill { font-size:.76rem; padding:2px 10px; border-radius:999px; background:#eee; color:#333; }
.tt-pill.tt-ok { background:var(--tt-green-soft); color:#14532d; } .tt-pill.tt-bad { background:#fde2df; color:#8f1d12; }
.tt-toolgrid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px; }
.tt-tool { display:flex; gap:10px; align-items:center; padding:7px 10px; border:1px solid var(--tt-border);
  border-radius:10px; background:var(--tt-card); }
.tt-tool b { font-size:.8rem; word-break:break-all; } .tt-tool small { display:block; opacity:.7; font-size:.74rem; }
.tt-tool.tt-running { border-color:var(--tt-amber); box-shadow:0 0 0 2px rgba(245,165,36,.25); }
.tt-tool.tt-error { border-color:var(--tt-red); }
.tt-status { display:flex; align-items:center; gap:8px; padding:6px 12px; border-radius:10px; font-size:.86rem;
  background:var(--tt-green-soft); color:#14532d; min-height:34px; }
.tt-status.tt-warn { background:#fff0cc; color:#7a4a00; } .tt-status.tt-err { background:#fde2df; color:#8f1d12; }
.tt-dot { width:9px; height:9px; border-radius:50%; background:currentColor; display:inline-block;
  animation:tt-pulse 1.1s ease-in-out infinite; }
.tt-status.tt-done .tt-dot { animation:none; }
.tt-running { display:flex; align-items:center; gap:8px; padding:6px 4px; font-size:.82rem; opacity:.8; }
@keyframes tt-pulse { 0%,100% { opacity:.25; transform:scale(.8);} 50% { opacity:1; transform:scale(1.1);} }
.tt-sess { font-size:.85rem; } .tt-footer { font-size:.78rem; opacity:.75; text-align:center; padding:6px 10px; }
.tt-chips { display:flex !important; flex-wrap:wrap !important; gap:6px !important; }
.tt-chips button { font-size:.8rem !important; flex:1 1 auto !important; min-width:max-content !important; padding:6px 10px !important; }
.tt-flash { animation:tt-flash 1.6s ease-out; }
@keyframes tt-flash { 0% { box-shadow:0 0 0 4px rgba(245,165,36,.75);} 100% { box-shadow:0 0 0 0 rgba(245,165,36,0);} }
.message a[href^="#src-"] { font-weight:700; text-decoration:none; background:var(--tt-green-soft); color:#14532d;
  border-radius:5px; padding:0 3px; margin:0 1px; font-size:.88em; }
@media (max-width: 860px) {
  html, body, .gradio-container { overflow-x:hidden !important; max-width:100% !important; }
  .tt-main-row { flex-direction:column !important; gap:12px !important; }
  .tt-col-left, .tt-col-right { width:100% !important; min-width:0 !important; flex:1 1 100% !important; }
  .tt-chips button { flex:1 1 100% !important; }
  .tt-toolgrid { grid-template-columns:1fr; }
  .tt-header { padding:12px 14px; } .tt-header h1 { font-size:1.25rem; } .tt-modebox { align-items:flex-start; }
  .tt-modenote { text-align:left; } .tt-sum { display:none; }
}
@media (prefers-reduced-motion: reduce) { .tt-dot { animation:none; } }
"""


# Klik penanda sitasi [S1]/[T1] pada jawaban -> buka kartu sumber terkait di panel kanan, gulir, dan sorot.
SRC_JS = """
<script>
document.addEventListener('click', function (e) {
  var a = e.target.closest && e.target.closest('a[href^="#src-"]');
  if (!a) return;
  e.preventDefault();
  var card = document.getElementById(a.getAttribute('href').slice(1));
  if (!card) return;
  var parent = card.parentElement && card.parentElement.closest('details');
  while (parent) { parent.open = true; parent = parent.parentElement && parent.parentElement.closest('details'); }
  card.open = true;
  card.scrollIntoView({behavior: 'smooth', block: 'center'});
  card.classList.remove('tt-flash'); void card.offsetWidth; card.classList.add('tt-flash');
}, true);
</script>
"""


def _theme():
    return gr.themes.Soft(primary_hue="emerald", secondary_hue="amber", neutral_hue="stone",
                          font=["ui-sans-serif", "system-ui", "Segoe UI", "Roboto", "sans-serif"])


# Gradio 6 memindahkan theme/css ke launch(); Gradio 5 menerimanya di gr.Blocks(). Mendukung keduanya.
_BLOCKS_TAKES_CSS = "css" in inspect.signature(gr.Blocks.__init__).parameters


def launch_kwargs() -> dict:
    """Argumen tema/CSS untuk ``demo.launch(**launch_kwargs())`` (kosong pada Gradio 5)."""
    return {} if _BLOCKS_TAKES_CSS else {"theme": _theme(), "css": CSS, "head": SRC_JS}


def _fmt_metrics(m: dict) -> str:
    bits = [f"⏱ {m['total_ms'] / 1000:.1f} dtk", f"{m['tool_calls']} alat", f"{m['llm_calls']} panggilan LLM"]
    if m.get("waited_s"):
        bits.append(f"menunggu kuota {m['waited_s']:.0f} dtk")
    bits.append("sitasi terverifikasi ✓" if m["grounding_ok"] else "sitasi belum terverifikasi ⚠")
    return " · ".join(bits)


def build_ui(backend: Backend) -> gr.Blocks:
    cfg: AppConfig = backend.cfg
    kwargs = {"theme": _theme(), "css": CSS, "head": SRC_JS} if _BLOCKS_TAKES_CSS else {}

    with gr.Blocks(title="TobaTrace AI — Copilot Kepatuhan EUDR", fill_width=True, **kwargs) as demo:
        sid = gr.State(None)
        gr.HTML(render_header(cfg))

        with gr.Row(equal_height=False, elem_classes="tt-main-row"):
            # ------------------------------------------------------------- kolom dialog
            with gr.Column(scale=7, min_width=340, elem_classes="tt-col-left"):
                chatbot = gr.Chatbot(
                    label="Dialog", height=520, autoscroll=True, show_label=False,
                    placeholder=("### Selamat datang 👋\nTanyakan **status dokumen sebuah lot** (mis. `LOT-2026-0001`) "
                                 "atau **prosedur EUDR** koperasi. Setiap jawaban disertai sumber yang dapat Anda periksa "
                                 "di panel kanan."),
                )
                status = gr.HTML(render_status(""), elem_id="tt-status")
                with gr.Row(elem_classes="tt-chips"):
                    chips = [gr.Button(label, size="sm", variant="secondary") for label, _ in EXAMPLES]
                msg = gr.Textbox(placeholder="Tulis pertanyaan Anda lalu tekan Enter…", show_label=False, lines=1,
                                 max_lines=4, autofocus=True, submit_btn=True,
                                 max_length=cfg.max_input_chars, container=False)
                with gr.Row():
                    stop_btn = gr.Button("⏹ Hentikan", variant="stop", size="sm")
                    new_btn = gr.Button("🗑 Percakapan baru", size="sm")
                    export_btn = gr.Button("📄 Siapkan transkrip", size="sm")
                export_file = gr.File(label="Transkrip (Markdown)", visible=False, interactive=False)

            # ------------------------------------------------------------- kolom transparansi
            with gr.Column(scale=5, min_width=320, elem_classes="tt-col-right"):
                with gr.Accordion("🧠 Jejak penalaran (ReAct)", open=True):
                    trace_html = gr.HTML(render_trace([]))
                with gr.Accordion("📚 Sumber terverifikasi", open=True):
                    sources_html = gr.HTML(render_sources([]))
                with gr.Accordion("🔧 Status alat & sistem", open=True):
                    tools_html = gr.HTML(render_tools(backend.board, backend))
                with gr.Accordion("ℹ️ Sesi", open=False):
                    session_html = gr.HTML("")

        gr.HTML(f'<div class="tt-footer">{DISCLAIMER}</div>')

        # ------------------------------------------------------------------ handler
        async def startup():
            """Pemanasan saat halaman dibuka: MCP, indeks RAG, dan model embedding siap sebelum pertanyaan pertama."""
            new_id = SessionStore.new_id()
            try:
                await backend.ensure_ready()
                note = render_status("Sistem siap.", "done")
            except Exception:  # noqa: BLE001 - UI tetap tampil dengan pesan jelas
                note = render_status("Sistem belum siap: server alat tidak dapat dihubungi. Muat ulang halaman.", "err")
            return new_id, note, render_tools(backend.board, backend), render_session(backend.store.get(new_id), cfg)

        async def respond(text, history, session_id):
            history = list(history or [])
            session_id = session_id or SessionStore.new_id()
            if not (text or "").strip():
                yield (gr.skip(), history, gr.skip(), gr.skip(), gr.skip(),
                       render_status("Tulis pertanyaan terlebih dahulu.", "warn"), gr.skip(), session_id)
                return
            history += [{"role": "user", "content": neutralize_markup(text)}, {"role": "assistant", "content": "…"}]
            steps: list[TraceStep] = []
            yield (gr.update(value=""), history, render_trace([], True), gr.skip(), gr.skip(),
                   render_status("Memulai…"), gr.skip(), session_id)
            async for ev in backend.ask_stream(session_id, text):
                if ev.kind == "status":
                    kind = "warn" if ev.payload.get("phase") == "quota" else "info"
                    yield (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), render_status(ev.text, kind),
                           gr.skip(), session_id)
                elif ev.kind == "step":
                    steps.append(ev.step)
                    running = ev.step.text.split("(")[0] if ev.step.kind == "action" else None
                    label = {"thought": "Agen menalar…", "action": f"Menjalankan alat {running}…",
                             "observation": "Membaca hasil alat…", "guard": "Memverifikasi sitasi…",
                             "final": "Menyusun jawaban…"}.get(ev.step.kind, "Bekerja…")
                    yield (gr.skip(), gr.skip(), render_trace(steps, ev.step.kind != "final"), gr.skip(),
                           render_tools(backend.board, backend, running), render_status(label), gr.skip(), session_id)
                elif ev.kind == "token":
                    history[-1] = {"role": "assistant", "content": ev.text}
                    yield (gr.skip(), history, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), session_id)
                elif ev.kind == "final":
                    p = ev.payload
                    body = ev.text if p.get("error") else f"{ev.text}\n\n<sub>{_fmt_metrics(p['metrics'])}</sub>"
                    history[-1] = {"role": "assistant", "content": body}
                    done = render_status(("Selesai · " if not p.get("error") else "Gagal · ") + _fmt_metrics(p["metrics"]),
                                         "err" if p.get("error") else "done", turn=p["session_turns"])
                    yield (gr.skip(), history, render_trace(steps, False),
                           render_sources(p["sources"], p["grounding"]["ok"]), render_tools(backend.board, backend), done,
                           render_session(backend.store.get(session_id), cfg), session_id)
                elif ev.kind == "error":
                    history[-1] = {"role": "assistant", "content": f"⚠️ {ev.text}"}
                    yield (gr.skip(), history, render_trace(steps, False), gr.skip(),
                           render_tools(backend.board, backend), render_status(ev.text, "err"), gr.skip(), session_id)

        def on_stop():
            return render_status("Dihentikan oleh pengguna. Anda dapat mengajukan pertanyaan baru.", "warn")

        def on_new(session_id):
            if session_id:
                backend.store.drop(session_id)
            new_id = SessionStore.new_id()
            return ([], render_trace([]), render_sources([]), render_tools(backend.board, backend),
                    render_status("Percakapan baru dimulai.", "done"), render_session(backend.store.get(new_id), cfg),
                    new_id, gr.update(value=None, visible=False))

        def on_export(session_id):
            path = backend.export_transcript(session_id) if session_id else None
            if not path:
                return gr.update(visible=False), render_status("Belum ada percakapan untuk diunduh.", "warn")
            return gr.update(value=path, visible=True), render_status("Transkrip siap diunduh.", "done")

        def on_like(session_id, evt: gr.LikeData):
            if session_id:
                backend.log_feedback(session_id, evt.index if isinstance(evt.index, int) else evt.index[0], evt.liked)

        # ------------------------------------------------------------------ sambungan event
        outs = [msg, chatbot, trace_html, sources_html, tools_html, status, session_html, sid]
        # trigger_mode="always_last": Enter yang ditekan saat jawaban masih mengalir tidak hilang (bawaan Gradio
        # "once" mengabaikannya diam-diam), melainkan diantrekan dan dijalankan setelah giliran berjalan selesai.
        submit_ev = msg.submit(respond, [msg, chatbot, sid], outs, concurrency_limit=16, concurrency_id="ask",
                               trigger_mode="always_last")
        chip_evs = []
        for btn, (_, prompt) in zip(chips, EXAMPLES):
            ev = btn.click(lambda p=prompt: p, None, msg, queue=False).then(
                respond, [msg, chatbot, sid], outs, concurrency_limit=16, concurrency_id="ask",
                trigger_mode="always_last")
            chip_evs.append(ev)
        stop_btn.click(on_stop, None, status, cancels=[submit_ev, *chip_evs], queue=False)
        new_btn.click(on_new, [sid], [chatbot, trace_html, sources_html, tools_html, status, session_html, sid, export_file],
                      cancels=[submit_ev, *chip_evs])
        export_btn.click(on_export, [sid], [export_file, status], queue=False)
        chatbot.like(on_like, [sid], None)
        demo.load(startup, None, [sid, status, tools_html, session_html])
        demo.queue(default_concurrency_limit=16)
    return demo
