# TobaTrace — EUDR Compliance Copilot

> Proyek PjBL mata kuliah **10S3001 Kecerdasan Buatan**, Program Studi Sarjana Sistem Informasi, Institut Teknologi Del — Semester Gasal 2026/2027.

TobaTrace adalah purwarupa copilot untuk membantu koperasi dan eksportir kopi
arabika Sumatera menyiapkan kepatuhan ekspor terhadap EU Deforestation
Regulation (EUDR). Repositori saat ini memuat baseline pencarian rute dari
Milestone 1 dan validasi paket dokumen ekspor per lot dari Milestone 2.

## Status Milestone

| Milestone | Status | Cakupan |
|---|---|---|
| M1 (W02) | Selesai | Problem framing, PEAS, dan baseline pencarian rute UCS/A*. |
| M2 (W04) | Selesai | Solver kendala dokumen EUDR berbasis CSP, dataset sintetis, tes, dan benchmark. |
| M3 (W07) | Selesai | Knowledge base dan vector search (ChromaDB). |
| M4 (W11) | Selesai | Pipeline AI agent: LLM Gemini, RAG, dan alat MCP. |
| M5 (W13) | Belum dikerjakan | Antarmuka web interaktif (Gradio). |

## Cakupan validasi dokumen

Solver memodelkan satu variabel untuk setiap slot dokumen EUDR dan memilih
kandidat dokumen yang memenuhi validasi individual serta konsistensi antar
dokumen. Mesin CSP menyediakan AC-3, backtracking, MRV, forward checking, dan
branch and bound.

Pemeriksaan meliputi kelengkapan slot, tanda tangan DDS, mutu ekstraksi,
masa berlaku, format dan kecocokan HS code, negara, kuantitas, urutan tanggal,
operator, neraca massa, serta mitigasi risiko bersyarat. Hasil validasi
mencakup `VALID`, `INCOMPLETE`, `INVALID_DOCUMENT`, `INCONSISTENT`, dan
`TIMEOUT`.

Ruang lingkup Milestone 2 **hanya validasi dokumen**. Komputasi dan validasi
geolokasi tidak diimplementasikan. Katalog aturan di
`data/reference/eudr_official_dds_validation_rules.csv` mencatat aturan yang
dimodelkan, dimodelkan sebagian, dan di luar cakupan; solver bukan implementasi
lengkap seluruh validasi sistem EUDR.

## Struktur repositori

```text
src/
  search_baseline.py   # baseline UCS dan A* (M1)
  models.py            # dataclass dokumen dan katalog slot EUDR
  csp_engine.py        # mesin CSP generik: AC-3 dan pencarian
  solver.py            # validasi paket dokumen EUDR
  generator.py         # paket sintetis untuk uji solver
  dataset.py           # pemuat, pemeriksa integritas, dan evaluasi dataset
data/
  operators.csv        # operator fiktif
  lots.csv             # lot dan tanggal validasi
  documents.csv        # dokumen sintetis
  labels.csv           # label kebenaran untuk evaluasi
  tobatrace.db         # SQLite (3NF, PK/FK) hasil `python -m src.db`; dibaca server MCP
  template_data_riil/  # template header untuk data mitra
  reference/           # katalog aturan validasi resmi EU
tests/                 # tes baseline, mesin CSP, solver, dan dataset
benchmarks/            # benchmark sensitivitas dan evaluasi dataset
docs/                  # log, grafik, dan hasil evaluasi benchmark
```

## Menyiapkan environment

Repositori memakai Python 3.11 atau lebih baru dan `uv`:

```bash
git clone https://github.com/PaulaTambunan/TobaTrace-AI.git
cd TobaTrace-AI
uv sync
```

Alternatif menggunakan `pip`:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Menjalankan dan menguji

Jalankan semua tes:

```bash
uv run pytest -q
```

Periksa integritas dan distribusi status dataset:

```bash
uv run python -m src.dataset
```

Pada dataset sintetis yang disertakan, hasil yang diharapkan adalah integritas
`BERSIH` dengan 300 lot: 223 `VALID`, 31 `INVALID_DOCUMENT`, 31
`INCONSISTENT`, dan 15 `INCOMPLETE`.

Evaluasi dataset terhadap label:

```bash
uv run --with matplotlib python -m benchmarks.eval_dataset
```

Jalankan benchmark sensitivitas solver dan hasilkan grafik, JSON, serta log di
`docs/`:

```bash
uv run --with matplotlib python -m benchmarks.run_sensitivity
```

Jumlah simpul dan revisi AC-3 dapat dibandingkan antarmesin; waktu benchmark
bervariasi menurut perangkat.

Contoh menjalankan solver pada satu paket sintetis:

```python
from src.generator import AS_OF, make_valid_package
from src.solver import validate_package

report = validate_package(make_valid_package(), as_of=AS_OF)
print(report.summary())
```

## Dataset dan privasi

CSV dalam `data/` adalah **data sintetis deterministik** (seed 42), bukan data
transaksi eksportir nyata. Operator dan nilai lot bersifat fiktif. Label pada
`labels.csv` digunakan untuk mengukur hasil solver. Untuk data mitra, gunakan
template di `data/template_data_riil/`, anonimkan identitas pribadi, dan jangan
unggah dokumen transaksi asli atau rahasia ke repositori publik. Dataset tanpa
label dapat diperiksa dengan memberikan path folder ke `src.dataset`.

## Milestone 1: problem framing dan PEAS

Permasalahan awal proyek adalah membantu koperasi merencanakan rute logistik
kopi dari lokasi rantai pasok menuju Pelabuhan Belawan dengan biaya/jarak yang
lebih efisien dan keputusan yang dapat diaudit. Baseline M1 memodelkan jaringan
sebagai graf dan membandingkan Uniform Cost Search (UCS) dengan A*.

| Elemen PEAS | Spesifikasi |
|---|---|
| **Performance measure** | Rute valid, biaya/jarak total minimum, biaya A* konsisten dengan UCS, dan jumlah simpul tercatat. |
| **Environment** | Kebun, pengumpul, pengolahan, gudang, hub logistik, dan pelabuhan; graf diketahui dan baseline bersifat deterministik. |
| **Actuators** | Menghasilkan rute rekomendasi, total biaya, dan peringatan saat rute tidak ditemukan. |
| **Sensors** | Graf adjacency, koordinat lokasi, biaya/jarak edge, titik awal, dan titik tujuan. |

Formulasi baseline: keadaan adalah lokasi, aksi adalah perpindahan ke tetangga,
transisi mengikuti edge graf, goal adalah Pelabuhan Belawan, dan biaya edge
mewakili estimasi jarak/biaya logistik. Validasi dokumen EUDR ditambahkan pada
M2 sebagai kemampuan terpisah; geolokasi belum dihitung oleh solver dokumen.

## Tim

| Nama | NIM | Peran |
|---|---|---|
| Joice | 12S24020 | AI Architecture & Model Lead |
| Paula Tambunan | 12S24025 | Data & Knowledge Engineer; QA, Evaluation & Ethics Lead |
| Ester | 12S24050 | Integration & Interface Engineer |

Laporan akademik dikumpulkan melalui ECourse sesuai format tugas. Dokumen
laporan tidak menjadi dependensi runtime.

## Lisensi

Untuk keperluan akademik; lihat berkas [LICENSE](./LICENSE).

## Milestone 3: Basis Pengetahuan Korpus & Vector Semantic Search

### Komponen
| Berkas | Fungsi |
|---|---|
| `data/corpus/*.txt` | Korpus 12 dokumen enterprise (10 SOP, 1 kebijakan retensi, 1 ringkasan EUDR), sekitar 3.000 kata |
| `src/ingest.py` | Chunking rekursif berbasis kata dengan overlap, metadata per chunk, embedding, dan indeks ChromaDB persisten |
| `src/chunk_analysis.py` | Sweep ukuran chunk dan overlap, mengukur jumlah chunk dan proporsi batas yang memotong kalimat |
| `src/benchmark.py` | Skor cosine similarity, hit@1, MRR, dan evaluasi penolakan out-of-domain dengan sweep ambang |
| `data/queries.json` | 11 kueri uji: 5 sinonim, 2 ambigu, 4 out-of-domain |
| `tests/` | Tes chunking, metadata, regresi kehilangan token, dan metrik benchmark |

### Metadata per chunk
`doc_id`, `doc_title`, `doc_type` (SOP / kebijakan / regulasi), `sop_number`, `source`, `chunk`, `total_chunks`, `word_count`, `chunk_size`, `overlap`. Metadata ini dipakai untuk penyaringan (filter) dan pencarian hibrida pada milestone berikutnya.

### Menjalankan
```bash
uv sync
uv run python -m src.chunk_analysis   # sweep chunking, tanpa model (cepat)
uv run python src/ingest.py           # bangun indeks ChromaDB di data/chroma_db
uv run python src/benchmark.py        # skor kueri dan metrik ke data/benchmark_metrics.json
uv run pytest -v
```

### Parameter
- Model embedding: `paraphrase-multilingual-MiniLM-L12-v2` (dense, 384 dimensi, multibahasa)
- Ukuran chunk 120 kata, overlap 20 kata, dipilih dari `data/chunk_analysis.csv`
- Ambang penolakan out-of-domain: ditetapkan dari sweep di `data/benchmark_metrics.json`


## Milestone 4: Pipeline AI Agent Enterprise (LLM + RAG + MCP)

Agen ReAct (Thought -> Action -> Observation) memutuskan sendiri kapan membaca dokumen internal
(RAG, ChromaDB M3) dan kapan memanggil alat bisnis (MCP: solver CSP M2 dan UCS M1).

```text
Pengguna -> ReActAgent (src/agent_core.py) -> GeminiLLM (src/llm_clients.py)
                |-- search_knowledge_base -> Retriever (src/rag.py) -> ChromaDB (M3)
                |-- alat MCP (stdio)      -> src/mcp_server.py -> solver CSP, dataset, UCS
                '-- verifikasi sitasi     -> src/grounding.py
```

| Berkas | Fungsi |
|---|---|
| `src/mcp_server.py` | Server FastMCP, 5 alat read-only: `validate_lot`, `get_lot_documents`, `list_lots`, `check_document_validity`, `trace_document_dependency` |
| `src/rag.py` | Retriever ChromaDB dengan ambang penolakan 0,45 dan `chunk_id` sebagai ID sitasi |
| `src/agent_core.py` | Loop ReAct, toolbox gabungan MCP + RAG, penjaga loop, koreksi diri |
| `src/grounding.py` | Verifikasi sitasi, penolakan aman, blok sumber terverifikasi |
| `src/llm_clients.py` | Klien Gemini 3.5 Flash-Lite (`google-genai`), function calling manual, retry |
| `src/offline.py` | Pengganti deterministik (embedder leksikal, LLM berskrip) untuk tes tanpa jaringan |
| `src/chat_cli.py` | CLI percakapan |
| `benchmarks/run_agent_scenarios.py` | Skenario uji + transkrip jejak penalaran (`--mode live` / `dry-run`) |
| `benchmarks/mcp_fuzz.py` | Fuzzing argumen MCP + latensi |

### Menjalankan
```bash
uv sync
cp .env.example .env                  # isi GEMINI_API_KEY (Google AI Studio)
uv run python src/ingest.py           # bangun indeks ChromaDB (M3), sekali saja
uv run python -m src.chat_cli --trace # percakapan interaktif dengan jejak penalaran
uv run python -m benchmarks.run_agent_scenarios --mode live --judge   # transkrip Gemini asli
uv run python -m benchmarks.run_agent_scenarios --mode dry-run        # tanpa jaringan
uv run python -m benchmarks.mcp_fuzz  # ketahanan server MCP
uv run pytest -q                      # 164 tes, seluruhnya tanpa jaringan
```

### Catatan jujur tentang bukti
* `docs/transcripts/dry-run/` dan `docs/agent_eval_dry-run.json` dihasilkan **LLM berskrip**
  (bukan Gemini) dan embedder leksikal. Hanya alat MCP, RAG, dan solver yang nyata. Berkas ini
  membuktikan sambungan mesin, bukan kualitas penalaran LLM.
* Bukti kualitas LLM berasal dari `--mode live` (`docs/transcripts/live/`), yang membutuhkan
  `GEMINI_API_KEY` dan model MiniLM.
* Jangan commit `.env`. Setelah menambah dependensi, jalankan `uv lock` untuk memperbarui `uv.lock`.


## Basis data SQLite (Milestone 4)

Server MCP membaca data lewat SQL (`src/db.py`), bukan langsung dari CSV. Skema 3NF memiliki primary
key, foreign key, dan CHECK constraint (format `lot_id`, status, `signed`, rentang `quality`).
Berkas dibuka read-only. Bila `data/tobatrace.db` tidak ada, basis data dibangun di memori dari CSV.

```bash
uv run python -m src.db        # bangun ulang data/tobatrace.db dari CSV (jalankan bila CSV berubah)
```

Tes `tests/test_db.py` memastikan hasil jalur SQL identik dengan jalur CSV dan cocok dengan label
untuk 300 lot. Untuk data operasional, ganti `load_dataset_sql` dengan koneksi ke basis data mitra.


## Milestone 5: Dashboard Web Interaktif (Gradio)

Antarmuka web untuk agen M4. Staf bertanya dalam bahasa natural; layar memperlihatkan jawaban yang dialirkan,
**jejak penalaran ReAct** langsung saat berjalan, **sumber terverifikasi** yang dapat dibuka, dan **status alat MCP**.

```text
Browser <-> Gradio (src/ui.py) <-> Backend (src/webapp.py) <-> ReActAgent (M4) <-> Gemini / DemoLLM
                                        |-- RateLimitedLLM (src/llm_guard.py): batas kuota 12 panggilan/menit
                                        |-- sesi multi-turn, pemulihan MCP otomatis, log, ekspor transkrip
                                        '-- RAG (ChromaDB) + server MCP stdio (M4)
```

| Berkas | Fungsi |
|---|---|
| `app.py` | Peluncur: `python app.py` (mode otomatis), `--mode live/demo`, `--port`, `--rpm`, `--no-browser` |
| `src/ui.py` | Tata letak, CSS responsif, penangan event streaming (Gradio 6) |
| `src/webapp.py` | `Backend`, sesi, `ask_stream` (aliran event), render HTML aman, ekspor, log |
| `src/llm_guard.py` | Pembatas laju (kuota Gemini), pengamat panggilan, klasifikasi galat ramah pengguna |
| `src/offline.py` | `DemoLLM`: LLM berbasis aturan untuk latihan tanpa API (ditandai MODE DEMO) |
| `benchmarks/ui_stress.py` | Uji beban, serentak, adversarial, injeksi kegagalan, memori |
| `benchmarks/ui_e2e.py` | Uji end-to-end di browser nyata + tangkapan layar (`docs/ui_screenshots/`) |
| `docs/demo_video_script.md` | Naskah video demo maksimal 3 menit |

### Menjalankan
```bash
uv sync
cp .env.example .env                    # isi GEMINI_API_KEY (Google AI Studio); Windows: copy .env.example .env
uv run python src/ingest.py             # sekali saja: indeks ChromaDB (mengunduh model MiniLM)
uv run python app.py                    # buka http://127.0.0.1:7860
```
* **Tanpa API key** (latihan atau cadangan saat demo): `uv run python app.py --mode demo`. Halaman memuat lencana **MODE DEMO**
  dan jawaban disusun LLM aturan, bukan Gemini. Alat MCP, RAG, solver, dan verifikasi sitasi tetap nyata.
* `--mode live` tanpa kunci atau indeks berhenti dengan pesan perbaikan (kode keluar 2). `--mode auto` (bawaan) memakai live
  bila kunci ada, selain itu demo dengan peringatan jelas.
* Kuota gratis Gemini 15 permintaan per menit: aplikasi membatasi diri ke 12 (`--rpm`) dan menampilkan "Menunggu kuota API".

### Fitur utama
Jawaban mengalir per beberapa kata (setelah lolos verifikasi sitasi) · penanda sitasi `[S1]` pada jawaban dapat diklik: kartu sumber terbuka dan tersorot ·
accordion jejak Thought/Action/Observation ·
kartu sumber `S1..` dan `T1..` dengan skor dan isi potongan · status alat dan kesehatan MCP · multi-turn ("lot tadi"),
riwayat dipangkas 6 giliran · tombol Hentikan, Percakapan baru, Unduh transkrip · 👍/👎 tercatat di `logs/feedback.jsonl` ·
antrean saat mengetik selagi jawaban mengalir · responsif hingga 390 px.

### Pengujian
```bash
uv run pytest -q                         # seluruh tes, tanpa jaringan dan tanpa browser
uv run python -m benchmarks.ui_stress    # stabilitas; menulis docs/ui_stress.json
uv run python -m benchmarks.ui_stress --live --live-n 6      # latensi Gemini nyata (hemat kuota)
uv pip install playwright && uv run playwright install chromium
uv run python app.py --mode demo --no-browser &              # terminal lain; lalu:
uv run python -m benchmarks.ui_e2e --url http://127.0.0.1:7860/ --out docs/ui_screenshots
```

### Keamanan dan privasi
Semua teks dinamis di panel di-escape; gambar markdown dan HTML aktif pada dialog diblokir (anti-eksfiltrasi data); server
alat MCP tidak menerima `GEMINI_API_KEY`; log hanya mencatat hash sesi dan panjang pertanyaan, bukan isinya; `logs/` ada di
`.gitignore`. Pertanyaan dan hasil alat dikirim ke Gemini API pada mode live: pakai data sintetis kecuali ada izin data.
