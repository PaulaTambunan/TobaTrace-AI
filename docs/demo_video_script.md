# Naskah Video Demo TobaTrace AI (Milestone 5), maksimal 3 menit

**Persiapan (sebelum merekam):** `uv run python app.py` pada mode LIVE (kunci API aktif, indeks sudah dibangun), jendela browser
1440x900 zoom 100%, tab lain ditutup, notifikasi dimatikan. Latihan sekali dengan `--mode demo` agar alur hafal. Rekam layar +
suara (OBS Studio atau Xbox Game Bar `Win+G`). Jangan menampilkan `.env` atau kunci API.

| Waktu | Layar | Narasi (ringkas) |
|---|---|---|
| 0:00-0:15 | Halaman awal, lencana LIVE, panel kosong | "TobaTrace AI membantu staf ekspor koperasi memeriksa kelengkapan dokumen EUDR. Setiap jawaban harus bisa diperiksa." |
| 0:15-0:55 | Klik chip **Lot bermasalah** (multi-langkah). Tunjukkan jejak muncul langsung, status alat berwarna, jawaban mengalir | "Agen memutuskan sendiri: pertama memanggil alat MCP validate_lot, lalu mencari prosedur di SOP lewat RAG. Panel kanan menampilkan Thought, Action, Observation saat terjadi." |
| 0:55-1:30 | Buka satu Observation dan kartu **S1/T1**; tunjuk lencana "sitasi lolos verifikasi" | "Setiap klaim diberi penanda S dan T. Kartu menunjukkan potongan dokumen asli dan skornya; sitasi palsu otomatis ditolak sistem." |
| 1:30-1:55 | Ketik "Dokumen apa saja yang dimiliki lot tadi?" | "Percakapan multi-giliran: agen paham 'lot tadi' dari konteks sebelumnya." |
| 1:55-2:20 | Ketik pertanyaan di luar domain ("resep rendang padang") | "Di luar basis pengetahuan, agen menolak dengan aman dan tidak mengarang." |
| 2:20-2:40 | Tunjukkan panel status alat, kuota LLM, tombol Hentikan, Unduh transkrip, 👍 | "Pengguna tetap mengendalikan: bisa menghentikan, menilai jawaban, dan mengunduh transkrip untuk audit." |
| 2:40-3:00 | Penutup: tampilan mobile (DevTools 390 px) atau slide ringkasan tes | "164+ tes otomatis, uji stabilitas tanpa crash, dan pemulihan otomatis saat server alat mati. Terima kasih." |

**Daftar periksa rekaman:** durasi di bawah 3:00 · suara jelas · skenario multi-langkah terlihat berjalan (bukan hanya hasil) ·
tidak ada data rahasia di layar · unggah ke YouTube (Unlisted) atau Google Drive "Anyone with the link" dan uji tautan dari akun lain ·
tempel tautan di sampul laporan dan di README.

**Rencana cadangan:** bila kuota API habis saat merekam, jalankan `--mode demo` dan sebutkan jelas di narasi "mode demo";
atau tunggu satu menit dan ulangi pengambilan tersebut.
