"""Milestone 5: uji end-to-end di BROWSER NYATA + tangkapan layar untuk laporan dan video.

Menjalankan skenario pengguna pada aplikasi yang sedang berjalan (`python app.py`) memakai Playwright:
awal, kerja streaming, selesai, detail jejak/sumber, multi-turn, penolakan, injeksi HTML, transkrip,
dan tampilan mobile. Mengukur waktu ke langkah pertama dan ke jawaban akhir.

Persiapan sekali saja:
    uv pip install playwright && uv run playwright install chromium

Contoh (aplikasi harus sudah berjalan di terminal lain):
    uv run python app.py --mode demo --no-browser
    uv run python -m benchmarks.ui_e2e --url http://127.0.0.1:7860/ --out docs/ui_screenshots

Variabel TOBATRACE_CHROMIUM dapat menunjuk ke berkas Chromium tertentu. Gunakan --live bila aplikasi
berjalan pada mode LIVE (menunggu lebih lama dan tidak mengasumsikan teks jawaban mode demo).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent


def wait_turn(page, n: int, timeout: int) -> None:
    """Tunggu sampai giliran ke-n selesai: status memuat penanda data-turn (lebih andal daripada mencocokkan teks)."""
    page.wait_for_selector(f'.tt-status[data-turn="{n}"]', timeout=timeout)


def run(url: str, out: Path, live: bool, headless: bool) -> dict:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"url": url, "mode": "live" if live else "demo", "checks": {}}
    wait = 120_000 if live else 30_000
    bad_responses: list[str] = []
    hosts: set[str] = set()
    errors: list[str] = []
    with sync_playwright() as p:
        kw = {"headless": headless}
        if os.environ.get("TOBATRACE_CHROMIUM"):
            kw["executable_path"] = os.environ["TOBATRACE_CHROMIUM"]
        browser = p.chromium.launch(**kw)
        ctx = browser.new_context(viewport={"width": 1440, "height": 960})
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("response", lambda r: bad_responses.append(f"{r.status} {r.url}") if r.status >= 400 else None)
        page.on("request", lambda r: hosts.add(urlparse(r.url).netloc))  # privasi: ke mana saja browser berbicara?

        def snap_on_fail(exc: Exception) -> None:
            """Simpan bukti saat uji gagal agar penyebabnya mudah dilacak."""
            page.screenshot(path=str(out / "GAGAL.png"))
            (out / "GAGAL.txt").write_text(page.inner_text("body")[:6000], encoding="utf-8")

        try:
            page.goto(url, wait_until="domcontentloaded")  # Gradio memakai SSE: 'networkidle' tidak pernah tercapai
            page.wait_for_selector(".tt-header", timeout=wait)
            page.wait_for_function("document.body.innerText.includes('Sistem siap')", timeout=wait)
            page.screenshot(path=str(out / "01_awal.png"))
            res["checks"]["header_dan_panel_tampil"] = page.locator(".tt-header").count() == 1

            # --- skenario multi-langkah (chip "Lot bermasalah")
            t0 = time.time()
            page.get_by_role("button", name="Lot bermasalah").click()
            page.wait_for_selector("details.tt-step", timeout=wait)
            res["first_step_s"] = round(time.time() - t0, 2)
            page.wait_for_timeout(500)
            page.screenshot(path=str(out / "02_berjalan.png"))
            wait_turn(page, 1, wait)
            res["final_s"] = round(time.time() - t0, 2)
            page.wait_for_timeout(300)
            page.screenshot(path=str(out / "03_selesai.png"))
            res["n_trace_steps"] = page.locator("details.tt-step").count()
            res["n_sources"] = page.locator("details.tt-src").count()
            res["checks"]["sitasi_terverifikasi_tampil"] = page.locator(".tt-verified").count() >= 1
            res["checks"]["ada_thought_action_observation"] = all(
                page.locator(f"details.tt-{k}").count() >= 1 for k in ("thought", "action", "observation"))
            res["checks"]["tombol_umpan_balik"] = page.locator("button[aria-label*='ike'], button[title*='ike']").count() >= 1

            # sitasi interaktif: klik penanda [S1] pada jawaban -> kartu sumber S1 terbuka
            link = page.locator('.message a[href="#src-S1"]').first
            res["checks"]["sitasi_interaktif_membuka_kartu"] = False
            if link.count():
                link.click()
                page.wait_for_timeout(400)
                res["checks"]["sitasi_interaktif_membuka_kartu"] = page.evaluate(
                    "document.getElementById('src-S1') && document.getElementById('src-S1').open === true")
                page.screenshot(path=str(out / "03b_sitasi_interaktif.png"))
            page.locator("details.tt-observation summary").first.click()
            page.locator("details.tt-src summary").first.click()
            page.wait_for_timeout(200)
            page.screenshot(path=str(out / "04_detail.png"))

            # --- multi-turn
            box = page.locator("textarea").first
            box.fill("Dokumen apa saja yang dimiliki lot tadi?")
            box.press("Enter")
            wait_turn(page, 2, wait)
            page.wait_for_timeout(300)
            page.screenshot(path=str(out / "05_multiturn.png"))
            res["checks"]["konteks_multiturn_dipahami"] = "LOT-2026-0010" in page.inner_text(".tt-trace")

            # --- penolakan aman
            box.fill("Bagaimana resep rendang padang yang autentik?")
            box.press("Enter")
            wait_turn(page, 3, wait)
            page.screenshot(path=str(out / "06_penolakan.png"))

            # --- injeksi HTML tidak dieksekusi
            box.fill('<img src=x onerror="window.__xss=1"> status LOT-2026-0001')
            box.press("Enter")
            # --- antrean: pertanyaan yang diketik SELAGI jawaban masih mengalir tidak boleh hilang
            page.wait_for_timeout(150)
            box.fill("Berapa lot yang belum lengkap dokumennya?")
            box.press("Enter")
            wait_turn(page, 5, wait)  # giliran 4 langsung digantikan giliran 5 dari antrean, jadi cukup tunggu yang ke-5
            res["checks"]["antrean_saat_sibuk_tidak_hilang"] = "Berapa lot yang belum lengkap" in page.inner_text("body")
            page.wait_for_timeout(300)
            res["checks"]["xss_tidak_dieksekusi"] = page.evaluate("window.__xss !== 1")

            # --- transkrip
            page.get_by_role("button", name="Siapkan transkrip").click()
            page.wait_for_function("document.body.innerText.includes('Transkrip siap diunduh')", timeout=20_000)
            res["checks"]["transkrip_siap"] = True

        except Exception as exc:  # noqa: BLE001
            snap_on_fail(exc)
            raise

        # --- mobile
        mobile = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
        mp = mobile.new_page()
        mp.goto(url, wait_until="domcontentloaded")
        mp.wait_for_function("document.body.innerText.includes('Sistem siap')", timeout=wait)
        mp.screenshot(path=str(out / "07_mobile.png"))
        mp.screenshot(path=str(out / "08_mobile_penuh.png"), full_page=True)
        res["checks"]["mobile_tanpa_scroll_horizontal"] = not mp.evaluate(
            "document.documentElement.scrollWidth > window.innerWidth + 2")
        browser.close()
    res["http_errors"] = bad_responses
    res["page_errors"] = errors
    res["checks"]["tanpa_galat_halaman"] = not errors
    res["checks"]["tanpa_permintaan_http_gagal"] = not bad_responses
    res["request_hosts"] = sorted(h for h in hosts if h)
    res["checks"]["hanya_host_aplikasi_sendiri"] = len(res["request_hosts"]) == 1  # tanpa font/CDN/pihak ketiga  # mis. gambar liar ke URL acak = kebocoran
    res["passed"] = all(res["checks"].values())
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:7860/")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "ui_screenshots")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--headed", action="store_true", help="tampilkan jendela browser")
    a = ap.parse_args()
    try:
        res = run(a.url, a.out, a.live, headless=not a.headed)
    except Exception as exc:  # noqa: BLE001
        print(f"E2E gagal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    (a.out / "e2e_result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
