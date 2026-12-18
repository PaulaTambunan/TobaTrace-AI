"""Milestone 4: server alat bisnis berbasis Model Context Protocol (FastMCP).

Mengekspos kemampuan TobaTrace sebagai alat yang dapat dipanggil agen:

| Alat                        | Sumber (M1-M2)                                        |
|-----------------------------|-------------------------------------------------------|
| validate_lot                | Solver CSP AC-3 + Backtracking MRV (src/solver.py)    |
| get_lot_documents           | Basis data SQLite dokumen per lot (src/db.py)         |
| list_lots                   | Ringkasan status seluruh lot                          |
| check_document_validity     | Masa berlaku dokumen legalitas/sertifikasi            |
| trace_document_dependency   | Uniform Cost Search (src/search_baseline.py) pada     |
|                             | graf ketergantungan antar-dokumen                     |

Prinsip keamanan dan ketahanan:
* Semua alat READ-ONLY (``readOnlyHint``): tidak ada alat yang mengubah data.
* Argumen divalidasi ketat oleh skema JSON (pola ID lot, enum, rentang angka). Pelanggaran
  ditolak oleh FastMCP sebelum kode alat berjalan dan dikembalikan sebagai galat terstruktur.
* Galat bisnis (lot tidak ada, dst.) dikembalikan sebagai ``{"ok": false, "error_code": ...}``
  beserta petunjuk perbaikan, bukan sebagai pengecualian, agar agen dapat mengoreksi diri.
* Pengecualian tak terduga ditangkap dan dikembalikan sebagai ``INTERNAL_ERROR`` tanpa jejak
  tumpukan (tidak membocorkan detail internal).

Menjalankan (transport stdio): ``python -m src.mcp_server``
Sumber data dapat diganti lewat variabel lingkungan ``TOBATRACE_DATA_DIR``.
"""
from __future__ import annotations

import difflib
import functools
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from fastmcp import FastMCP
from pydantic import Field

from .csp_engine import CSP
from .dataset import DATA_DIR, Dataset, evaluate
from .db import load_dataset_sql
from .models import SLOTS
from .search_baseline import build_graph, uniform_cost_search
from .solver import _add_binary_constraints, validate_package

DISCLAIMER = (
    "Hasil adalah pemeriksaan awal atas metadata hasil ekstraksi dokumen, bukan nasihat hukum "
    "dan bukan jaminan DDS diterima otoritas. Geolokasi di luar cakupan modul ini."
)

LotId = Annotated[
    str,
    Field(
        # [0-9], bukan \d: \d menerima digit Unicode (mis. angka lebar-penuh)
        pattern=r"^LOT-[0-9]{4}-[0-9]{4}$",
        description="ID lot dengan format LOT-TAHUN-NOMOR, contoh: LOT-2026-0001",
    ),
]
StatusFilter = Literal["ALL", "VALID", "INCOMPLETE", "INVALID_DOCUMENT", "INCONSISTENT"]
SlotName = Literal[
    "dds_statement", "commercial_invoice", "supplier_buyer_info", "production_record",
    "deforestation_evidence", "legality_land", "legality_env", "legality_labour_tax",
    "risk_assessment", "risk_mitigation", "certification",
]

mcp = FastMCP(
    "TobaTrace-EUDR-Tools",
    instructions=(
        "Alat read-only untuk memeriksa paket dokumen ekspor kopi per lot terhadap kriteria "
        "EUDR. Gunakan validate_lot untuk status sebuah lot; get_lot_documents untuk "
        "daftar dokumennya; list_lots untuk ringkasan; check_document_validity untuk masa "
        "berlaku; trace_document_dependency untuk menelusuri keterkaitan antar-dokumen."
    ),
)
_READ_ONLY = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False,
              "destructiveHint": False}


# ------------------------------------------------------------------ utilitas
def _data_dir() -> Path:
    return Path(os.environ.get("TOBATRACE_DATA_DIR", DATA_DIR))


@functools.lru_cache(maxsize=4)
def _dataset(data_dir: str) -> Dataset:
    return load_dataset_sql(Path(data_dir))  # dibaca lewat SQLite (src/db.py)


def ds() -> Dataset:
    return _dataset(str(_data_dir()))


@functools.lru_cache(maxsize=4)
def _all_results(data_dir: str) -> dict:
    """Hasil validasi seluruh lot (dataset statis, read-only) di-cache agar list_lots cepat."""
    return evaluate(_dataset(data_dir))


def _err(code: str, message: str, **extra: Any) -> dict:
    return {"ok": False, "error_code": code, "message": message, **extra}


def _lot_not_found(lot_id: str) -> dict:
    close = difflib.get_close_matches(lot_id, list(ds().docs_by_lot), n=3, cutoff=0.8)
    return _err(
        "LOT_NOT_FOUND", f"Lot '{lot_id}' tidak ada di basis data.",
        suggestions=close,
        hint="Periksa kembali ID lot; gunakan list_lots untuk melihat contoh ID yang tersedia.",
    )


def safe_tool(fn: Callable) -> Callable:
    """Tangkap pengecualian tak terduga agar server tidak crash dan detail tidak bocor."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - batas terluar alat
            print(f"[mcp_server] {fn.__name__} gagal: {exc!r}", file=sys.stderr)
            return _err("INTERNAL_ERROR", "Terjadi galat internal saat menjalankan alat.",
                        tool=fn.__name__)

    return wrapper


# --------------------------------------------------------------------- alat
@mcp.tool(title="Validasi paket dokumen satu lot", annotations=_READ_ONLY)
@safe_tool
def validate_lot(lot_id: LotId) -> dict:
    """Validasi kelengkapan dan konsistensi paket dokumen ekspor satu lot terhadap kriteria
    EUDR memakai solver CSP (AC-3 + Backtracking MRV).

    Mengembalikan status (VALID, INCOMPLETE, INVALID_DOCUMENT, INCONSISTENT, atau TIMEOUT),
    persentase kelengkapan slot wajib, dokumen terpilih per slot, dan daftar masalah beserta
    penyebabnya. Gunakan ketika pengguna menanyakan status, kelayakan, atau masalah sebuah lot.
    """
    data = ds()
    if lot_id not in data.docs_by_lot:
        return _lot_not_found(lot_id)
    rep = validate_package(data.docs_by_lot[lot_id], lot_id=lot_id, as_of=data.as_of[lot_id])
    return {
        "ok": True,
        "lot_id": lot_id,
        "as_of": data.as_of[lot_id].isoformat(),
        "status": rep.status,
        "is_valid": rep.is_valid,
        "required_completeness_pct": round(rep.completeness * 100),
        "selected_documents": rep.assignment,
        "issues": [
            {"slot": i.slot, "kind": i.kind, "severity": i.severity, "message": i.message}
            for i in rep.issues
        ],
        "search_stats": {
            "ac3_revisions": rep.stats.ac3_revisions,
            "nodes": rep.stats.nodes,
            "backtracks": rep.stats.backtracks,
        },
        "disclaimer": DISCLAIMER,
    }


@mcp.tool(title="Daftar dokumen satu lot", annotations=_READ_ONLY)
@safe_tool
def get_lot_documents(lot_id: LotId) -> dict:
    """Tampilkan metadata semua dokumen (semua versi) milik satu lot: jenis, versi, tanggal
    terbit, masa berlaku, tanda tangan, kualitas ekstraksi, kuantitas, HS code, negara, tingkat
    risiko. Gunakan untuk melihat dokumen apa saja yang sudah diunggah."""
    data = ds()
    if lot_id not in data.docs_by_lot:
        return _lot_not_found(lot_id)
    docs = sorted(data.docs_by_lot[lot_id], key=lambda d: (d.doc_type, d.version))
    return {
        "ok": True,
        "lot_id": lot_id,
        "as_of": data.as_of[lot_id].isoformat(),
        "document_count": len(docs),
        "documents": [
            {
                "doc_id": d.doc_id, "doc_type": d.doc_type, "version": d.version,
                "issue_date": d.issue_date.isoformat(),
                "valid_until": d.valid_until.isoformat() if d.valid_until else None,
                "signed": d.signed, "quality": d.quality, "quantity_kg": d.quantity_kg,
                "hs_code": d.hs_code, "country": d.country, "risk_level": d.risk_level,
            }
            for d in docs
        ],
    }


@mcp.tool(title="Ringkasan status seluruh lot", annotations=_READ_ONLY)
@safe_tool
def list_lots(
    status: Annotated[StatusFilter, Field(description="Filter status; ALL = tanpa filter")] = "ALL",
    limit: Annotated[int, Field(ge=1, le=50, description="Jumlah ID lot contoh (1-50)")] = 10,
) -> dict:
    """Ringkasan jumlah lot per status validasi dan contoh ID lot yang sesuai filter. Gunakan
    untuk pertanyaan agregat (mis. berapa lot yang belum lengkap) atau untuk mencari ID lot."""
    data = ds()
    results = _all_results(str(_data_dir()))
    counts = Counter(r.status for r, _ in results.values())
    ids = sorted(l for l, (r, _) in results.items() if status in ("ALL", r.status))
    return {
        "ok": True,
        "total_lots": len(results),
        "count_by_status": dict(sorted(counts.items())),
        "filter": status,
        "matching_lots": len(ids),
        "sample_lot_ids": ids[:limit],
    }


@mcp.tool(title="Cek masa berlaku dokumen", annotations=_READ_ONLY)
@safe_tool
def check_document_validity(
    lot_id: LotId,
    within_days: Annotated[int, Field(ge=1, le=365, description="Ambang 'segera habis' (hari)")] = 30,
) -> dict:
    """Periksa masa berlaku dokumen legalitas dan sertifikasi sebuah lot pada tanggal validasi
    lot. Setiap dokumen berstatus EXPIRED, EXPIRING_SOON (<= within_days hari), atau OK. Hanya
    versi terbaru tiap jenis dokumen yang dinilai."""
    data = ds()
    if lot_id not in data.docs_by_lot:
        return _lot_not_found(lot_id)
    as_of = data.as_of[lot_id]
    latest: dict = {}
    for d in data.docs_by_lot[lot_id]:
        if d.valid_until is not None and (d.doc_type not in latest or d.version > latest[d.doc_type].version):
            latest[d.doc_type] = d
    rows = []
    for d in sorted(latest.values(), key=lambda x: x.doc_type):
        left = (d.valid_until - as_of).days
        state = "EXPIRED" if left < 0 else "EXPIRING_SOON" if left <= within_days else "OK"
        rows.append({"doc_id": d.doc_id, "doc_type": d.doc_type, "version": d.version,
                     "valid_until": d.valid_until.isoformat(), "days_remaining": left, "state": state})
    return {"ok": True, "lot_id": lot_id, "as_of": as_of.isoformat(), "within_days": within_days,
            "documents": rows,
            "attention_needed": [r["doc_id"] for r in rows if r["state"] != "OK"]}


def dependency_graph() -> tuple[dict, dict]:
    """Graf ketergantungan antar-slot dokumen, diturunkan dari batasan biner solver M2.

    Simpul = slot dokumen; sisi = ada batasan biner antar dua slot; biaya sisi = 1.
    Mengembalikan (adjacency list, {(a, b): [nama batasan]}). Sumber tunggal: model batasan di
    src/solver.py, sehingga graf otomatis ikut berubah bila batasan berubah.
    """
    csp = CSP()
    for s in SLOTS:
        csp.add_variable(s.name, [])
    _add_binary_constraints(csp, 0.005, check_lot=False)
    names: dict = {}
    for a, b in csp.arcs():
        names[(a, b)] = sorted({n for n, _ in csp._cons[(a, b)]})  # noqa: SLF001
    edges = [(a, b, 1.0) for (a, b) in names if a < b]
    return build_graph(edges, nodes=[s.name for s in SLOTS]), names


@mcp.tool(title="Telusuri keterkaitan antar-dokumen", annotations=_READ_ONLY)
@safe_tool
def trace_document_dependency(
    from_slot: Annotated[SlotName, Field(description="Slot dokumen asal")],
    to_slot: Annotated[SlotName, Field(description="Slot dokumen tujuan")],
) -> dict:
    """Telusuri rantai terpendek batasan konsistensi yang menghubungkan dua jenis dokumen,
    memakai Uniform Cost Search pada graf ketergantungan antar-dokumen. Berguna untuk
    menjelaskan mengapa perubahan satu dokumen (mis. catatan produksi) dapat membuat dokumen
    lain (mis. DDS) tidak konsisten, dan batasan apa yang menghubungkannya."""
    graph, names = dependency_graph()
    if from_slot == to_slot:
        return _err("SAME_SLOT", "from_slot dan to_slot sama; pilih dua jenis dokumen berbeda.")
    try:
        res = uniform_cost_search(graph, from_slot, to_slot)
    except ValueError:
        return _err("NO_PATH", f"Tidak ada keterkaitan antara {from_slot} dan {to_slot}.")
    hops = [{"from": a, "to": b, "constraints": names[(a, b)]}
            for a, b in zip(res.path, res.path[1:])]
    return {"ok": True, "algorithm": "UCS", "from": from_slot, "to": to_slot, "path": res.path,
            "total_cost": res.total_cost, "nodes_expanded": res.nodes_expanded, "hops": hops}


if __name__ == "__main__":
    mcp.run(show_banner=False)  # transport stdio; jangan mencetak apa pun ke stdout
