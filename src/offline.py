"""Pengganti deterministik untuk pengujian dan dry-run TANPA jaringan (Milestone 4).

PENTING: ini BUKAN model produksi dan tidak mewakili kualitas Gemini maupun MiniLM.

* ``LexicalEmbedder``: embedding bag-of-words berhash (dimensi 512) dengan stemming sederhana.
  Menangkap kemiripan KATA, bukan MAKNA, sehingga skornya tidak sebanding dengan skor
  paraphrase-multilingual-MiniLM-L12-v2 pada laporan Milestone 3. Dipakai agar pipeline
  ChromaDB + penolakan ambang dapat diuji tanpa mengunduh model.
* ``ScriptedLLM``: LLM palsu yang perilakunya ditentukan fungsi ``policy``. Dipakai untuk
  menguji logika agen (loop, penjaga, koreksi diri) secara deterministik.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Callable, Sequence

from .llm_clients import LLMTurn, Message

OFFLINE_THRESHOLD = 0.20  # kalibrasi embedder leksikal pada 11 kueri M3 (bukan ambang MiniLM 0,45)

STOPWORDS = frozenset(
    "yang dan di ke dari untuk dengan atau itu ini pada adalah saat bila apa saja cara "
    "bagaimana apakah akan dalam oleh agar sebagai juga lebih tidak harus dapat setiap "
    "para telah sudah belum hari ada serta bahwa karena jika maka".split()
)
_PREFIXES = ("meng", "mem", "men", "me", "ber", "ter", "pem", "pen", "per", "di", "pe", "se", "ke")
_SUFFIXES = ("kan", "nya", "lah", "an", "i")


def _stem(tok: str) -> str:
    for suf in _SUFFIXES:
        if len(tok) > len(suf) + 4 and tok.endswith(suf):
            tok = tok[: -len(suf)]
            break
    for pre in _PREFIXES:
        if len(tok) > len(pre) + 3 and tok.startswith(pre):
            return tok[len(pre):]
    return tok


def tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class LexicalEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        counts: dict[int, int] = {}
        for t in tokens(text):
            h = int.from_bytes(hashlib.md5(t.encode()).digest()[:4], "big") % self.dim
            counts[h] = counts.get(h, 0) + 1
        vec = [0.0] * self.dim
        for h, c in counts.items():
            vec[h] = math.sqrt(c)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


Policy = Callable[[list[Message], list[dict], str], LLMTurn]


class ScriptedLLM:
    """LLM palsu: ``policy(messages, tools, system) -> LLMTurn``. Mencatat setiap panggilan."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.calls: list[tuple[list[Message], list[dict]]] = []

    async def generate(self, messages: list[Message], tools: list[dict], system: str) -> LLMTurn:
        self.calls.append((list(messages), list(tools)))
        return self.policy(messages, tools, system)


# ===================================================================== DemoLLM (Milestone 5)
import re as _re  # noqa: E402

from .llm_clients import ToolCall  # noqa: E402

_LOT_RE = _re.compile(r"LOT-\d{4}-\d{4}", _re.I)
_LOOSE_LOT_RE = _re.compile(r"\blot\W{0,3}(\d{4})\W{1,3}(\d{1,4})\b", _re.I)
_NOTE_PREFIXES = ("Jawaban Anda", "Pencarian menemukan", "Pencarian tidak menemukan", "Batas langkah",
                  "Berikan jawaban akhir")
_GREETING = _re.compile(r"^\s*(halo|hai|hi|selamat (pagi|siang|sore|malam)|terima kasih|makasih|apa yang bisa|"
                        r"kamu bisa apa|siapa kamu)\b", _re.I)
_STATUS_WORDS = ("status", "validasi", "siap", "lengkap", "masalah", "gagal", "periksa", "cek", "layak", "kenapa")
_DOC_WORDS = ("daftar dokumen", "dokumen apa", "unggah", "metadata dokumen", "versi dokumen")
_VALID_WORDS = ("berlaku", "kedaluwarsa", "kadaluarsa", "expired", "masa berlaku", "habis")
_TRACE_WORDS = ("bertentangan", "keterkaitan", "hubungan", "terkait antar", "konsisten", "dependensi")
_LIST_WORDS = ("berapa lot", "semua lot", "jumlah lot", "ringkasan lot", "daftar lot", "lot yang")
_KB_WORDS = ("prosedur", "sop", "kebijakan", "aturan", "eudr", "deforestasi", "regulasi", "retensi", "simpan",
             "jemur", "pengeringan", "gudang", "kemas", "label", "pelatihan", "audit", "keluhan", "pengiriman",
             "pelabuhan", "ketertelusuran", "geolokasi", "uji tuntas", "due diligence", "dokumen ekspor",
             "apa yang harus", "bagaimana cara", "cara melengkapi", "melengkapi", "harus dilakukan", "kebun")
_PRONOUNS = ("lot tadi", "lot itu", "lot tersebut", "lot tsb", "tadi", "tersebut", "itu tadi")


class DemoLLM:
    """LLM demo berbasis aturan (BUKAN model bahasa) untuk latihan UI dan uji end-to-end tanpa API.

    Memilih alat dengan kata kunci, memakai hasil alat nyata (MCP, RAG, solver) untuk menyusun
    jawaban bersitasi, dan memahami acuan lintas-giliran ("lot tadi"). Antarmuka WAJIB menandai
    mode ini sebagai DEMO; kualitas penalarannya tidak mewakili Gemini.
    """

    def __init__(self, latency: float = 0.0) -> None:
        self.latency = latency  # latensi simulasi per panggilan (detik) agar alur streaming terlihat saat latihan

    async def generate(self, messages, tools, system):  # noqa: ANN001 - mengikuti protokol LLMClient
        if self.latency:
            await asyncio.sleep(self.latency)
        return self._decide(messages, allow_tools=bool(tools))

    # ------------------------------------------------------------------ keadaan giliran
    @staticmethod
    def _state(messages):
        idx = max((i for i, m in enumerate(messages)
                   if m.role == "user" and not m.text.startswith(_NOTE_PREFIXES)), default=0)
        called, results = [], {}
        for m in messages[idx + 1:]:
            if m.role == "model":
                called += [(c.name, c.args) for c in m.tool_calls]
            elif m.role == "tool":
                for r in m.tool_results:
                    results[r.name] = r
        return messages[idx].text, called, results

    @staticmethod
    def _lot(question, messages):
        m = _LOT_RE.search(question)
        if m:
            return m.group(0).upper()
        m = _LOOSE_LOT_RE.search(question)
        if m:
            return f"LOT-{m.group(1)}-{int(m.group(2)):04d}"
        low = question.lower()
        if any(w in low for w in _LIST_WORDS):
            return None  # pertanyaan agregat tidak memakai konteks satu lot
        refers = any(p in low for p in _PRONOUNS) or (
            "lot" in low and any(w in low for w in _STATUS_WORDS + _DOC_WORDS + _VALID_WORDS + _TRACE_WORDS))
        if refers:
            for msg in reversed(messages[:-1]):  # acuan ke lot pada giliran sebelumnya
                if msg.role in ("user", "model"):
                    found = _LOT_RE.findall(msg.text)
                    if found:
                        return found[-1].upper()
        return None

    @staticmethod
    def _intent(q, lot):
        low = q.lower()
        has = lambda ws: any(w in low for w in ws)  # noqa: E731
        i = {"chat": False, "status": False, "docs": False, "validity": False, "trace": False,
             "list": False, "kb": False}
        if _GREETING.search(q) and not lot and not has(_KB_WORDS):
            i["chat"] = True
            return i
        i["list"] = has(_LIST_WORDS) and not lot
        i["docs"] = bool(lot) and has(_DOC_WORDS)
        i["validity"] = bool(lot) and has(_VALID_WORDS)
        i["trace"] = bool(lot) and has(_TRACE_WORDS)
        i["status"] = bool(lot) and (has(_STATUS_WORDS) or i["trace"] or not (i["docs"] or i["validity"] or has(_KB_WORDS)))
        i["kb"] = has(_KB_WORDS) and not i["list"]
        if not any(i.values()):
            i["kb"] = True  # tidak jelas: cari di basis pengetahuan (bisa berujung penolakan)
        return i

    # ------------------------------------------------------------------ keputusan
    def _decide(self, messages, allow_tools):
        q, called, results = self._state(messages)
        lot = self._lot(q, messages)
        intent = self._intent(q, lot)
        names = [n for n, _ in called]

        if intent["chat"]:
            return LLMTurn(text="Halo! Saya TobaTrace AI. Saya dapat memeriksa status dokumen ekspor sebuah lot "
                                "(mis. LOT-2026-0001) dan menjawab pertanyaan prosedur EUDR dari SOP koperasi.")
        nxt = self._next_call(q, lot, intent, names, results) if allow_tools else None
        if nxt:
            name, args, thought = nxt
            return LLMTurn(text=f"Thought: {thought}", tool_calls=[ToolCall(name, args)])
        return LLMTurn(text=self._compose(q, lot, intent, results))

    def _next_call(self, q, lot, intent, names, results):
        val = results.get("validate_lot")
        lot_failed = val is not None and not val.ok
        if lot and intent["status"] and "validate_lot" not in names:
            return "validate_lot", {"lot_id": lot}, f"Saya periksa status paket dokumen {lot} dengan alat validasi."
        if lot and not lot_failed:
            if intent["docs"] and "get_lot_documents" not in names:
                return "get_lot_documents", {"lot_id": lot}, f"Saya ambil daftar dokumen milik {lot}."
            if intent["validity"] and "check_document_validity" not in names:
                return "check_document_validity", {"lot_id": lot}, f"Saya cek masa berlaku dokumen {lot}."
            if intent["trace"] and "trace_document_dependency" not in names:
                slot = "production_record"
                if val is not None and isinstance(val.content, dict) and val.content.get("issues"):
                    slot = val.content["issues"][0].get("slot", slot)
                to = "dds_statement" if slot != "dds_statement" else "commercial_invoice"
                return ("trace_document_dependency", {"from_slot": slot, "to_slot": to},
                        f"Saya telusuri keterkaitan {slot} dengan {to} untuk menjelaskan pertentangannya.")
        if intent["list"] and "list_lots" not in names:
            low = q.lower()
            status = ("INCOMPLETE" if "incomplete" in low or "belum lengkap" in low else
                      "INCONSISTENT" if "inconsistent" in low or "tidak konsisten" in low else
                      "INVALID_DOCUMENT" if "invalid" in low or "tidak valid" in low else "ALL")
            return "list_lots", {"status": status, "limit": 5}, "Pertanyaan agregat, saya ringkas status seluruh lot."
        if intent["kb"] and "search_knowledge_base" not in names:
            query = _LOT_RE.sub("", q).strip(" ?.") or q
            if val is not None and isinstance(val.content, dict) and val.content.get("issues"):
                query += " " + val.content["issues"][0].get("message", "")[:80]
            return "search_knowledge_base", {"query": query[:200]}, "Ini pertanyaan prosedur, saya cari di basis pengetahuan SOP."
        return None

    # ------------------------------------------------------------------ jawaban
    @staticmethod
    def _best_sentences(text, question, n=2):
        qt = set(tokens(question))
        parts = [p.strip() for p in _re.split(r"\n+", text) if p.strip()]
        if len(parts) > 1 and not parts[0].endswith((".", "!", "?")):
            parts = parts[1:]  # baris pertama korpus adalah judul dokumen, bukan isi
        sents = [s.strip() for p in parts for s in _re.split(r"(?<=[.!?])\s+", p) if len(s.strip()) > 25]
        scored = sorted(sents, key=lambda s: -len(qt & set(tokens(s))))
        return scored[:n] or sents[:n]

    def _compose(self, q, lot, intent, results):
        out = []
        val = results.get("validate_lot")
        if val is not None:
            c = val.content
            if not val.ok:
                hint = f" Mungkin maksud Anda: {', '.join(c.get('suggestions', []))}." if c.get("suggestions") else ""
                out.append(f"Lot {lot} tidak ditemukan di basis data.{hint} Mohon periksa kembali ID lot.")
            else:
                out.append(f"Lot {c['lot_id']} berstatus {c['status']} dengan kelengkapan dokumen wajib "
                           f"{c['required_completeness_pct']}% [tool:validate_lot].")
                for issue in c.get("issues", [])[:2]:
                    out.append(f"Masalah: {issue['message']} [tool:validate_lot].")
                if not c.get("issues"):
                    out.append("Tidak ada masalah yang terdeteksi pada paket dokumen [tool:validate_lot].")
        docs = results.get("get_lot_documents")
        if docs is not None and docs.ok:
            kinds = sorted({d["doc_type"] for d in docs.content["documents"]})
            out.append(f"Lot memiliki {docs.content['document_count']} dokumen terdaftar "
                       f"({len(kinds)} jenis) [tool:get_lot_documents].")
        vd = results.get("check_document_validity")
        if vd is not None and vd.ok:
            bad = vd.content["attention_needed"]
            out.append((f"Perlu perhatian pada masa berlaku: {', '.join(bad)}" if bad
                        else "Seluruh dokumen bermasa berlaku masih aman") + " [tool:check_document_validity].")
        tr = results.get("trace_document_dependency")
        if tr is not None and tr.ok:
            cons = ", ".join(tr.content["hops"][0]["constraints"])
            out.append(f"Dokumen {tr.content['from']} terhubung ke {tr.content['to']} lewat batasan: {cons} "
                       "[tool:trace_document_dependency].")
        ls = results.get("list_lots")
        if ls is not None and ls.ok:
            cnt = ", ".join(f"{k} {v}" for k, v in ls.content["count_by_status"].items())
            out.append(f"Dari {ls.content['total_lots']} lot: {cnt}. Contoh ID: "
                       f"{', '.join(ls.content['sample_lot_ids'][:3])} [tool:list_lots].")
        kb = results.get("search_knowledge_base")
        if kb is not None:
            c = kb.content
            if isinstance(c, dict) and c.get("status") == "OK" and c.get("passages"):
                for p in c["passages"][:2]:
                    best = self._best_sentences(p["text"], q, 1)
                    if best:
                        out.append(f"Menurut {p['doc_title']}: {best[0]} [{p['chunk_id']}].")
            else:
                out.append("Informasi yang Anda tanyakan tidak ditemukan di basis pengetahuan SOP, kebijakan, "
                           "dan ringkasan EUDR koperasi.")
        if val is not None and val.ok:
            out.append("Ini pemeriksaan awal berbasis metadata, bukan nasihat hukum.")
        return " ".join(out) or ("Informasi yang Anda tanyakan tidak ditemukan. Saya dapat membantu memeriksa "
                                 "status dokumen lot atau menjawab prosedur EUDR dari SOP koperasi.")
