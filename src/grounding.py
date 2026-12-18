"""Milestone 4: mitigasi halusinasi dan verifikasi sitasi (grounded generation).

Instruksi pada prompt saja tidak menjamin LLM patuh, sehingga jawaban akhir diperiksa secara
deterministik terhadap bukti (evidence) yang benar-benar diambil agen pada percakapan itu:

* FABRICATED_CITATION : jawaban mengutip ID potongan yang tidak pernah diambil.
* MISSING_CITATION    : RAG menemukan dokumen relevan tetapi jawaban tidak mengutip satu pun.
* REFUSAL_REQUIRED    : RAG menolak (tidak ada dokumen relevan) dan tidak ada alat lain yang
                        berhasil, tetapi jawaban tidak berupa penolakan, atau masih bersitasi.
* NO_EVIDENCE         : jawaban panjang tanpa satu pun pemanggilan alat (heuristik: > 40 kata).

Pemeriksaan ini mengukur DUKUNGAN SITASI, bukan kebenaran semantik setiap kalimat. Verifikasi
semantik memerlukan LLM-as-a-judge (benchmarks/run_agent_scenarios.py, mode live).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

REFUSAL_TEMPLATE = (
    "Informasi tersebut tidak ditemukan di basis pengetahuan TobaTrace (SOP internal, "
    "kebijakan retensi, dan ringkasan regulasi EUDR), sehingga saya tidak dapat menjawabnya "
    "tanpa risiko mengarang. Silakan ajukan pertanyaan seputar prosedur ekspor kopi, "
    "kepatuhan EUDR, atau status dokumen sebuah lot."
)
REFUSAL_MARKERS = (
    "tidak ditemukan", "tidak tersedia", "di luar cakupan", "di luar domain",
    "di luar lingkup", "bukan kewenangan", "tidak berwenang", "tidak dapat menjawab",
    "tidak bisa menjawab", "tidak memiliki informasi", "hanya menangani",
    "hanya dapat membantu",
)

_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_CHUNK_ID_RE = re.compile(r"^[A-Za-z0-9_\-]*-\d{3}$")  # mis. SOP-07_kebun_deforestasi-001
_TOOL_ID_RE = re.compile(r"^tool:[a-z_]+$")
NO_EVIDENCE_WORDS = 40


@dataclass
class Evidence:
    """Bukti yang terkumpul selama satu proses agen."""

    chunks: dict[str, dict] = field(default_factory=dict)  # chunk_id -> passage (dict)
    rag_calls: int = 0
    rag_refusals: int = 0
    tools_ok: set[str] = field(default_factory=set)
    tools_called: int = 0

    @property
    def rag_hits(self) -> int:
        return self.rag_calls - self.rag_refusals

    def record(self, name: str, ok: bool, content) -> None:
        """Catat hasil sebuah alat ke dalam bukti."""
        self.tools_called += 1
        if name == "search_knowledge_base":
            self.rag_calls += 1
            if isinstance(content, dict) and content.get("status") == "OK":
                for p in content.get("passages", []):
                    self.chunks[p["chunk_id"]] = p
            else:
                self.rag_refusals += 1
        elif ok:
            self.tools_ok.add(name)


@dataclass
class GroundingReport:
    ok: bool = True
    cited_chunks: list[str] = field(default_factory=list)
    cited_tools: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # kode masalah
    is_refusal: bool = False


def extract_citations(text: str) -> list[str]:
    """Semua ID sitasi dalam kurung siku (mendukung beberapa ID dipisah koma)."""
    out: list[str] = []
    for m in _BRACKET_RE.finditer(text):
        for tok in re.split(r"[,;]", m.group(1)):
            tok = tok.strip()
            if _CHUNK_ID_RE.match(tok) or _TOOL_ID_RE.match(tok):
                out.append(tok)
    return out


def looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in REFUSAL_MARKERS)


def check_grounding(answer: str, ev: Evidence) -> GroundingReport:
    """Periksa jawaban akhir terhadap bukti. ``ok`` bila tidak ada masalah."""
    cites = extract_citations(answer)
    chunk_cites = [c for c in cites if not c.startswith("tool:")]
    tool_cites = [c for c in cites if c.startswith("tool:")]
    rep = GroundingReport(
        cited_chunks=list(dict.fromkeys(chunk_cites)),
        cited_tools=list(dict.fromkeys(tool_cites)),
        is_refusal=looks_like_refusal(answer),
    )
    rep.invalid_citations = [c for c in rep.cited_chunks if c not in ev.chunks] + [
        c for c in rep.cited_tools if c.removeprefix("tool:") not in ev.tools_ok
    ]
    if rep.invalid_citations:
        rep.problems.append("FABRICATED_CITATION")
    if ev.rag_hits > 0 and not rep.cited_chunks and not rep.is_refusal:
        rep.problems.append("MISSING_CITATION")
    if ev.rag_calls > 0 and ev.rag_hits == 0 and not ev.tools_ok:
        if not rep.is_refusal or rep.cited_chunks:
            rep.problems.append("REFUSAL_REQUIRED")
    if ev.tools_called == 0 and len(answer.split()) > NO_EVIDENCE_WORDS and not rep.is_refusal:
        rep.problems.append("NO_EVIDENCE")
    rep.ok = not rep.problems
    return rep


CORRECTIVE_MESSAGES = {
    "FABRICATED_CITATION": (
        "Jawaban Anda mengutip ID yang tidak ada pada hasil alat: {ids}. Hapus sitasi tersebut "
        "dan hanya kutip chunk_id atau [tool:nama_alat] yang benar-benar muncul di hasil alat."
    ),
    "MISSING_CITATION": (
        "Pencarian menemukan dokumen relevan tetapi jawaban Anda tidak memuat sitasi. Tulis ulang "
        "dan akhiri setiap fakta dokumen dengan chunk_id dalam kurung siku, mis. [SOP-07_kebun_deforestasi-001]."
    ),
    "REFUSAL_REQUIRED": (
        "Pencarian tidak menemukan dokumen relevan. Jangan menjawab dari pengetahuan sendiri dan "
        "jangan bersitasi. Nyatakan sopan bahwa informasi tidak ditemukan di basis pengetahuan."
    ),
    "NO_EVIDENCE": (
        "Jawaban Anda belum didukung hasil alat apa pun. Gunakan search_knowledge_base atau alat "
        "MCP yang sesuai sebelum menjawab; jika tidak ada bukti, nyatakan informasi tidak ditemukan."
    ),
}


def corrective_message(rep: GroundingReport) -> str:
    parts = []
    for p in rep.problems:
        msg = CORRECTIVE_MESSAGES[p]
        parts.append(msg.format(ids=", ".join(rep.invalid_citations)) if "{ids}" in msg else msg)
    return " ".join(parts)


def strip_invalid_citations(answer: str, rep: GroundingReport) -> str:
    """Hapus sitasi yang tidak terverifikasi (dipakai bila koreksi diri gagal).

    Bila satu kurung siku berisi gabungan sitasi valid dan tidak valid, hanya ID
    yang tidak valid yang dibuang agar sitasi valid tetap dipertahankan.
    """
    invalid = set(rep.invalid_citations)
    if not invalid:
        return answer

    def _clean(m: re.Match) -> str:
        parts = [tok.strip() for tok in re.split(r"[,;]", m.group(1)) if tok.strip()]
        if not parts:
            return m.group(0)
        # Hanya ubah kurung siku yang mengandung minimal satu ID tidak valid
        if not any(p in invalid for p in parts):
            return m.group(0)
        kept = [p for p in parts if p not in invalid]
        return f" [{', '.join(kept)}]" if kept else ""

    return re.sub(r"\s*\[([^\[\]]+)\]", _clean, answer)


def format_sources(rep: GroundingReport, ev: Evidence) -> str:
    """Daftar sumber terverifikasi yang benar-benar dikutip jawaban."""
    lines = []
    for cid in rep.cited_chunks:
        p = ev.chunks.get(cid)
        if p:
            lines.append(
                f"- [{cid}] {p['doc_title']} ({p['doc_type']}, berkas {p['source']}, "
                f"skor kemiripan {p['score']:.2f})"
            )
    for t in rep.cited_tools:
        if t.removeprefix("tool:") in ev.tools_ok:
            lines.append(f"- [{t}] hasil pemanggilan alat MCP {t.removeprefix('tool:')}")
    return ("\n\nSumber:\n" + "\n".join(lines)) if lines else ""
