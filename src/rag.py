"""Milestone 4: lapisan RAG (retrieval) di atas indeks ChromaDB Milestone 3.

Modul ini hanya MENGAMBIL potongan dokumen (retrieval). Pembentukan jawaban dilakukan
oleh agen (src/agent_core.py). Dua hal ditambahkan di atas M3 untuk mitigasi halusinasi:

1. Ambang penolakan: hanya potongan dengan skor cosine >= ``threshold`` (default 0,45,
   hasil sweep M3) yang diteruskan ke LLM. Bila tidak ada, ``answerable=False`` dan
   LLM tidak menerima konteks apa pun, sehingga tidak ada bahan untuk mengarang.
2. ID sitasi yang dapat diverifikasi: setiap potongan membawa ``chunk_id`` (mis.
   ``SOP-07_kebun_deforestasi-001``) yang sama dengan ID di ChromaDB. Agen mewajibkan
   LLM mengutip ID ini, lalu memeriksanya terhadap potongan yang benar-benar diambil.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

from .ingest import (COLLECTION_NAME, DEFAULT_CHUNK_SIZE, DEFAULT_DB_PATH, DEFAULT_MODEL,
                     DEFAULT_OVERLAP, load_corpus)

DEFAULT_THRESHOLD = 0.45  # sama dengan src/benchmark.py (M3)
MAX_K = 5

# embed_fn: daftar teks -> daftar vektor (sudah dinormalisasi L2).
EmbedFn = Callable[[Sequence[str]], "list[list[float]]"]


@dataclass(frozen=True)
class Passage:
    """Satu potongan dokumen hasil pencarian beserta metadata sitasinya."""

    chunk_id: str
    doc_id: str
    doc_title: str
    doc_type: str
    source: str
    chunk: int
    score: float
    text: str

    def citation(self) -> str:
        return f"[{self.chunk_id}]"


@dataclass
class RetrievalResult:
    query: str
    threshold: float
    top_score: float
    passages: list[Passage] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        """True bila ada minimal satu potongan di atas ambang."""
        return bool(self.passages)

    def to_dict(self) -> dict:
        d = {
            "query": self.query,
            "status": "OK" if self.answerable else "NO_RELEVANT_DOCUMENT",
            "threshold": self.threshold,
            "top_score": round(self.top_score, 4),
            "passages": [asdict(p) for p in self.passages],
        }
        if not self.answerable:
            d["instruction"] = (
                "Tidak ada dokumen korpus yang relevan. Jangan menjawab dari pengetahuan "
                "sendiri; sampaikan bahwa informasi tidak ditemukan di basis pengetahuan."
            )
        return d


def default_embed_fn(model_name: str = DEFAULT_MODEL) -> EmbedFn:
    """Embedder produksi: Sentence-Transformers (dimuat sekali, ditunda sampai dipakai)."""
    holder: dict = {}

    def embed(texts: Sequence[str]) -> list[list[float]]:
        if "model" not in holder:
            from sentence_transformers import SentenceTransformer

            holder["model"] = SentenceTransformer(model_name)
        return holder["model"].encode(list(texts), normalize_embeddings=True).tolist()

    return embed


class Retriever:
    """Pencari semantik atas koleksi ChromaDB ``enterprise_kb``."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        embed_fn: Optional[EmbedFn] = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold harus di antara 0 dan 1")
        self.db_path = str(db_path)
        self.threshold = threshold
        self._embed = embed_fn or default_embed_fn()
        self._collection_name = collection_name
        self._collection = None

    def _get_collection(self):
        if self._collection is None:
            import chromadb

            client = chromadb.PersistentClient(path=self.db_path)
            try:
                self._collection = client.get_collection(self._collection_name)
            except Exception as exc:  # koleksi belum dibangun
                raise RuntimeError(
                    f"Koleksi '{self._collection_name}' tidak ditemukan di {self.db_path}. "
                    "Jalankan `python src/ingest.py` terlebih dahulu."
                ) from exc
        return self._collection

    def search(self, query: str, k: int = 3, doc_type: Optional[str] = None) -> RetrievalResult:
        """Cari top-k potongan; buang yang skornya di bawah ambang."""
        query = (query or "").strip()
        if not query:
            raise ValueError("query tidak boleh kosong")
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k harus di antara 1 dan {MAX_K}")

        col = self._get_collection()
        kwargs = {"where": {"doc_type": doc_type}} if doc_type else {}
        res = col.query(
            query_embeddings=[self._embed([query])[0]],
            n_results=min(k, max(col.count(), 1)),
            **kwargs,
        )
        ids, docs = res["ids"][0], res["documents"][0]
        metas, dists = res["metadatas"][0], res["distances"][0]
        scored = [1.0 - d for d in dists]  # cosine similarity = 1 - jarak cosine
        passages = [
            Passage(
                chunk_id=i, doc_id=m["doc_id"], doc_title=m["doc_title"], doc_type=m["doc_type"],
                source=m["source"], chunk=int(m["chunk"]), score=round(s, 4), text=t,
            )
            for i, t, m, s in zip(ids, docs, metas, scored)
            if s >= self.threshold
        ]
        return RetrievalResult(query, self.threshold, max(scored, default=0.0), passages)


def index_with_embedder(
    embed_fn: EmbedFn,
    *,
    corpus_dir: str | Path = "data/corpus",
    db_path: str | Path = DEFAULT_DB_PATH,
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Bangun indeks dengan embedder sembarang (untuk uji offline). Skema sama dengan M3."""
    import chromadb

    records = load_corpus(corpus_dir, size, overlap)
    col = chromadb.PersistentClient(path=str(db_path)).get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"}
    )
    col.upsert(
        ids=[r["id"] for r in records],
        documents=[r["text"] for r in records],
        metadatas=[r["metadata"] for r in records],
        embeddings=embed_fn([r["text"] for r in records]),
    )
    return len(records)
