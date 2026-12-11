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
