"""Milestone 5: pelindung panggilan LLM untuk antarmuka web.

Live run Milestone 4 memperlihatkan masalah nyata: kuota gratis Gemini (15 permintaan per menit)
tercapai di tengah skenario dan agen berhenti dengan ``llm_error``. Satu pertanyaan multi-langkah
memanggil LLM 2 sampai 4 kali, sehingga beberapa pengguna serentak mudah melampaui kuota.

* ``RateLimitedLLM``  : jendela geser (default 12 panggilan per 60 detik, di bawah batas 15) yang
                         MENUNGGU alih-alih gagal. Lama tunggu dilaporkan ke UI lewat ContextVar
                         ``wait_callback`` agar pengguna melihat "Menunggu kuota API 8 dtk".
* ``ObservedLLM``     : membungkus LLM untuk melaporkan awal/akhir tiap panggilan (indikator
                         "model sedang berpikir" dan hitungan panggilan).
* ``classify_llm_error``: memetakan teks galat teknis ke kode dan pesan yang dapat dipahami staf.
"""
from __future__ import annotations

import asyncio
import contextvars
import re
import time
from collections import deque
from typing import Awaitable, Callable, Optional

from .llm_clients import LLMClient, LLMTurn, Message

# Callback per-permintaan: dipasang UI pada konteks task permintaan, dibaca oleh pembatas laju.
wait_callback: contextvars.ContextVar[Optional[Callable[[float], None]]] = contextvars.ContextVar(
    "wait_callback", default=None
)


class RateLimitExceeded(RuntimeError):
    """Antrean kuota lebih lama dari ``max_wait``; lebih baik menolak sopan daripada membeku."""


class RateLimitedLLM:
    """Jendela geser: paling banyak ``max_calls`` panggilan per ``window`` detik, adil (FIFO)."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        max_calls: int = 12,
        window: float = 60.0,
        max_wait: float = 45.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_calls < 1 or window <= 0:
            raise ValueError("max_calls harus >= 1 dan window > 0")
        self.inner, self.max_calls, self.window, self.max_wait = inner, max_calls, window, max_wait
        self._clock, self._sleep = clock, sleep
        self._calls: deque[float] = deque()
        self._lock: Optional[asyncio.Lock] = None  # dibuat malas agar terikat ke event loop yang benar
        self.total_waited = 0.0

    def usage(self) -> tuple[int, int]:
        """(panggilan dalam jendela saat ini, batas) untuk indikator UI."""
        now = self._clock()
        return sum(1 for t in self._calls if now - t < self.window), self.max_calls

    async def _acquire(self) -> None:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:  # FIFO: penunggu berikutnya baru dilayani setelah yang di depan
            while True:
                now = self._clock()
                while self._calls and now - self._calls[0] >= self.window:
                    self._calls.popleft()
                if len(self._calls) < self.max_calls:
                    self._calls.append(now)
                    return
                wait = self.window - (now - self._calls[0])
                if wait > self.max_wait:
                    raise RateLimitExceeded(
                        f"Antrean kuota API {wait:.0f} detik melebihi batas {self.max_wait:.0f} detik"
                    )
                cb = wait_callback.get()
                if cb is not None:
                    try:
                        cb(wait)
                    except Exception:  # noqa: BLE001 - tampilan tidak boleh mematikan pembatas
                        pass
                self.total_waited += wait
                await self._sleep(wait)

    async def generate(self, messages: list[Message], tools: list[dict], system: str) -> LLMTurn:
        await self._acquire()
        return await self.inner.generate(messages, tools, system)


class ObservedLLM:
    """Melaporkan awal dan akhir tiap panggilan LLM (untuk indikator status di UI)."""

    def __init__(
        self,
        inner: LLMClient,
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[float, bool], None]] = None,
    ) -> None:
        self.inner, self.on_start, self.on_end = inner, on_start, on_end
        self.calls = 0

    async def generate(self, messages: list[Message], tools: list[dict], system: str) -> LLMTurn:
        self.calls += 1
        t0, ok = time.perf_counter(), False
        if self.on_start:
            self.on_start()
        try:
            turn = await self.inner.generate(messages, tools, system)
            ok = True
            return turn
        finally:
            if self.on_end:
                self.on_end(time.perf_counter() - t0, ok)


_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    ("QUOTA", re.compile(r"429|RESOURCE_EXHAUSTED|rate.?limit|quota|kuota|RateLimitExceeded", re.I),
     "Kuota API Gemini sedang penuh. Tunggu sekitar satu menit lalu coba lagi."),
    ("AUTH", re.compile(r"401|403|API key|PERMISSION_DENIED|UNAUTHENTICATED|GEMINI_API_KEY", re.I),
     "Kunci API Gemini tidak valid atau belum diatur. Periksa GEMINI_API_KEY pada berkas .env."),
    ("SERVER", re.compile(r"\b5\d\d\b|UNAVAILABLE|INTERNAL|overloaded|ServerError", re.I),
     "Layanan Gemini sedang sibuk. Coba lagi beberapa saat."),
    ("TIMEOUT", re.compile(r"timeout|timed out|TimeoutError|melebihi batas", re.I),
     "Permintaan terlalu lama diproses dan dihentikan. Coba pertanyaan yang lebih ringkas."),
    ("NETWORK", re.compile(r"connect|network|DNS|unreachable|Connection", re.I),
     "Tidak dapat menghubungi layanan model. Periksa koneksi internet."),
]


def classify_llm_error(error: "BaseException | str") -> tuple[str, str]:
    """(kode, pesan pengguna) dari pengecualian atau teks galat. Kode: QUOTA, AUTH, SERVER, ..."""
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    for code, pattern, message in _PATTERNS:
        if pattern.search(text):
            return code, message
    return "UNKNOWN", "Terjadi kendala saat menghubungi model. Coba lagi; jika berulang, hubungi tim teknis."
