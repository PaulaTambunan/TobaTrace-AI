"""Milestone 4: abstraksi klien LLM.

Agen (src/agent_core.py) hanya bergantung pada tipe netral-penyedia di berkas ini, sehingga:
* produksi memakai ``GeminiLLM`` (SDK resmi ``google-genai``, model Gemini 3.5 Flash-Lite);
* pengujian dan dry-run memakai ``ScriptedLLM`` (src/offline.py) tanpa jaringan.
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def load_dotenv(path: str | Path = ".env") -> None:
    """Muat KEY=VALUE dari berkas .env ke os.environ (tanpa menimpa variabel yang sudah ada)."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip("\"'"))


# ------------------------------------------------------------------ tipe netral
@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: Any


@dataclass
class Message:
    """Satu giliran percakapan. role: 'user' | 'model' | 'tool'."""

    role: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    raw: Any = None  # konten asli penyedia (mis. memuat thought signature Gemini)


@dataclass
class LLMTurn:
    """Keluaran satu panggilan LLM: teks, ringkasan pemikiran, dan permintaan tool."""

    text: str = ""
    thought: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None
    finish_reason: str = ""


class LLMClient(Protocol):
    async def generate(self, messages: list[Message], tools: list[dict], system: str) -> LLMTurn:
        """``tools``: daftar {name, description, parameters (JSON Schema)}; kosong = tanpa tool."""
        ...


# --------------------------------------------------------------------- Gemini
class GeminiLLM:
    """Klien Gemini 3.5 Flash-Lite dengan function calling manual (tanpa auto-call).

    Pemanggilan tool dinonaktifkan dari mode otomatis SDK agar siklus
    Thought-Action-Observation dikendalikan dan dicatat oleh agen sendiri.
    """

    RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        include_thoughts: bool = True,
        max_attempts: int = 4,
        client: Any = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.include_thoughts = include_thoughts
        self.max_attempts = max_attempts
        if client is not None:  # injeksi untuk pengujian
            self._client = client
            return
        load_dotenv()
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY belum diatur. Salin .env.example ke .env atau ekspor variabel "
                "lingkungan GEMINI_API_KEY (kunci dari Google AI Studio)."
            )
        from google import genai

        self._client = genai.Client(api_key=key)

    # -- konversi netral -> tipe SDK
    @staticmethod
    def _to_content(m: Message):
        from google.genai import types

        if m.role == "user":
            return types.Content(role="user", parts=[types.Part(text=m.text)])
        if m.role == "model":
            if m.raw is not None:
                return m.raw
            parts = [types.Part(text=m.text)] if m.text else []
            parts += [types.Part.from_function_call(name=c.name, args=c.args) for c in m.tool_calls]
            return types.Content(role="model", parts=parts)
        if m.role == "tool":
            parts = [
                types.Part.from_function_response(
                    name=r.name, response={"result" if r.ok else "error": r.content}
                )
                for r in m.tool_results
            ]
            return types.Content(role="user", parts=parts)
        raise ValueError(f"role tidak dikenal: {m.role}")

    def _config(self, tools: list[dict], system: str):
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=t["name"], description=t["description"], parameters_json_schema=t["parameters"]
            )
            for t in tools
        ]
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(include_thoughts=self.include_thoughts),
        )

    async def generate(self, messages: list[Message], tools: list[dict], system: str) -> LLMTurn:
        from google.genai import errors

        contents = [self._to_content(m) for m in messages]
        config = self._config(tools, system)
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = await self._client.aio.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except errors.APIError as exc:
                if getattr(exc, "code", None) not in self.RETRYABLE or attempt == self.max_attempts:
                    raise
                await asyncio.sleep(min(2 ** attempt, 20))  # backoff eksponensial
        return self._parse(resp)

    @staticmethod
    def _parse(resp) -> LLMTurn:
        cand = (resp.candidates or [None])[0]
        if cand is None or cand.content is None or not cand.content.parts:
            reason = str(getattr(cand, "finish_reason", "") or "EMPTY")
            return LLMTurn(finish_reason=reason)
        text, thought, calls = [], [], []
        for p in cand.content.parts:
            if p.function_call is not None:
                calls.append(ToolCall(p.function_call.name, dict(p.function_call.args or {})))
            elif p.text:
                (thought if p.thought else text).append(p.text)
        return LLMTurn(
            text="".join(text).strip(), thought="".join(thought).strip(), tool_calls=calls,
            raw=cand.content, finish_reason=str(getattr(cand, "finish_reason", "") or ""),
        )
