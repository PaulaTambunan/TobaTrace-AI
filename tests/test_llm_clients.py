"""Tes GeminiLLM tanpa jaringan: klien SDK diganti objek palsu; tipe SDK (types.*) tetap asli."""
import asyncio

import pytest
from fastmcp import Client
from google.genai import errors, types

from src.agent_core import MCPToolbox
from src.llm_clients import GeminiLLM, LLMTurn, Message, ToolCall, ToolResult
from src.mcp_server import mcp


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    async def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents, config))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class FakeClient:
    def __init__(self, outcomes):
        self.aio = type("Aio", (), {"models": FakeModels(outcomes)})()


def resp(parts):
    return types.GenerateContentResponse.model_validate(
        {"candidates": [{"content": {"role": "model", "parts": parts}, "finish_reason": "STOP"}]})


def make(outcomes, **kw):
    fc = FakeClient(outcomes)
    return GeminiLLM(client=fc, **kw), fc.aio.models


def test_default_model_is_gemini_35_flash_lite():
    llm, _ = make([])
    assert llm.model == "gemini-3.5-flash-lite"


def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiLLM()


def test_parse_separates_thought_text_and_function_calls():
    llm, models = make([resp([
        {"text": "Perlu cek status lot dulu.", "thought": True},
        {"text": "Thought: saya cek lot."},
        {"function_call": {"name": "validate_lot", "args": {"lot_id": "LOT-2026-0001"}}},
    ])])
    turn = asyncio.run(llm.generate([Message("user", "status lot?")], [], "sys"))
    assert turn.thought == "Perlu cek status lot dulu." and turn.text == "Thought: saya cek lot."
    assert turn.tool_calls == [ToolCall("validate_lot", {"lot_id": "LOT-2026-0001"})]
    assert turn.raw is not None  # dipertahankan untuk replay (thought signature)


def test_empty_or_blocked_candidate_returns_empty_turn():
    r = types.GenerateContentResponse.model_validate({"candidates": [{"finish_reason": "SAFETY"}]})
    llm, _ = make([r])
    turn = asyncio.run(llm.generate([Message("user", "x")], [], "s"))
    assert turn.text == "" and not turn.tool_calls and "SAFETY" in turn.finish_reason


def test_history_conversion_roles_and_function_response():
    llm, models = make([resp([{"text": "ok"}])])
    msgs = [
        Message("user", "status LOT-2026-0001?"),
        Message("model", "Thought: cek", [ToolCall("validate_lot", {"lot_id": "LOT-2026-0001"})]),
        Message("tool", tool_results=[ToolResult("validate_lot", True, {"ok": True, "status": "VALID"}),
                                      ToolResult("list_lots", False, {"ok": False, "error_code": "X"})]),
    ]
    asyncio.run(llm.generate(msgs, [], "sys"))
    _, contents, cfg = models.calls[0]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts[1].function_call.name == "validate_lot"
    fr = [p.function_response for p in contents[2].parts]
    assert fr[0].response == {"result": {"ok": True, "status": "VALID"}}
    assert "error" in fr[1].response  # hasil gagal dikirim sebagai 'error'
    assert cfg.system_instruction == "sys"


def test_raw_model_content_is_replayed_verbatim():
    llm, models = make([resp([{"text": "ok"}])])
    raw = types.Content(role="model", parts=[types.Part(text="asli", thought_signature=b"sig")])
    asyncio.run(llm.generate([Message("user", "a"), Message("model", "x", raw=raw), Message("user", "b")], [], "s"))
    assert models.calls[0][1][1] is raw


def test_config_disables_auto_function_calling_and_enables_thoughts():
    llm, _ = make([])
    cfg = llm._config([{"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}], "s")
    assert cfg.automatic_function_calling.disable is True
    assert cfg.thinking_config.include_thoughts is True
    assert cfg.tools[0].function_declarations[0].name == "t"
    assert llm._config([], "s").tools is None  # jawaban paksa tanpa alat


def test_all_mcp_tool_schemas_are_accepted_by_sdk():
    async def go():
        async with Client(mcp) as c:
            return (await MCPToolbox(c).load()).specs()
    specs = asyncio.run(go())
    llm, _ = make([])
    cfg = llm._config(specs, "s")
    names = {d.name for d in cfg.tools[0].function_declarations}
    assert names == {s["name"] for s in specs} and len(names) == 5


def test_retries_on_503_then_succeeds(monkeypatch):
    async def no_sleep(_):
        return None
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    llm, models = make([errors.ServerError(503, {"error": {"message": "overloaded"}}),
                        errors.ClientError(429, {"error": {"message": "quota"}}),
                        resp([{"text": "berhasil"}])])
    turn = asyncio.run(llm.generate([Message("user", "x")], [], "s"))
    assert turn.text == "berhasil" and len(models.calls) == 3


def test_non_retryable_error_is_raised_immediately():
    llm, models = make([errors.ClientError(400, {"error": {"message": "bad request"}})])
    with pytest.raises(errors.ClientError):
        asyncio.run(llm.generate([Message("user", "x")], [], "s"))
    assert len(models.calls) == 1


def test_gives_up_after_max_attempts(monkeypatch):
    async def no_sleep(_):
        return None
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    llm, models = make([errors.ServerError(503, {"error": {"message": "x"}})] * 5, max_attempts=3)
    with pytest.raises(errors.ServerError):
        asyncio.run(llm.generate([Message("user", "x")], [], "s"))
    assert len(models.calls) == 3
