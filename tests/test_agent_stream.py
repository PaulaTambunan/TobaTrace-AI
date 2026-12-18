"""Tes hook streaming ``on_step`` pada ReActAgent (Milestone 5)."""
import asyncio

from src.agent_core import LocalTool, LocalToolbox, ReActAgent, TraceStep
from src.llm_clients import LLMTurn, ToolCall
from src.offline import ScriptedLLM


def _toolbox():
    spec = {"name": "echo", "description": "d", "parameters": {"type": "object"}}
    return LocalToolbox([LocalTool(spec, lambda a: {"ok": True, "echo": a.get("x")})])


def _policy(msgs, tools, system):
    if not any(m.role == "tool" for m in msgs):
        return LLMTurn(text="Thought: perlu echo.", tool_calls=[ToolCall("echo", {"x": 1})])
    return LLMTurn(text="Selesai.")


def test_on_step_receives_every_trace_step_in_order():
    seen: list[TraceStep] = []
    r = asyncio.run(ReActAgent(ScriptedLLM(_policy), _toolbox()).run("?", on_step=seen.append))
    assert [s.kind for s in seen] == [t.kind for t in r.trace] == ["thought", "action", "observation", "final"]
    assert seen[1].text.startswith("echo(") and seen[2].data == {"ok": True, "echo": 1}


def test_steps_arrive_while_running_not_only_at_the_end():
    """Action harus sudah terkirim sebelum alat selesai (agar UI bisa menandai 'sedang berjalan')."""
    order: list[str] = []

    async def slow(args):
        order.append("tool-start")
        await asyncio.sleep(0.05)
        order.append("tool-end")
        return {"ok": True}
    spec = {"name": "slow", "description": "d", "parameters": {"type": "object"}}
    tb = LocalToolbox([LocalTool(spec, slow)])

    def policy(msgs, tools, system):
        if not any(m.role == "tool" for m in msgs):
            return LLMTurn(tool_calls=[ToolCall("slow", {})])
        return LLMTurn(text="ok")
    asyncio.run(ReActAgent(ScriptedLLM(policy), tb).run("?", on_step=lambda s: order.append(s.kind)))
    assert order.index("action") < order.index("tool-start") < order.index("tool-end") < order.index("observation")


def test_callback_exception_never_breaks_the_agent():
    def boom(step):
        raise RuntimeError("UI rusak")
    r = asyncio.run(ReActAgent(ScriptedLLM(_policy), _toolbox()).run("?", on_step=boom))
    assert r.stop_reason == "final" and r.answer.startswith("Selesai")


def test_default_without_callback_is_unchanged():
    r = asyncio.run(ReActAgent(ScriptedLLM(_policy), _toolbox()).run("?"))
    assert isinstance(r.trace, list) and len(r.trace) == 4
