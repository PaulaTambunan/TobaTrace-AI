"""Tes integrasi: seluruh tumpukan (agen + MCP stdio + RAG ChromaDB + solver) pada skenario dry-run."""
import asyncio
import json

from benchmarks.run_agent_scenarios import SCENARIOS, Scenario, evaluate, judge_groundedness, run_scenarios
from src.agent_core import AgentResult, TraceStep
from src.grounding import Evidence, GroundingReport
from src.llm_clients import LLMTurn, load_dotenv
from src.offline import ScriptedLLM


def test_all_dry_run_scenarios_pass_end_to_end(tmp_path):
    summaries = asyncio.run(run_scenarios("dry-run", None, False, tmp_path))
    assert [s["id"] for s in summaries] == ["S1", "S2", "S3", "S4", "S5"]
    assert all(s["passed"] for s in summaries), [s for s in summaries if not s["passed"]]
    t = tmp_path / "docs" / "transcripts" / "dry-run"
    assert {p.name for p in t.glob("*.md")} == {f"S{i}.md" for i in range(1, 6)}
    assert "BERSKRIP" in (t / "S3.md").read_text(encoding="utf-8")  # pelabelan jujur
    data = json.loads((tmp_path / "docs" / "agent_eval_dry-run.json").read_text(encoding="utf-8"))
    assert "BERSKRIP" in data["mode"]


def test_s3_is_multi_step_and_s4_self_corrects(tmp_path):
    by_id = {s["id"]: s for s in asyncio.run(run_scenarios("dry-run", ["S3", "S4"], False, tmp_path))}
    assert by_id["S3"]["tool_calls"] == ["validate_lot", "search_knowledge_base"]
    assert by_id["S4"]["tool_calls"] == ["validate_lot", "validate_lot", "trace_document_dependency"]
    assert by_id["S4"]["checks"]["self_corrected"]


def _result(tools, answer="x", problems=None):
    r = AgentResult("q", answer, answer, "final", 2, grounding=GroundingReport(problems=problems or [], ok=not problems),
                    evidence=Evidence())
    r.trace = [TraceStep(1, "action", f"{t}({{}})") for t in tools]
    return r


def test_evaluate_flags_unneeded_and_duplicate_tools_and_missing_required():
    sc = Scenario("T", "t", "q", {"validate_lot"}, {"validate_lot"})
    assert evaluate(sc, _result(["validate_lot"]))["passed"]
    bad = evaluate(sc, _result(["validate_lot", "list_lots"]))
    assert not bad["checks"]["no_unneeded_tools"] and not bad["passed"]
    assert not evaluate(sc, _result(["list_lots"]))["checks"]["required_tools_used"]
    assert not evaluate(sc, _result(["validate_lot"], problems=["FABRICATED_CITATION"]))["checks"]["grounding_ok"]


def test_scenario_catalog_has_multistep_selfcorrection_refusal_and_injection():
    ids = {s.id: s for s in SCENARIOS}
    assert len(ids["S3"].required_tools) == 2 and ids["S4"].expect_self_correction
    assert ids["S5"].expect_refusal and ids["S6"].policy is None


def test_judge_parses_json_and_tolerates_garbage():
    r = _result([], "Lot ditahan [SOP-07_x-000].")
    ok = asyncio.run(judge_groundedness(ScriptedLLM(lambda m, t, s: LLMTurn(
        text='```json\n{"supported": true, "unsupported_claims": []}\n```')), r))
    assert ok["supported"] is True
    bad = asyncio.run(judge_groundedness(ScriptedLLM(lambda m, t, s: LLMTurn(text="entah")), r))
    assert bad["supported"] is None


def test_load_dotenv_does_not_override_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# komentar\nGEMINI_API_KEY="kunci-dari-file"\nFOO_BAR=baz\nBROKEN\n', encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("FOO_BAR", "sudah-ada")
    load_dotenv(env)
    import os
    assert os.environ["GEMINI_API_KEY"] == "kunci-dari-file" and os.environ["FOO_BAR"] == "sudah-ada"
    load_dotenv(tmp_path / "tidak-ada")  # tidak error
    monkeypatch.delenv("GEMINI_API_KEY")
