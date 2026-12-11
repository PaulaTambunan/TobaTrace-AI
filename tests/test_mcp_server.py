import asyncio
import csv
import json
import sys
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from src import mcp_server
from src.mcp_server import dependency_graph, mcp

ROOT = Path(__file__).resolve().parent.parent


def _hint(obj, snake, camel):
    """Kompatibel lintas versi MCP SDK (nama atribut snake_case vs camelCase)."""
    return getattr(obj, snake) if hasattr(obj, snake) else getattr(obj, camel)


def call(name, args, raise_on_error=True):
    async def go():
        async with Client(mcp) as c:
            return await c.call_tool(name, args, raise_on_error=raise_on_error)
    return asyncio.run(go())


def test_server_exposes_five_read_only_tools():
    async def go():
        async with Client(mcp) as c:
            return await c.list_tools()
    tools = asyncio.run(go())
    assert {t.name for t in tools} == {"validate_lot", "get_lot_documents", "list_lots",
                                       "check_document_validity", "trace_document_dependency"}
    for t in tools:
        a = t.annotations
        assert _hint(a, "read_only_hint", "readOnlyHint") is True
        assert _hint(a, "destructive_hint", "destructiveHint") is False
        assert t.description and getattr(t, "input_schema", None) is not None


def test_lot_id_schema_has_strict_pattern():
    async def go():
        async with Client(mcp) as c:
            return {t.name: t for t in await c.list_tools()}
    tools = asyncio.run(go())
    assert tools["validate_lot"].input_schema["properties"]["lot_id"]["pattern"] == r"^LOT-[0-9]{4}-[0-9]{4}$"


def test_validate_lot_matches_ground_truth_labels_for_all_300_lots():
    """Status dari alat MCP harus sama dengan label dataset untuk seluruh lot."""
    labels = {r["lot_id"]: r["expected_status"] for r in csv.DictReader(open(ROOT / "data/labels.csv"))}

    async def go():
        async with Client(mcp) as c:
            return {lot: (await c.call_tool("validate_lot", {"lot_id": lot})).data["status"] for lot in labels}
    got = asyncio.run(go())
    assert len(got) == 300 and got == labels


def test_validate_lot_incomplete_reports_missing_slot():
    d = call("validate_lot", {"lot_id": "LOT-2026-0010"}).data
    assert d["ok"] and d["status"] == "INCOMPLETE" and d["required_completeness_pct"] == 89
    assert d["issues"][0]["slot"] == "legality_land" and d["issues"][0]["kind"] == "MISSING"
    assert "bukan nasihat hukum" in d["disclaimer"]


def test_validate_lot_valid_returns_selected_documents():
    d = call("validate_lot", {"lot_id": "LOT-2026-0001"}).data
    assert d["status"] == "VALID" and d["is_valid"] and d["selected_documents"]["dds_statement"]


@pytest.mark.parametrize("bad", ["LOT-２０２６-０００１", "LOT-٢٠٢٦-٠٠٠١", "lot 2026-1", "LOT-2026-1", "lot-2026-0001", "", "LOT-2026-0001; DROP TABLE"])
def test_malformed_lot_id_rejected_by_schema(bad):
    r = call("validate_lot", {"lot_id": bad}, raise_on_error=False)
    assert r.is_error  # ditolak sebelum kode alat berjalan


def test_wrong_type_and_missing_args_rejected():
    assert call("validate_lot", {"lot_id": 123}, raise_on_error=False).is_error
    assert call("validate_lot", {}, raise_on_error=False).is_error
    assert call("list_lots", {"limit": 0}, raise_on_error=False).is_error
    assert call("list_lots", {"limit": 51}, raise_on_error=False).is_error
    assert call("list_lots", {"status": "BOGUS"}, raise_on_error=False).is_error


def test_unknown_lot_returns_structured_error_with_hint():
    d = call("validate_lot", {"lot_id": "LOT-2026-9999"}).data
    assert d["ok"] is False and d["error_code"] == "LOT_NOT_FOUND" and "hint" in d


def test_list_lots_counts_and_filter():
    d = call("list_lots", {"status": "INCOMPLETE", "limit": 3}).data
    assert d["total_lots"] == 300
    assert d["count_by_status"] == {"INCOMPLETE": 15, "INCONSISTENT": 31, "INVALID_DOCUMENT": 31, "VALID": 223}
    assert d["matching_lots"] == 15 and len(d["sample_lot_ids"]) == 3


def test_get_lot_documents():
    d = call("get_lot_documents", {"lot_id": "LOT-2026-0007"}).data  # lot resubmisi
    assert d["ok"] and d["document_count"] == len(d["documents"]) > 9
    assert any(x["version"] == 2 for x in d["documents"])


def test_check_document_validity_flags_expired_legality():
    d = call("check_document_validity", {"lot_id": "LOT-2026-0006"}).data  # label: expired_legality
    assert d["ok"] and d["attention_needed"]
    assert any(r["state"] == "EXPIRED" and r["days_remaining"] < 0 for r in d["documents"])
    ok = call("check_document_validity", {"lot_id": "LOT-2026-0001", "within_days": 1}).data
    assert ok["ok"] and all(r["state"] in ("OK", "EXPIRING_SOON") for r in ok["documents"])


def test_dependency_graph_is_derived_from_solver_constraints():
    graph, names = dependency_graph()
    assert len(graph) == 11 and all(graph[n] for n in graph)  # terhubung, tanpa simpul yatim
    assert names[("production_record", "dds_statement")] == names[("dds_statement", "production_record")]
    assert "neraca_massa_produksi>=ekspor" in names[("dds_statement", "production_record")]


def test_trace_document_dependency_path_and_errors():
    d = call("trace_document_dependency", {"from_slot": "certification", "to_slot": "deforestation_evidence"}).data
    assert d["ok"] and d["path"][0] == "certification" and d["path"][-1] == "deforestation_evidence"
    assert len(d["hops"]) == len(d["path"]) - 1 and d["total_cost"] == len(d["hops"])
    assert all(h["constraints"] for h in d["hops"])
    same = call("trace_document_dependency", {"from_slot": "legality_env", "to_slot": "legality_env"}).data
    assert same["error_code"] == "SAME_SLOT"
    assert call("trace_document_dependency", {"from_slot": "foo", "to_slot": "legality_env"},
                raise_on_error=False).is_error


def test_tools_are_idempotent_read_only():
    a = call("validate_lot", {"lot_id": "LOT-2026-0031"}).data
    b = call("validate_lot", {"lot_id": "LOT-2026-0031"}).data
    assert a == b


def test_unexpected_exception_becomes_internal_error_without_traceback(monkeypatch, capsys):
    def boom():
        raise RuntimeError("rahasia: /etc/passwd")
    monkeypatch.setattr(mcp_server, "ds", boom)
    d = call("validate_lot", {"lot_id": "LOT-2026-0001"}).data
    assert d["ok"] is False and d["error_code"] == "INTERNAL_ERROR"
    assert "passwd" not in json.dumps(d) and "Traceback" not in json.dumps(d)


def test_real_stdio_transport_roundtrip():
    """Server dijalankan sebagai proses terpisah (transport stdio, seperti pada produksi)."""
    transport = StdioTransport(command=sys.executable, args=["-m", "src.mcp_server"], cwd=str(ROOT))

    async def go():
        async with Client(transport) as c:
            names = [t.name for t in await c.list_tools()]
            res = await c.call_tool("validate_lot", {"lot_id": "LOT-2026-0023"})
            return names, res.data
    names, data = asyncio.run(go())
    assert "validate_lot" in names and data["status"] == "INCOMPLETE"
