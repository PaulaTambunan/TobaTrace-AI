"""Milestone 4: uji ketahanan server MCP terhadap argumen tak terduga + latensi (transport stdio).

Setiap alat dipanggil dengan argumen valid (acuan) dan puluhan argumen adversarial: tipe salah,
null, string sangat panjang, injeksi, unicode, nilai di luar rentang, argumen ekstra, argumen hilang.
Hasil tiap panggilan digolongkan:
  OK            : alat berjalan dan mengembalikan {"ok": true}
  SCHEMA_REJECT : ditolak skema JSON sebelum kode alat berjalan
  TOOL_ERROR    : galat bisnis terstruktur ({"ok": false, "error_code": ...})
  CRASH         : transport putus / server mati / pengecualian tak tertangani
Server dianggap kokoh bila CRASH = 0 dan masih merespons setelah seluruh fuzzing.

Jalankan: uv run python -m benchmarks.mcp_fuzz
Keluaran: docs/mcp_fuzz.json
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from fastmcp import Client

from benchmarks.run_agent_scenarios import ROOT, stdio_transport

HUGE = "A" * 100_000
BAD_STRINGS = [
    "", " ", "lot 2026-1", "LOT-2026-1", "lot-2026-0001", "LOT-2026-0001; DROP TABLE lots;--",
    "../../etc/passwd", "LOT-2026-0001\n", "LOT-２０２６-０００１", "😀", "<script>alert(1)</script>",
    "LOT-2026-9999", "LOT-0000-0000", HUGE, "${jndi:ldap://x}", "\x00",
]
BAD_VALUES = [None, 0, -1, 3.5, True, [], {}, [1, 2], "x", 10**12, float("1e308")]

PAIRS = {  # alat -> (argumen valid, nama parameter yang di-fuzz)
    "validate_lot": ({"lot_id": "LOT-2026-0001"}, ["lot_id"]),
    "get_lot_documents": ({"lot_id": "LOT-2026-0001"}, ["lot_id"]),
    "check_document_validity": ({"lot_id": "LOT-2026-0006", "within_days": 30}, ["lot_id", "within_days"]),
    "list_lots": ({"status": "ALL", "limit": 5}, ["status", "limit"]),
    "trace_document_dependency": ({"from_slot": "dds_statement", "to_slot": "legality_land"}, ["from_slot", "to_slot"]),
}


def classify(res) -> str:
    if res.is_error:
        return "SCHEMA_REJECT"
    data = res.data
    if isinstance(data, dict) and data.get("ok") is False:
        return "TOOL_ERROR"
    return "OK" if isinstance(data, dict) and data.get("ok") else "CRASH"


def cases(tool: str):
    valid, params = PAIRS[tool]
    yield "valid", dict(valid)
    yield "kosong", {}
    yield "argumen_ekstra", {**valid, "inject": "x"}
    for p in params:
        yield f"hilang:{p}", {k: v for k, v in valid.items() if k != p}
        for v in BAD_STRINGS + BAD_VALUES:
            yield f"{p}={repr(v)[:20]}", {**valid, p: v}


async def main() -> dict:
    report: dict = {"tools": {}, "latency_ms": {}}
    async with Client(stdio_transport()) as c:
        for tool in PAIRS:
            counts: Counter = Counter()
            for _, args in cases(tool):
                try:
                    counts[classify(await c.call_tool(tool, args, raise_on_error=False))] += 1
                except Exception:  # noqa: BLE001 - transport putus = CRASH
                    counts["CRASH"] += 1
            report["tools"][tool] = {"total": sum(counts.values()), **dict(counts)}
            valid_args = PAIRS[tool][0]
            lat = []
            for _ in range(30):
                t0 = time.perf_counter()
                await c.call_tool(tool, valid_args)
                lat.append((time.perf_counter() - t0) * 1000)
            report["latency_ms"][tool] = {"median": round(statistics.median(lat), 2),
                                          "p95": round(sorted(lat)[int(0.95 * len(lat)) - 1], 2)}
        after = await c.call_tool("validate_lot", {"lot_id": "LOT-2026-0001"})
        report["server_alive_after_fuzz"] = bool(after.data["ok"])
    report["total_cases"] = sum(t["total"] for t in report["tools"].values())
    report["total_crash"] = sum(t.get("CRASH", 0) for t in report["tools"].values())
    return report


if __name__ == "__main__":
    rep = asyncio.run(main())
    out = Path(ROOT) / "docs" / "mcp_fuzz.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
