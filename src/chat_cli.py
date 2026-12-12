"""CLI percakapan TobaTrace AI (Milestone 4): Gemini + RAG ChromaDB + alat MCP via stdio.

Prasyarat: GEMINI_API_KEY (lihat .env.example) dan indeks (`python src/ingest.py`).
Jalankan : uv run python -m src.chat_cli [--trace]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from .agent_core import CompositeToolbox, MCPToolbox, ReActAgent, rag_toolbox
from .llm_clients import GeminiLLM
from .rag import Retriever

ROOT = Path(__file__).resolve().parent.parent


async def chat(show_trace: bool) -> None:
    llm = GeminiLLM()
    retriever = Retriever(ROOT / "data/chroma_db")
    transport = StdioTransport(command=sys.executable, args=["-m", "src.mcp_server"], cwd=str(ROOT))
    async with Client(transport) as client:
        agent = ReActAgent(llm, CompositeToolbox(rag_toolbox(retriever), await MCPToolbox(client).load()))
        history: list = []
        print("TobaTrace AI siap. Ketik 'keluar' untuk berhenti.")
        while True:
            try:
                q = input("\nAnda> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"keluar", "exit", "quit"}:
                break
            if not q:
                continue
            res = await agent.run(q, history)
            history = res.messages
            if show_trace:
                print("\n--- jejak penalaran ---\n" + res.to_markdown() + "\n-----------------------")
            print("\nTobaTrace> " + res.answer)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", action="store_true", help="tampilkan jejak Thought-Action-Observation")
    asyncio.run(chat(ap.parse_args().trace))


if __name__ == "__main__":
    main()
