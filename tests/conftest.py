"""Fixture bersama untuk tes Milestone 4 (tanpa jaringan: embedder leksikal + ChromaDB sementara)."""
import pytest

from src.offline import OFFLINE_THRESHOLD, LexicalEmbedder
from src.rag import Retriever, index_with_embedder


@pytest.fixture(scope="session")
def kb_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    index_with_embedder(LexicalEmbedder(), db_path=path)
    return path


@pytest.fixture()
def retriever(kb_dir):
    return Retriever(kb_dir, threshold=OFFLINE_THRESHOLD, embed_fn=LexicalEmbedder())
