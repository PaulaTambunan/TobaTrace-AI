import json

import pytest

from src.rag import MAX_K, Retriever
from src.offline import OFFLINE_THRESHOLD, LexicalEmbedder



def test_relevant_query_returns_target_document(retriever):
    res = retriever.search("cara melacak asal kebun dari karung kopi", k=3)
    assert res.answerable
    assert res.passages[0].source == "SOP-02_ketertelusuran_lot.txt"
    assert all(p.score >= OFFLINE_THRESHOLD for p in res.passages)


def test_out_of_domain_queries_are_rejected(retriever):
    queries = json.load(open("data/queries.json", encoding="utf-8"))
    for q in (q for q in queries if q["type"] == "out_of_domain"):
        res = retriever.search(q["query"])
        assert not res.answerable, q["query"]
        d = res.to_dict()
        assert d["status"] == "NO_RELEVANT_DOCUMENT" and d["passages"] == []
        assert "instruction" in d  # LLM diberi tahu agar tidak menjawab sendiri


def test_chunk_id_is_verifiable_citation(retriever, kb_dir):
    import chromadb
    ids = set(chromadb.PersistentClient(path=str(kb_dir)).get_collection("enterprise_kb").get()["ids"])
    p = retriever.search("prosedur menjemur biji kopi sebelum disimpan di gudang").passages[0]
    assert p.chunk_id in ids and p.citation() == f"[{p.chunk_id}]"
    assert p.doc_id in p.chunk_id


def test_threshold_zero_returns_k_results(kb_dir):
    r = Retriever(kb_dir, threshold=0.0, embed_fn=LexicalEmbedder())
    assert len(r.search("dokumen ekspor", k=3).passages) == 3


def test_doc_type_filter(retriever):
    res = retriever.search("dokumen ekspor", k=5, doc_type="regulasi")
    assert all(p.doc_type == "regulasi" for p in res.passages)


@pytest.mark.parametrize("query,k", [("", 3), ("   ", 3), ("dokumen", 0), ("dokumen", MAX_K + 1)])
def test_invalid_inputs_raise(retriever, query, k):
    with pytest.raises(ValueError):
        retriever.search(query, k=k)


def test_invalid_threshold():
    with pytest.raises(ValueError):
        Retriever("x", threshold=1.5)


def test_missing_collection_gives_helpful_error(tmp_path):
    r = Retriever(tmp_path / "kosong", embed_fn=LexicalEmbedder())
    with pytest.raises(RuntimeError, match="ingest"):
        r.search("apa saja")
