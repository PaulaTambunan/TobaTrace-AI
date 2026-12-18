from src.grounding import (REFUSAL_TEMPLATE, Evidence, check_grounding, corrective_message,
                           extract_citations, format_sources, looks_like_refusal,
                           strip_invalid_citations)

CHUNK = {"chunk_id": "SOP-07_kebun_deforestasi-001", "doc_title": "SOP-07 Penanganan Kebun",
         "doc_type": "SOP", "source": "SOP-07_kebun_deforestasi.txt", "score": 0.71}


def _ev(hit=True):
    ev = Evidence()
    ev.record("search_knowledge_base", True,
              {"status": "OK", "passages": [CHUNK]} if hit else {"status": "NO_RELEVANT_DOCUMENT"})
    return ev


def test_extract_citations_variants():
    t = "A [SOP-07_kebun_deforestasi-001]. B [RINGKASAN_EUDR-000, tool:validate_lot]. Lot [LOT-2026-0001]."
    assert extract_citations(t) == ["SOP-07_kebun_deforestasi-001", "RINGKASAN_EUDR-000", "tool:validate_lot"]


def test_valid_cited_answer_passes():
    rep = check_grounding("Lot ditahan [SOP-07_kebun_deforestasi-001].", _ev())
    assert rep.ok and rep.cited_chunks == ["SOP-07_kebun_deforestasi-001"]


def test_fabricated_citation_detected():
    rep = check_grounding("Fakta [SOP-99_karangan-000].", _ev())
    assert "FABRICATED_CITATION" in rep.problems and rep.invalid_citations == ["SOP-99_karangan-000"]


def test_missing_citation_detected():
    rep = check_grounding("Lot ditahan di gudang karantina.", _ev())
    assert rep.problems == ["MISSING_CITATION"]


def test_refusal_required_when_rag_found_nothing():
    rep = check_grounding("Resep rendang butuh santan dan cabai.", _ev(hit=False))
    assert "REFUSAL_REQUIRED" in rep.problems
    assert check_grounding(REFUSAL_TEMPLATE, _ev(hit=False)).ok


def test_refusal_with_citation_is_not_allowed():
    rep = check_grounding("Informasi tidak ditemukan [SOP-07_kebun_deforestasi-001].", _ev(hit=False))
    assert "REFUSAL_REQUIRED" in rep.problems


def test_tool_citation_requires_successful_tool():
    ev = Evidence()
    ev.record("validate_lot", True, {"ok": True})
    assert check_grounding("Status INCOMPLETE [tool:validate_lot].", ev).ok
    assert "FABRICATED_CITATION" in check_grounding("Status [tool:list_lots].", ev).problems
    ev2 = Evidence()
    ev2.record("validate_lot", False, {"ok": False})
    assert "FABRICATED_CITATION" in check_grounding("Status [tool:validate_lot].", ev2).problems


def test_no_evidence_long_answer_flagged_but_greeting_ok():
    assert check_grounding("Halo! Saya TobaTrace AI.", Evidence()).ok
    assert "NO_EVIDENCE" in check_grounding("kata " * 60, Evidence()).problems


def test_strip_and_sources_block():
    ev = _ev()
    rep = check_grounding("Benar [SOP-07_kebun_deforestasi-001]. Palsu [SOP-99_x-000].", ev)
    cleaned = strip_invalid_citations("Benar [SOP-07_kebun_deforestasi-001]. Palsu [SOP-99_x-000].", rep)
    assert "SOP-99" not in cleaned and "SOP-07_kebun_deforestasi-001" in cleaned
    block = format_sources(check_grounding(cleaned, ev), ev)
    assert "SOP-07 Penanganan Kebun" in block and "0.71" in block


def test_corrective_message_mentions_ids_and_refusal_markers():
    rep = check_grounding("Fakta [SOP-99_karangan-000].", _ev())
    assert "SOP-99_karangan-000" in corrective_message(rep)
    assert looks_like_refusal("Informasi tidak ditemukan di basis pengetahuan")
    assert looks_like_refusal("Pertanyaan tersebut berada di luar domain saya.")
    assert not looks_like_refusal("Lot ditahan di gudang")


def test_strip_mixed_bracket_keeps_valid_citation():
    ev = _ev()
    text = "Fakta [SOP-07_kebun_deforestasi-001, SOP-99_karangan-000]."
    rep = check_grounding(text, ev)
    cleaned = strip_invalid_citations(text, rep)
    assert "SOP-07_kebun_deforestasi-001" in cleaned
    assert "SOP-99_karangan-000" not in cleaned
    assert check_grounding(cleaned, ev).ok
