from ingest import chunk_text
from rag_engine import GroundedRAG
from eval import run_evaluation


def test_chunk_text_splits_long_text():
    sample = "Operating system scheduling and database normalization. " * 20
    chunks = chunk_text(sample, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_rag_answers_grounded_query_with_citation():
    rag = GroundedRAG()
    res = rag.answer("What is the Convoy Effect in FCFS?")
    assert res["answered"] is True
    assert len(res["citations"]) > 0
    assert "[" in res["answer"]


def test_rag_refuses_out_of_domain_query():
    rag = GroundedRAG()
    res = rag.answer("Who won the 2026 FIFA World Cup?")
    assert res["answered"] is False
    assert res["citations"] == []


def test_evaluation_harness_thresholds():
    report = run_evaluation()
    assert report["retrieval_hit_rate_at_3"] >= 0.8
    assert report["refusal_accuracy"] == 1.0
    assert report["citation_presence_rate"] == 1.0