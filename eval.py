import json
import time
from pathlib import Path
from rag_engine import GroundedRAG

EVAL_CASES = [
    {
        "query": "What is the Convoy Effect in FCFS?",
        "should_answer": True,
        "expected_source": "os_scheduling.txt",
        "expected_keywords": ["convoy effect", "cpu-bound"],
    },
    {
        "query": "Which algorithm is optimal for minimizing average waiting time?",
        "should_answer": True,
        "expected_source": "os_scheduling.txt",
        "expected_keywords": ["shortest job first", "sjf"],
    },
    {
        "query": "What are the four Coffman conditions for deadlock?",
        "should_answer": True,
        "expected_source": "os_scheduling.txt",
        "expected_keywords": ["mutual exclusion", "circular wait"],
    },
    {
        "query": "What does 2NF eliminate in database normalization?",
        "should_answer": True,
        "expected_source": "dbms_normalization.txt",
        "expected_keywords": ["partial dependency", "1nf"],
    },
    {
        "query": "What is the difference between 3NF and BCNF?",
        "should_answer": True,
        "expected_source": "dbms_normalization.txt",
        "expected_keywords": ["bcnf", "superkey"],
    },
    {
        "query": "What does Atomicity mean in ACID properties?",
        "should_answer": True,
        "expected_source": "dbms_normalization.txt",
        "expected_keywords": ["atomicity", "all-or-nothing"],
    },
    {
        "query": "Who won the 2026 FIFA World Cup?",
        "should_answer": False,
        "expected_source": None,
        "expected_keywords": [],
    },
    {
        "query": "What is the current stock price of Tata Motors?",
        "should_answer": False,
        "expected_source": None,
        "expected_keywords": [],
    },
]


def run_evaluation() -> dict:
    rag = GroundedRAG()
    answerable_cases = [c for c in EVAL_CASES if c["should_answer"]]
    unanswerable_cases = [c for c in EVAL_CASES if not c["should_answer"]]

    retrieval_hits = 0
    keyword_hits = 0
    citation_hits = 0
    refusal_hits = 0
    latencies_ms = []
    details = []

    for case in EVAL_CASES:
        t0 = time.perf_counter()
        res = rag.answer(case["query"], top_k=3)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies_ms.append(elapsed_ms)

        if case["should_answer"]:
            sources = [c["source"] for c in res["citations"]]
            hit = case["expected_source"] in sources
            if hit:
                retrieval_hits += 1

            ans_lower = res["answer"].lower()
            kw_ok = all(kw in ans_lower for kw in case["expected_keywords"])
            if kw_ok:
                keyword_hits += 1

            cit_ok = res["answered"] and len(res["citations"]) > 0 and "[" in res["answer"]
            if cit_ok:
                citation_hits += 1

            details.append(
                {
                    "query": case["query"],
                    "type": "answerable",
                    "retrieval_hit": hit,
                    "keyword_match": kw_ok,
                    "has_citation": cit_ok,
                    "latency_ms": elapsed_ms,
                }
            )
        else:
            refused = not res["answered"]
            if refused:
                refusal_hits += 1
            details.append(
                {
                    "query": case["query"],
                    "type": "unanswerable",
                    "refused_correctly": refused,
                    "latency_ms": elapsed_ms,
                }
            )

    summary = {
        "total_cases": len(EVAL_CASES),
        "retrieval_hit_rate_at_3": round(retrieval_hits / len(answerable_cases), 4),
        "keyword_groundedness_rate": round(keyword_hits / len(answerable_cases), 4),
        "citation_presence_rate": round(citation_hits / len(answerable_cases), 4),
        "refusal_accuracy": round(refusal_hits / len(unanswerable_cases), 4),
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        "details": details,
    }

    Path("eval_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_evaluation()
    print("=== RAG Evaluation Report ===")
    print(f"Total Cases              : {report['total_cases']}")
    print(f"Retrieval Hit-Rate@3     : {report['retrieval_hit_rate_at_3']:.2%}")
    print(f"Keyword Groundedness     : {report['keyword_groundedness_rate']:.2%}")
    print(f"Citation Presence Rate   : {report['citation_presence_rate']:.2%}")
    print(f"Refusal Accuracy         : {report['refusal_accuracy']:.2%}")
    print(f"Average Latency (ms)     : {report['avg_latency_ms']} ms")