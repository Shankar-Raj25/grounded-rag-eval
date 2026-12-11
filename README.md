# Grounded RAG Assistant with Evaluation Harness

A local, citation-grounded Document Q&A system built for technical notes and PDFs (e.g., GATE CSE), featuring hallucination-safe refusal and an automated evaluation harness.

## Key Features
- **Document Ingestion (`ingest.py`):** Parses `.pdf`, `.txt`, and `.md` files into overlapping indexed chunks (`chunks.json`).
- **Grounded RAG Engine (`rag_engine.py`):** Uses TF-IDF (1–2 n-grams) + cosine similarity to retrieve top-K evidence, extract grounded sentences with `[chunk_id]` citations, and refuse out-of-domain queries below the confidence threshold.
- **Evaluation Harness (`eval.py`):** Benchmarks Retrieval Hit-Rate@3, Keyword Groundedness, Citation Presence Rate, Refusal Accuracy, and Latency (`eval_report.json`).
- **Interactive Dashboard (`app.py`):** Streamlit UI for uploading custom PDFs, inspecting retrieved evidence tables, and running live evaluations.

## Evaluation Results (8 Benchmark Cases)
| Metric | Score |
|---|---|
| Retrieval Hit-Rate@3 | 100.00% |
| Keyword Groundedness | 83.33% |
| Citation Presence Rate | 100.00% |
| Refusal Accuracy | 100.00% |
| Average Latency | 1.13 ms |

## Quickstart
```bash
pip install -r requirements.txt
python ingest.py
python eval.py
python -m pytest -v
python -m streamlit run app.py