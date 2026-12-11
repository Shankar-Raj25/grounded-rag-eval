import json
from pathlib import Path
from pypdf import PdfReader

DOCS_DIR = Path("docs")
CHUNKS_FILE = Path("chunks.json")


def create_sample_docs():
    DOCS_DIR.mkdir(exist_ok=True)
    if any(DOCS_DIR.iterdir()):
        return

    (DOCS_DIR / "os_scheduling.txt").write_text(
        """CPU Scheduling Algorithms in Operating Systems:
First-Come, First-Served (FCFS) is non-preemptive and executes processes in the order they arrive. It suffers from the Convoy Effect when a long CPU-bound process holds the CPU ahead of short I/O-bound processes.
Shortest Job First (SJF) selects the process with the smallest burst time. SJF is provably optimal for minimizing average waiting time, but it can cause starvation for long processes.
Round Robin (RR) is a preemptive algorithm designed for time-sharing systems. Each process gets a fixed time quantum q. If q is too large, RR behaves like FCFS; if q is too small, context switch overhead increases.
Deadlock occurs when four Coffman conditions hold simultaneously: Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait.""",
        encoding="utf-8",
    )

    (DOCS_DIR / "dbms_normalization.txt").write_text(
        """Database Normalization and ACID Properties:
First Normal Form (1NF) requires that every attribute contains only atomic (indivisible) values with no repeating groups.
Second Normal Form (2NF) must be in 1NF and have no partial dependency, meaning no non-prime attribute depends on a proper subset of any candidate key.
Third Normal Form (3NF) eliminates transitive dependencies: for every functional dependency X -> Y, either X is a superkey or Y is a prime attribute.
Boyce-Codd Normal Form (BCNF) is stricter than 3NF: for every non-trivial functional dependency X -> Y, X must be a superkey.
ACID properties ensure reliable transactions: Atomicity (all-or-nothing), Consistency (preserves DB invariants), Isolation (concurrent execution matches serializability), and Durability (committed changes survive crashes).""",
        encoding="utf-8",
    )


def chunk_text(text: str, chunk_size: int = 320, overlap: int = 60) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def ingest_documents() -> list[dict]:
    create_sample_docs()
    all_chunks = []

    for path in sorted(DOCS_DIR.iterdir()):
        if path.suffix.lower() in {".txt", ".md"}:
            pages = [(1, path.read_text(encoding="utf-8", errors="ignore"))]
        elif path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        else:
            continue

        for page_num, page_text in pages:
            for idx, chunk in enumerate(chunk_text(page_text)):
                all_chunks.append(
                    {
                        "chunk_id": f"{path.name}#p{page_num}-c{idx}",
                        "source": path.name,
                        "page": page_num,
                        "text": chunk,
                    }
                )

    CHUNKS_FILE.write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")
    return all_chunks


if __name__ == "__main__":
    chunks = ingest_documents()
    print(f"Loaded {len(chunks)} chunks into {CHUNKS_FILE}")