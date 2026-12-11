from pathlib import Path
import pandas as pd
import streamlit as st
from ingest import DOCS_DIR, ingest_documents
from rag_engine import GroundedRAG
from eval import run_evaluation

st.set_page_config(page_title="Grounded RAG Assistant", layout="wide")
st.title("Grounded RAG Assistant & Evaluation Harness")
st.caption("Answers strictly from your uploaded notes with chunk citations and refusal safety.")

with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload GATE / CS Notes (.pdf, .txt, .md)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Save & Re-index Notes"):
        DOCS_DIR.mkdir(exist_ok=True)
        for f in uploaded_files:
            (DOCS_DIR / f.name).write_bytes(f.getbuffer())
        chunks = ingest_documents()
        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} new file(s)!")

tab_ask, tab_eval = st.tabs(["Ask Notes (RAG)", "Evaluation Harness"])

with tab_ask:
    query = st.text_input(
        "Ask a question from your notes:",
        placeholder="e.g., What is the Convoy Effect in FCFS?",
    )
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=5, value=3)

    if st.button("Get Grounded Answer") and query.strip():
        rag = GroundedRAG()
        res = rag.answer(query, top_k=top_k)

        if res["answered"]:
            st.success(f"Grounded Answer (Top Similarity: {res['top_score']})")
            st.write(res["answer"])
            st.subheader("Retrieved Evidence & Citations")
            st.dataframe(pd.DataFrame(res["citations"]), width="stretch")
        else:
            st.warning(f"Refused Safely (Top Similarity: {res['top_score']})")
            st.write(res["answer"])

with tab_eval:
    st.write("Run the benchmark suite across answerable and out-of-domain queries.")
    if st.button("Run Evaluation Suite"):
        report = run_evaluation()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieval Hit-Rate@3", f"{report['retrieval_hit_rate_at_3']:.0%}")
        c2.metric("Keyword Groundedness", f"{report['keyword_groundedness_rate']:.0%}")
        c3.metric("Citation Rate", f"{report['citation_presence_rate']:.0%}")
        c4.metric("Refusal Accuracy", f"{report['refusal_accuracy']:.0%}")
        st.caption(f"Average Latency: {report['avg_latency_ms']} ms across {report['total_cases']} cases")
        st.dataframe(pd.DataFrame(report["details"]), width="stretch")