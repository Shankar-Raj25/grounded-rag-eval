import json
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNKS_FILE = Path("chunks.json")


class GroundedRAG:
    def __init__(self, chunks_path: Path = CHUNKS_FILE, min_score: float = 0.12):
        self.min_score = min_score
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        texts = [c["text"] for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(texts) if texts else None

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.chunks or self.matrix is None or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0:
                chunk = dict(self.chunks[idx])
                chunk["score"] = round(score, 4)
                results.append(chunk)
        return results

    def answer(self, query: str, top_k: int = 3) -> dict:
        retrieved = self.retrieve(query, top_k=top_k)
        if not retrieved or retrieved[0]["score"] < self.min_score:
            return {
                "query": query,
                "answered": False,
                "answer": "Not enough evidence in the provided documents to answer this reliably.",
                "top_score": retrieved[0]["score"] if retrieved else 0.0,
                "citations": [],
            }

        # Pick the most relevant sentences from top retrieved chunks
        candidate_sentences = []
        for chunk in retrieved:
            for sent in re.split(r"(?<=[.!?])\s+", chunk["text"]):
                sent = sent.strip()
                if len(sent) > 15:
                    candidate_sentences.append((sent, chunk["chunk_id"]))

        if candidate_sentences:
            sent_texts = [s[0] for s in candidate_sentences]
            s_vecs = self.vectorizer.transform(sent_texts)
            q_vec = self.vectorizer.transform([query])
            s_scores = cosine_similarity(q_vec, s_vecs).flatten()
            best_idx = s_scores.argsort()[::-1][:2]
            picked = [
                f"{candidate_sentences[i][0]} [{candidate_sentences[i][1]}]"
                for i in best_idx
                if s_scores[i] > 0
            ]
            final_answer = " ".join(picked) if picked else retrieved[0]["text"]
        else:
            final_answer = retrieved[0]["text"]

        citations = [
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "page": c["page"],
                "score": c["score"],
                "snippet": c["text"][:160] + ("..." if len(c["text"]) > 160 else ""),
            }
            for c in retrieved
        ]

        return {
            "query": query,
            "answered": True,
            "answer": final_answer,
            "top_score": retrieved[0]["score"],
            "citations": citations,
        }


if __name__ == "__main__":
    rag = GroundedRAG()
    for q in [
        "What is the Convoy Effect in FCFS?",
        "What is BCNF in DBMS?",
        "Who won the 2026 FIFA World Cup?",
    ]:
        res = rag.answer(q)
        print(f"\nQ: {q}")
        print(f"Answered: {res['answered']} | Top Score: {res['top_score']}")
        print(f"Answer: {res['answer']}")