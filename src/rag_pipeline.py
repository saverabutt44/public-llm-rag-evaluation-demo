from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source_id: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    source_id: str
    text: str
    score: float


class SimpleChunker:
    def __init__(self, chunk_size_words: int = 80, overlap_words: int = 20) -> None:
        if chunk_size_words <= overlap_words:
            raise ValueError("chunk_size_words must be larger than overlap_words.")
        self.chunk_size_words = chunk_size_words
        self.overlap_words = overlap_words

    def split(self, source_id: str, text: str) -> list[DocumentChunk]:
        words = text.split()
        chunks: list[DocumentChunk] = []
        start = 0
        index = 0

        while start < len(words):
            end = start + self.chunk_size_words
            chunk_text = " ".join(words[start:end]).strip()
            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source_id}-{index}",
                        source_id=source_id,
                        text=chunk_text,
                    )
                )
            start += self.chunk_size_words - self.overlap_words
            index += 1

        return chunks


class TfidfRetriever:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunks: list[DocumentChunk] = []
        self.chunk_matrix = None

    def index(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty chunk list.")
        self.chunks = chunks
        self.chunk_matrix = self.vectorizer.fit_transform([chunk.text for chunk in chunks])

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if self.chunk_matrix is None:
            raise RuntimeError("Retriever is not indexed yet.")
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.chunk_matrix)[0]
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                source_id=self.chunks[idx].source_id,
                text=self.chunks[idx].text,
                score=float(scores[idx]),
            )
            for idx in ranked_indices
        ]


class RagPipeline:
    def __init__(self, chunker: SimpleChunker | None = None, retriever: TfidfRetriever | None = None) -> None:
        self.chunker = chunker or SimpleChunker()
        self.retriever = retriever or TfidfRetriever()

    def ingest_documents(self, documents: dict[str, str]) -> None:
        all_chunks: list[DocumentChunk] = []
        for source_id, text in documents.items():
            all_chunks.extend(self.chunker.split(source_id=source_id, text=text))
        self.retriever.index(all_chunks)

    def retrieve(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        return self.retriever.search(question, top_k=top_k)

    def build_prompt(self, question: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        context = "\n\n---\n\n".join(chunk.text for chunk in retrieved_chunks)
        return (
            "You are a careful technical support assistant. "
            "Answer the question using only the provided context. "
            "If the context is not enough, say so clearly.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            "Answer:"
        )

    def answer_with_context_excerpt(self, question: str, top_k: int = 3) -> dict[str, object]:
        retrieved = self.retrieve(question, top_k=top_k)
        prompt = self.build_prompt(question, retrieved)
        answer = retrieved[0].text if retrieved else "I do not have enough context to answer."
        return {
            "question": question,
            "retrieved": retrieved,
            "prompt": prompt,
            "prediction": answer,
        }


def load_text_documents(directory: str | Path) -> dict[str, str]:
    docs: dict[str, str] = {}
    for path in sorted(Path(directory).glob("*.txt")):
        docs[path.stem] = path.read_text(encoding="utf-8")
    if not docs:
        raise FileNotFoundError(f"No .txt documents found in {Path(directory).resolve()}")
    return docs

