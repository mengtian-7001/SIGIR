from __future__ import annotations

from dataclasses import dataclass

import bm25s

from src.datasets import Document


@dataclass
class RetrievedDoc:
    doc_id: str
    title: str
    text: str
    score: float
    rank: int


class LocalBM25Retriever:
    """Fast CPU BM25 retriever powered by bm25s with exact score exposure."""

    def __init__(self, corpus: list[Document]) -> None:
        self.corpus = corpus
        corpus_texts = [f"{doc.title}. {doc.text}" for doc in corpus]
        corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", show_progress=False)
        self.retriever = bm25s.BM25()
        self.retriever.index(corpus_tokens, show_progress=False)
        self._query_cache: dict[tuple[str, int], list[RetrievedDoc]] = {}

    def search(self, query: str, top_k: int = 5) -> list[RetrievedDoc]:
        q_clean = query.strip()
        cache_key = (q_clean, top_k)
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]

        k = min(top_k, len(self.corpus))
        if not q_clean or k <= 0:
            return []

        q_tokens = bm25s.tokenize([q_clean], stopwords="en", show_progress=False)
        indices, scores = self.retriever.retrieve(q_tokens, k=k, show_progress=False)

        results: list[RetrievedDoc] = []
        for rank, (idx, sc) in enumerate(zip(indices[0], scores[0]), start=1):
            doc = self.corpus[int(idx)]
            results.append(
                RetrievedDoc(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=doc.text,
                    score=float(sc),
                    rank=rank,
                )
            )
        self._query_cache[cache_key] = results
        return results
