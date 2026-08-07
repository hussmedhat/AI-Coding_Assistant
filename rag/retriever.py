# rag/retriever.py

from rag.vector_store import VectorStore
from core.models import RetrievedDoc


class Retriever:
    def __init__(self, vector_store: VectorStore, top_k: int = 3):
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[RetrievedDoc]:
        return self.vector_store.query(query_text=query, top_k=self.top_k)
