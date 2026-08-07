# rag/vector_store.py

from langchain_chroma import Chroma
from rag.embedder import Embedder
from core.models import RetrievedDoc


class VectorStore:
    def __init__(self, embedder: Embedder, persist_dir: str, collection_name: str):
        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=embedder.model,
            persist_directory=persist_dir,
        )

    def add(self, text: str, metadata: dict) -> None:
        self.store.add_texts(texts=[text], metadatas=[metadata])

    def query(self, query_text: str, top_k: int = 3) -> list[RetrievedDoc]:
        results = self.store.similarity_search_with_score(query_text, k=top_k)
        return [
            RetrievedDoc(content=doc.page_content, metadata=doc.metadata, score=score)
            for doc, score in results
        ]
