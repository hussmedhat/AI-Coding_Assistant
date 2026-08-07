import logging
from rag.vector_store import VectorStore
from rag.chunker import CodeChunker


class KnowledgeWriter:
    def __init__(self, vector_store: VectorStore, chunker: CodeChunker):
        self.vector_store = vector_store
        self.chunker = chunker

    def learn_from_feedback(self, user_solution: str, original_query: str) -> bool:
        try:
            metadata = {"source": "human_feedback", "original_query": original_query}
            chunks = self.chunker.chunk_text(text=user_solution, metadata=metadata)
            for chunk in chunks:
                self.vector_store.add(text=chunk.page_content, metadata=chunk.metadata)
            return True
        except Exception as e:
            logging.error(f"Failed to learn from feedback: {e}")
            return False