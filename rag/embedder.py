# rag/embedder.py

from langchain_huggingface import HuggingFaceEmbeddings


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = HuggingFaceEmbeddings(model_name=model_name)

    def embed(self, text: str) -> list[float]:
        return self.model.embed_query(text)
