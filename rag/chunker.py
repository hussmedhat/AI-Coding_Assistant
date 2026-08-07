# rag/chunker.py

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class CodeChunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk_text(self, text: str, metadata: dict = None) -> list[Document]:
        if metadata is None:
            metadata = {}
        doc = Document(page_content=text, metadata=metadata)
        return self.splitter.split_documents([doc])
