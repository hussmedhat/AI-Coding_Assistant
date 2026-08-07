# rag/file_loader.py

from langchain_core.documents import Document


class SourceFileLoader:
    def load(self, uploaded_file) -> Document:
        raw_bytes = uploaded_file.read()
        text = raw_bytes.decode("utf-8")

        return Document(
            page_content=text,
            metadata={"filename": uploaded_file.name, "source": "user_upload"},
        )
