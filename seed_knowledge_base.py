# seed_knowledge_base.py
# One-time setup script. Run manually before starting the app:
#   python seed_knowledge_base.py

from datasets import load_dataset

import shared.config as config
from rag.embedder import Embedder
from rag.vector_store import VectorStore


def seed():
    print("Loading HumanEval dataset...")
    dataset = load_dataset("openai/openai_humaneval", split="test")

    print("Setting up embedder and vector store...")
    embedder = Embedder()
    vector_store = VectorStore(
        embedder=embedder,
        persist_dir=config.CHROMA_PERSIST_DIR,
        collection_name=config.CHROMA_COLLECTION_NAME,
    )

    print(f"Seeding {len(dataset)} problems into Chroma...")
    for row in dataset:
        text = f"{row['prompt']}\n{row['canonical_solution']}"
        metadata = {
            "source": "humaneval",
            "task_id": row["task_id"],
            "entry_point": row["entry_point"],
        }
        vector_store.add(text=text, metadata=metadata)

    print("Done. Knowledge base seeded.")


if __name__ == "__main__":
    seed()
