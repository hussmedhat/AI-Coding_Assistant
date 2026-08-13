# config.py

import os
from dotenv import load_dotenv

load_dotenv()

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8500

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_MODEL = "openrouter/free"

CHROMA_PERSIST_DIR = "./chroma_db"
CHROMA_COLLECTION_NAME = "coding_knowledge"

TOP_K_RESULTS = 3
MAX_MEMORY_TURNS = 5
EXECUTION_TIMEOUT_SECONDS = 10
