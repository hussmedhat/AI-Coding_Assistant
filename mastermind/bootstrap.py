import streamlit as st

from shared import config
from llm.llm_client import LLMClient
from rag.embedder import Embedder
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.relevance_checker import RelevanceChecker
from rag.chunker import CodeChunker
from rag.knowledge_writer import KnowledgeWriter
from classification.classifier import IntentClassifier
from explanation.explainer import CodeExplainer
from generation.generator import CodeGenerator
from execution.code_runner import CodeRunner
from memory.conversation_memory import ConversationMemory
from mastermind.orchestrator import Orchestrator


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource(show_spinner="Connecting to knowledge base...")
def get_vector_store(_embedder: Embedder) -> VectorStore:
    return VectorStore(
        embedder=_embedder,
        persist_dir=config.CHROMA_PERSIST_DIR,
        collection_name=config.CHROMA_COLLECTION_NAME,
    )


@st.cache_resource(show_spinner="Connecting to language model...")
def get_llm_client() -> LLMClient:
    api_key = config.OPENROUTER_API_KEY
    if not api_key:
        st.error("Missing OPENROUTER_API_KEY. Add it to your .env file.")
        st.stop()
    return LLMClient(api_key=api_key, model=config.LLM_MODEL)


@st.cache_resource(show_spinner="Assembling the coding assistant pipeline...")
def get_orchestrator() -> Orchestrator:
    llm_client = get_llm_client()
    embedder = get_embedder()
    vector_store = get_vector_store(embedder)

    retriever = Retriever(vector_store=vector_store, top_k=config.TOP_K_RESULTS)
    chunker = CodeChunker()
    relevance_checker = RelevanceChecker(llm_client=llm_client)
    knowledge_writer = KnowledgeWriter(vector_store=vector_store, chunker=chunker)

    classifier = IntentClassifier(llm_client=llm_client)
    explainer = CodeExplainer(llm_client=llm_client)
    generator = CodeGenerator(llm_client=llm_client)
    code_runner = CodeRunner(timeout_seconds=config.EXECUTION_TIMEOUT_SECONDS)
    memory = ConversationMemory(max_turns=config.MAX_MEMORY_TURNS)

    return Orchestrator(
        classifier=classifier,
        explainer=explainer,
        generator=generator,
        retriever=retriever,
        relevance_checker=relevance_checker,
        knowledge_writer=knowledge_writer,
        code_runner=code_runner,
        memory=memory,
    )