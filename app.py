# app.py

import time
import streamlit as st

import config
from llm.llm_client import LLMClient
from rag.embedder import Embedder
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.relevance_checker import RelevanceChecker
from rag.chunker import CodeChunker
from rag.knowledge_writer import KnowledgeWriter
from rag.file_loader import SourceFileLoader
from classification.classifier import IntentClassifier
from explanation.explainer import CodeExplainer
from generation.generator import CodeGenerator
from execution.code_runner import CodeRunner
from memory.conversation_memory import ConversationMemory
from orchestrator import Orchestrator


st.set_page_config(
    page_title="Cellula AI Coding Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .stApp { background-color: #0e1117; color: #c9d1d9; }
    .terminal-success {
        background-color: #1e1e1e; color: #4af626; padding: 12px;
        border-radius: 8px; font-family: 'Courier New', monospace;
        white-space: pre-wrap; font-size: 0.85rem;
    }
    .terminal-error {
        background-color: #1e1e1e; color: #ff6b6b; padding: 12px;
        border-radius: 8px; font-family: 'Courier New', monospace;
        white-space: pre-wrap; font-size: 0.85rem;
    }
    header { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)


# ============================================================
# Cached resource construction — built once, reused forever.
# ============================================================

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


@st.cache_resource(show_spinner="Assembling the assistant pipeline...")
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


orchestrator = get_orchestrator()

if "file_loader" not in st.session_state:
    st.session_state.file_loader = SourceFileLoader()
if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# Display helpers
# ============================================================

def stream_text(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.015)


def sanitize_markdown(text: str) -> str:
    segments = text.split("```")
    for i in range(0, len(segments), 2):
        lines = segments[i].split("\n")
        fixed_lines = []
        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith("#"):
                leading_ws = line[: len(line) - len(stripped)]
                fixed_lines.append(leading_ws + "\\" + stripped)
            else:
                fixed_lines.append(line)
        segments[i] = "\n".join(fixed_lines)
    return "```".join(segments)


def render_response(data: dict, stream: bool = False, key_prefix: str = "0"):
    response_type = data.get("type")

    if response_type == "explanation":
        if data.get("code"):
            label = f"📄 {data.get('filename')}" if data.get("filename") else "📄 Submitted code"
            with st.expander(label, expanded=True):
                st.code(data["code"], language="python")

        if stream:
            st.write_stream(stream_text(sanitize_markdown(data["text"])))
        else:
            st.markdown(sanitize_markdown(data["text"]))

    elif response_type == "generation":
        explanation = sanitize_markdown(data.get("explanation", ""))
        if stream and explanation:
            st.write_stream(stream_text(explanation))
        else:
            st.markdown(explanation)

        st.code(data["code"], language="python")

        st.download_button(
            "⬇️ Download code",
            data=data["code"],
            file_name="generated_code.py",
            mime="text/plain",
            key=f"dl_{key_prefix}",
        )

        if data.get("sources"):
            with st.expander(f"📚 Reference sources considered ({len(data['sources'])})"):
                for src in data["sources"]:
                    st.caption(f"• {src}")

        execution = data.get("execution")
        if execution:
            status_icon = "🟢 Success" if execution.success else "🔴 Failed"
            with st.expander(f"Terminal Output — {status_icon}", expanded=not execution.success):
                if execution.stdout:
                    st.markdown(f"<div class='terminal-success'>{execution.stdout}</div>", unsafe_allow_html=True)
                if execution.stderr:
                    st.markdown(f"<div class='terminal-error'>{execution.stderr}</div>", unsafe_allow_html=True)

    elif response_type == "generation_failed":
        st.warning(data["text"])

    elif response_type in ("needs_feedback", "feedback_ack"):
        st.info(data["text"])

    elif response_type == "error":
        st.error(data["text"])


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.title("⚙️ System Status")

    memory = orchestrator.memory
    memory_len = len(memory.history)
    st.progress(
        min(memory_len / memory.max_turns, 1.0),
        text=f"Context Window: {memory_len}/{memory.max_turns} turns",
    )

    st.markdown("### Preferences")
    st.caption("Language: Python")
    framework = st.selectbox("Framework", ["Standard Library", "Streamlit", "FastAPI", "Pandas"])
    memory.update_preference("framework", framework)

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        memory.clear()
        st.session_state.messages = []
        orchestrator.pending_feedback_query = None
        st.rerun()

    st.divider()
    st.caption("Powered by OpenRouter (free tier) · Chroma · LangChain")


# ============================================================
# Main chat interface
# ============================================================

st.title("🤖 Intelligent AI Coding Assistant")
st.markdown("Ask me to write Python code, explain a script, or attach a file to work with it directly.")

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(sanitize_markdown(msg["content"]))
            if msg.get("filename"):
                st.caption(f"📎 {msg['filename']}")
        else:
            render_response(msg["data"], stream=False, key_prefix=f"hist_{idx}")


input_col, popover_col = st.columns([20, 1])
with popover_col:
    with st.popover("📎", use_container_width=True, help="Paste code here"):
        st.caption("Use this for pasted code instead of the chat box — it preserves formatting correctly.")
        pasted_code = st.text_area(
            "Code",
            height=160,
            key="pasted_code_input",
            label_visibility="collapsed",
            placeholder="Paste your code here...",
        )

with input_col:
    prompt = st.chat_input(
        "E.g., Write a function to calculate Fibonacci numbers, or explain the code you pasted via 📎...",
        accept_file=True,
        file_type=["py", "txt"],
    )

if prompt and (prompt.text or prompt["files"] or pasted_code.strip()):
    user_text = prompt.text or ""
    uploaded_code = ""
    filename = None

    if prompt["files"]:
        uploaded_file = prompt["files"][0]
        doc = st.session_state.file_loader.load(uploaded_file)
        uploaded_code = doc.page_content
        filename = doc.metadata["filename"]
        if not user_text:
            user_text = f"Explain this code from {filename}."
    elif pasted_code.strip():
        uploaded_code = pasted_code
        filename = "Pasted code"
        if not user_text:
            user_text = "Explain this code."

    with st.chat_message("user"):
        st.markdown(sanitize_markdown(user_text))
        if filename:
            st.caption(f"📎 {filename}")
    st.session_state.messages.append({"role": "user", "content": user_text, "filename": filename})

    with st.chat_message("assistant"):
        with st.spinner("Analyzing request and synthesizing response..."):
            try:
                response_data = orchestrator.process_query(user_query=user_text, code=uploaded_code)
                if response_data.get("type") == "explanation" and uploaded_code:
                    response_data["code"] = uploaded_code
                    response_data["filename"] = filename
            except Exception as e:
                error_text = str(e)
                if "429" in error_text or "rate limit" in error_text.lower():
                    response_data = {
                        "type": "error",
                        "text": (
                            "⚠️ The free AI model's daily request limit has been reached. "
                            "This resets daily — check OpenRouter's dashboard for the exact time, "
                            "or add credits to your OpenRouter account for a higher limit."
                        ),
                    }
                else:
                    response_data = {"type": "error", "text": f"Something went wrong: {error_text}"}

        render_response(response_data, stream=True)

    st.session_state.messages.append({"role": "assistant", "data": response_data})

    if "pasted_code_input" in st.session_state:
        del st.session_state["pasted_code_input"]
    st.rerun()