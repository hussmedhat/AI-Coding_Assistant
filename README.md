<div align="center">

# 🤖 Intelligent AI Coding Assistant

**An intent-aware coding copilot that knows the difference between "explain this" and "build me this" — and gets smarter every time you correct it.**

Built as part of the Cellula Technologies NLP Internship

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Chroma](https://img.shields.io/badge/VectorDB-Chroma-6E56CF)](https://www.trychroma.com/)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-1C3C3C)](https://www.langchain.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](#license)

</div>

---

## 💡 What is this?

Most "AI coding assistants" run every request through the same pipeline. This one doesn't.

Every message is first classified by intent — **explain existing code** or **generate new code** — and routed down a completely different pipeline depending on the answer. Explanations go straight to the LLM. Generation requests get retrieved context from a vector knowledge base, a relevance sanity-check, and — if the model draws a blank — a chance to *learn the right answer directly from you* for next time.

```
                              ┌─────────────────────┐
                              │      User Query      │
                              └──────────┬───────────┘
                                         │
                              ┌──────────▼───────────┐
                              │   Intent Classifier    │
                              │   (LLM-based router)   │
                              └──────┬─────────┬───────┘
                    EXPLAIN_CODE     │         │     GENERATE_CODE
                         ┌───────────┘         └───────────┐
                         ▼                                 ▼
              ┌────────────────────┐            ┌─────────────────────────┐
              │   Direct LLM call   │           │   Retrieve from Chroma  │
              │   (no RAG, ever)    │           │      (top-k search)     │
              └──────────┬──────────┘           └────────────┬────────────┘
                         │                                   ▼
                         │                      ┌─────────────────────────┐
                         │                      │   Relevance Evaluator   │
                         │                      │        (LLM check)      │
                         │                      └──────┬─────────┬─────────┘
                         │                   relevant  │         │ not relevant
                         │                             ▼         ▼
                         │                    ┌──────────────┐  ┌────────────────────┐
                         │                    │  Generate +  │  │  Ask user to teach │
                         │                    │  Execute code│  │   it the solution  │
                         │                    └──────┬───────┘  └──────────┬─────────┘
                         │                           │                     │
                         │                           │                     ▼
                         │                           │         ┌─────────────────────────┐
                         │                           │         │  Embed & store in Chroma│
                         │                           │         │  (knowledge base grows) │
                         │                           │         └─────────────────────────┘
                         └──────────────┬────────────┘
                                        ▼
                              ┌──────────────────┐
                              │   Final Response │
                              └──────────────────┘
```

## ✨ Features

- 🧠 **LLM-based intent classification** — every query is routed, not just answered
- 📖 **Zero-RAG explanations** — asking "what does this do?" never touches the vector store; it's a direct, fast LLM call
- 🔍 **RAG-powered code generation** — retrieves relevant reference material from a Chroma vector database before writing anything
- ✅ **Relevance gatekeeping** — a second LLM pass checks whether retrieved context is actually useful before it's allowed to influence the answer, cutting down on hallucination
- 🎓 **Human-in-the-loop learning** — if nothing relevant is found, the assistant asks *you* for the right answer, then embeds and stores it for next time
- ▶️ **Sandboxed code execution** — generated Python runs in an isolated subprocess with output capture and timeout protection
- 🗂️ **Conversation memory** — tracks recent turns and preferences (language, framework) so follow-ups stay context-aware
- 📎 **Formatting-safe code input** — a dedicated multi-line paste box (not the chat box) so indentation and line breaks survive intact
- 💬 **Streamlit chat UI** — syntax-highlighted code blocks, streamed responses, download buttons, and expandable terminal output

## 🏗️ Tech Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| LLM orchestration | LangChain |
| LLM provider | OpenRouter |
| Vector database | Chroma |
| Embeddings | Sentence-Transformers |
| Code execution | Python `subprocess` (sandboxed, timeout-bound) |

## 📁 Project Structure

```
AI-Coding_Assistant/
├── app.py                      # Streamlit entrypoint & UI
├── orchestrator.py             # Routes queries through the right pipeline
├── config.py                   # Environment & settings
├── seed_knowledge_base.py      # One-time script to seed Chroma with reference data
│
├── core/
│   └── models.py                # Shared dataclasses (Intent, GeneratedCode, etc.)
│
├── classification/
│   └── classifier.py            # LLM-based intent router
│
├── explanation/
│   └── explainer.py             # No-RAG code explanation pipeline
│
├── generation/
│   └── generator.py             # RAG-informed code generation pipeline
│
├── rag/
│   ├── chunker.py                # Splits text into embeddable chunks
│   ├── embedder.py               # Wraps the embedding model
│   ├── vector_store.py           # Chroma read/write interface
│   ├── retriever.py              # Top-k similarity search
│   ├── relevance_checker.py      # LLM relevance gate
│   ├── knowledge_writer.py       # Human-feedback → Chroma ingestion
│   └── file_loader.py            # Parses uploaded source files
│
├── execution/
│   └── code_runner.py           # Sandboxed subprocess code execution
│
├── memory/
│   └── conversation_memory.py   # Rolling conversation + preference store
│
└── llm/
    └── llm_client.py            # LLM API wrapper with retry/backoff
```

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/AI-Coding_Assistant.git
cd AI-Coding_Assistant
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

### 2. Configure your environment

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_key_here
```

### 3. Seed the knowledge base *(one-time setup)*

```bash
python seed_knowledge_base.py
```

### 4. Run the app

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

## 🖱️ Usage

- **Ask a question** in the chat box to generate code, or ask the assistant to explain something.
- **Paste code** using the 📎 button next to the chat input — it preserves indentation, unlike pasting directly into the chat box.
- **Attach a file** (`.py` / `.txt`) directly via the chat input's file attach option.
- **Run generated code** from the response card and inspect stdout/stderr in the terminal output panel.
- If the assistant can't find relevant knowledge for a generation request, it'll ask you to provide the correct solution — do so, and it's permanently added to the knowledge base.

## ⚠️ A note on code execution

Generated code runs using the same Python interpreter and OS-level permissions as the app itself. This is fine for local, personal use, but if you deploy this anywhere multi-user or internet-facing, put real sandboxing in front of it (a restricted container, a disposable VM, or a dedicated code-execution service) before letting untrusted input reach `code_runner.py`.

## 🗺️ Roadmap

- [ ] Multi-language code generation & execution beyond Python
- [ ] Streamed token-level generation (currently streamed at display time only)
- [ ] Confidence-based relevance short-circuiting to cut LLM calls on obviously-relevant/irrelevant retrievals
- [ ] Containerized code execution sandbox

## 📄 License

MIT — do what you want with it, just don't blame me if the bubble sort breaks.

---

<div align="center">
<sub>Built with 🧠 and way too many <code>st.rerun()</code> calls.</sub>
</div>
