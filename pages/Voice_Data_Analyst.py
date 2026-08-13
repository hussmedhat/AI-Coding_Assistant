# pages/Voice_Data_Analyst.py

import io
import json
import time

import pandas as pd
import requests
import streamlit as st
from streamlit_mic_recorder import mic_recorder

from backend_launcher import BACKEND_URL, ensure_backend_running


st.set_page_config(
    page_title="Voice Data Analyst",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .stApp { background-color: #0e1117; color: #c9d1d9; }

    .va-hero {
        padding: 6px 0 18px 0;
    }
    .va-badge {
        display: inline-block;
        background-color: #1e1e2e;
        color: #9b8cff;
        border: 1px solid #3a2f6b;
        border-radius: 999px;
        padding: 3px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        margin-bottom: 6px;
    }

    .va-card {
        background-color: #161b22;
        border: 1px solid #262c36;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .va-card h4 {
        margin-top: 0;
        margin-bottom: 10px;
        color: #e6edf3;
    }

    .va-sql-block {
        background-color: #1e1e1e;
        border-left: 3px solid #7c5cff;
        border-radius: 6px;
        padding: 12px 14px;
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
        white-space: pre-wrap;
        color: #c9a9ff;
    }

    .va-explain {
        background-color: #12261c;
        border-left: 3px solid #4af626;
        border-radius: 6px;
        padding: 14px 16px;
        color: #d3f5c8;
        line-height: 1.55;
    }

    .va-transcript {
        background-color: #1a1f2b;
        border: 1px dashed #3a4256;
        border-radius: 8px;
        padding: 10px 14px;
        font-style: italic;
        color: #9fb0c9;
    }

    header { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)

ensure_backend_running()


# ============================================================
# Session state
# ============================================================

if "va_session_id" not in st.session_state:
    st.session_state.va_session_id = None
if "va_schema" not in st.session_state:
    st.session_state.va_schema = None
if "va_dataset_name" not in st.session_state:
    st.session_state.va_dataset_name = None
if "va_row_count" not in st.session_state:
    st.session_state.va_row_count = None
if "va_history" not in st.session_state:
    st.session_state.va_history = []  # list of {question, sql, columns, rows, explanation}


# ============================================================
# Backend readiness check
# ============================================================

def backend_is_ready() -> bool:
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=1.5).ok
    except requests.exceptions.RequestException:
        return False


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.title("🎙️ Voice Data Analyst")

    if st.session_state.va_session_id:
        st.success(f"📊 **{st.session_state.va_dataset_name}**")
        st.caption(f"{st.session_state.va_row_count:,} rows loaded")

        with st.expander("📋 Schema", expanded=False):
            for col in st.session_state.va_schema:
                st.caption(f"`{col['name']}`  —  {col['type']}")

        st.divider()
        if st.button("🔄 Load a different dataset", width='stretch'):
            st.session_state.va_session_id = None
            st.session_state.va_schema = None
            st.session_state.va_dataset_name = None
            st.session_state.va_row_count = None
            st.session_state.va_history = []
            st.rerun()

        if st.session_state.va_history and st.button("🗑️ Clear question history", width='stretch'):
            st.session_state.va_history = []
            st.rerun()
    else:
        st.caption("No dataset loaded yet.")

    st.divider()
    st.caption("🎙️ Faster-Whisper · 🧠 LLM → SQL · 🗄️ SQLite3")
    st.caption("Supports English & Arabic voice input.")


# ============================================================
# Hero
# ============================================================

st.markdown('<div class="va-hero">', unsafe_allow_html=True)
st.markdown('<span class="va-badge">VOICE → SQL → INSIGHT</span>', unsafe_allow_html=True)
st.title("🎙️ Voice Data Analyst")
st.markdown(
    "Upload a dataset, then just **ask** — out loud or typed, in English or Arabic. "
    "No SQL required."
)
st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# Step 1 — Dataset upload
# ============================================================

if st.session_state.va_session_id is None:
    st.markdown('<div class="va-card">', unsafe_allow_html=True)
    st.markdown("#### 📁 Step 1 — Upload your dataset")

    uploaded_csv = st.file_uploader(
        "Drop a CSV file here, or click to browse",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded_csv is not None:
        with st.spinner("Loading dataset into the analysis engine..."):
            if not backend_is_ready():
                st.error(
                    "⚠️ The analysis backend isn't ready yet. Give it a few seconds "
                    "after launch and try again."
                )
                st.stop()

            try:
                resp = requests.post(
                    f"{BACKEND_URL}/datasets/upload",
                    files={"file": (uploaded_csv.name, uploaded_csv.getvalue(), "text/csv")},
                    timeout=30,
                )
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach the backend: {e}")
                st.stop()

        if resp.ok:
            data = resp.json()
            st.session_state.va_session_id = data["session_id"]
            st.session_state.va_schema = data["schema"]
            st.session_state.va_dataset_name = uploaded_csv.name
            st.session_state.va_row_count = data["row_count"]
            st.rerun()
        else:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            st.error(f"Upload failed: {detail}")

    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()


# ============================================================
# Dataset preview
# ============================================================

with st.expander(f"📊 Preview — {st.session_state.va_dataset_name}", expanded=False):
    schema_df = pd.DataFrame(st.session_state.va_schema)
    st.dataframe(schema_df, width='stretch', hide_index=True)


# ============================================================
# Step 2 — Ask a question
# ============================================================

st.markdown('<div class="va-card">', unsafe_allow_html=True)
st.markdown("#### 💬 Step 2 — Ask a question")

tab_voice, tab_text = st.tabs(["🎙️  Speak", "⌨️  Type"])

query_text = None

with tab_voice:
    st.caption("Click to record, ask your question naturally, then click again to stop.")
    audio = mic_recorder(
        start_prompt="⏺️  Start recording",
        stop_prompt="⏹️  Stop recording",
        just_once=True,
        format="wav",
        key="va_recorder",
    )

    if audio and audio.get("bytes"):
        st.audio(audio["bytes"])
        with st.spinner("Transcribing..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/audio/transcribe",
                    files={"file": ("recording.wav", audio["bytes"], "audio/wav")},
                    timeout=60,
                )
            except requests.exceptions.RequestException as e:
                st.error(f"Transcription request failed: {e}")
                resp = None

        if resp is not None:
            if resp.ok:
                result = resp.json()
                transcribed = result["text"]
                lang = result.get("detected_language", "?")
                if transcribed:
                    st.markdown(
                        f'<div class="va-transcript">🗣️ "{transcribed}"  '
                        f'<span style="opacity:0.6;">(detected: {lang})</span></div>',
                        unsafe_allow_html=True,
                    )
                    query_text = transcribed
                else:
                    st.warning("Didn't catch anything — try recording again, a bit closer to the mic.")
            else:
                st.error(f"Transcription failed: {resp.text}")

with tab_text:
    typed = st.text_input(
        "Type your question",
        placeholder="e.g. What are the total sales by category?",
        label_visibility="collapsed",
        key="va_typed_input",
    )
    if st.button("Ask →", key="va_ask_btn") and typed.strip():
        query_text = typed.strip()

st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# Step 3 — Run the pipeline
# ============================================================

if query_text:
    if not backend_is_ready():
        st.error("⚠️ The analysis backend isn't ready yet. Give it a few seconds and try again.")
        st.stop()

    with st.spinner("Generating SQL, running it, and writing up the answer..."):
        try:
            resp = requests.post(
                f"{BACKEND_URL}/analyze",
                data={"session_id": st.session_state.va_session_id, "text": query_text},
                timeout=60,
            )
        except requests.exceptions.RequestException as e:
            st.error(f"Analysis request failed: {e}")
            resp = None

    if resp is not None:
        if resp.ok:
            result = resp.json()
            st.session_state.va_history.insert(0, {
                "question": query_text,
                "sql": result["sql"],
                "columns": result["columns"],
                "rows": result["rows"],
                "row_count": result["row_count"],
                "explanation": result["explanation"],
            })
        else:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            st.error(f"❌ {detail}")


# ============================================================
# Results — most recent first
# ============================================================

if st.session_state.va_history:
    st.markdown("### 📈 Results")

for i, entry in enumerate(st.session_state.va_history):
    with st.container():
        st.markdown('<div class="va-card">', unsafe_allow_html=True)

        st.markdown(f"**❓ {entry['question']}**")

        with st.expander("🧾 Generated SQL", expanded=False):
            st.markdown(f'<div class="va-sql-block">{entry["sql"]}</div>', unsafe_allow_html=True)

        if entry["rows"]:
            df = pd.DataFrame(entry["rows"])
            st.dataframe(df, width='stretch', hide_index=True)

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download result as CSV",
                data=csv_bytes,
                file_name=f"result_{i}.csv",
                mime="text/csv",
                key=f"va_dl_{i}",
            )
        else:
            st.caption("Query ran successfully but returned no rows.")

        st.markdown(f'<div class="va-explain">💡 {entry["explanation"]}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)