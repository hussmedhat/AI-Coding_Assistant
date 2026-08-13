import streamlit as st
from backend_launcher import ensure_backend_running

st.set_page_config(page_title="Cellula AI Assistant", page_icon="🤖", layout="wide")

ensure_backend_running()

st.title("🤖 Cellula AI Assistant")
st.markdown("Choose what you'd like to do:")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 💻 Coding Assistant")
    st.caption("Explain code, generate new code, and run it — with a self-learning knowledge base.")
    st.page_link("pages/Coding_Assistant.py", label="Open Coding Assistant →", icon="💻")

with col2:
    st.markdown("### 🎙️ Voice Data Analyst")
    st.caption("Upload a dataset and ask questions out loud — speech to SQL to answer, in English or Arabic.")
    st.page_link("pages/Voice_Data_Analyst.py", label="Open Voice Data Analyst →", icon="🎙️")