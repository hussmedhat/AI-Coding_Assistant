import threading
import uvicorn
import streamlit as st
from shared.config import BACKEND_HOST, BACKEND_PORT


BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"


def _run_backend():
    # log_level="warning" keeps this from spamming the Streamlit terminal
    # with FastAPI's own request logs on every call.
    uvicorn.run("backend.main:app", host=BACKEND_HOST, port=BACKEND_PORT, log_level="warning")


@st.cache_resource(show_spinner=False)
def ensure_backend_running():
    thread = threading.Thread(target=_run_backend, daemon=True)
    thread.start()
    return thread