"""
Business Loan Assistant - Streamlit Frontend.

This is the chat interface for the loan assistant agent.
In Phase 1, it simply connects to the FastAPI backend and shows the health status.
In later phases, this will become a full chat interface.
"""

import httpx
import streamlit as st

# ─────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────
BACKEND_URL = "http://localhost:8000"

# ─────────────────────────────────────────────────────────
# Page config – must be the FIRST Streamlit call
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Business Loan Assistant",
    page_icon="🏦",
    layout="centered",
)

# ─────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────
st.title("🏦 Business Loan Assistant")
st.caption("Powered by a local AI agent. Ask me anything about our business loan products.")

st.divider()

# ─────────────────────────────────────────────────────────
# Backend Health Check
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("System Status")
    try:
        response = httpx.get(f"{BACKEND_URL}/health", timeout=3)
        if response.status_code == 200 and response.json().get("status") == "ok":
            st.success("✅ Backend: Online")
        else:
            st.error("❌ Backend: Unexpected response")
    except httpx.ConnectError:
        st.error("❌ Backend: Offline")
        st.info("Start the backend with:\n\n`uvicorn app.main:app --reload`")

# ─────────────────────────────────────────────────────────
# Placeholder for future chat UI (Phase 4)
# ─────────────────────────────────────────────────────────
st.info(
    "👋 **Welcome!** The chat interface will be available in a future phase. "
    "For now, the backend API is accessible at "
    f"[{BACKEND_URL}/docs]({BACKEND_URL}/docs).",
    icon="ℹ️",
)
