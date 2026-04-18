"""
Business Loan Assistant - Streamlit Frontend.

📚 HOW STREAMLIT CHAT WORKS (Coaching Note):
─────────────────────────────────────────────────────────────────────
Streamlit scripts run from top to bottom every single time the user
interacts with the page (e.g. clicks a button or types a message).

Because HTTP and Streamlit are inherently STATELESS, if we don't save
the chat history somewhere, it would vanish after every message!

We use `st.session_state` for this. Think of `st.session_state` as a 
dictionary that survives between page re-runs for a specific user's tab.

When a user typed a message, we:
  1. Add it to `st.session_state.messages` list.
  2. Display it on the screen.
  3. Send it to our FastAPI backend (`/chat`).
  4. Receive the backend's response (with sources).
  5. Add the response to `st.session_state.messages`.
  6. Re-run the app, which repaints ALL messages from the history list.
─────────────────────────────────────────────────────────────────────
"""

import httpx
import os
import streamlit as st

# ─────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────
# Read from env if running via Docker/separate env, fallback to localhost port 8000
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ─────────────────────────────────────────────────────────
# Page config – must be the FIRST Streamlit call
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Business Loan Assistant",
    page_icon="🏦",
    layout="centered",
)

# ─────────────────────────────────────────────────────────
# Header & Sidebar Health Check
# ─────────────────────────────────────────────────────────
st.title("🏦 Business Loan Assistant")
st.caption("Powered by a local AI agent. Ask me anything about our business loan products.")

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
        st.info("Start the backend with:\n\n`.venv/bin/uvicorn app.main:app --reload`")

    st.divider()
    st.markdown("""
        ### What can I ask?
        * What documents do I need to apply?
        * What is the maximum loan amount?
        * Do you offer loans for commercial property?
        * How long does an application take?
    """)

# ─────────────────────────────────────────────────────────
# Chat History Initialization
# ─────────────────────────────────────────────────────────
# If there are no messages in the session state, initialize it with a greeting.
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hello! I'm the Business Loan Assistant. How can I help you today?", "sources": []}
    ]

# ─────────────────────────────────────────────────────────
# Display Chat Messages
# ─────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    # Use Streamlit's native chat wrapper
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        # Display sources if any (only for assistant messages)
        if msg.get("sources"):
            with st.expander("Show Sources"):
                # Ensure unique display if same source retrieved multiple times
                unique_sources = list({s["source_file"] for s in msg["sources"]})
                for source in unique_sources:
                    st.markdown(f"- 📄 `{source}`")

# ─────────────────────────────────────────────────────────
# Chat Input & Backend Interaction
# ─────────────────────────────────────────────────────────
# st.chat_input captures user input. It's None if they haven't submitted anything yet.
if prompt := st.chat_input("Type your question here..."):
    # 1. Add user message to state and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # 2. Call the backend and display assistant typing status
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Prepare past conversation, ignoring the very first hardcoded greeting
                # and the current user prompt (which we just added to the end of the list)
                past_messages = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[1:-1]
                ]

                response = httpx.post(
                    f"{BACKEND_URL}/chat", 
                    json={
                        "question": prompt,
                        "chat_history": past_messages
                    },
                    timeout=30.0  # LLMs can take time to think
                )
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "")
                    sources = data.get("sources", [])
                    
                    st.write(answer)
                    if sources:
                        with st.expander("Show Sources"):
                            unique_sources = list({s["source_file"] for s in sources})
                            for source in unique_sources:
                                st.markdown(f"- 📄 `{source}`")
                    
                    # Save assistant response to state
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                else:
                    error_msg = f"Sorry, I encountered an error. Backend responded with status {response.status_code}."
                    try:
                         # try to grab the error detail if available
                         detail = response.json().get("detail", "")
                         if detail:
                             error_msg = f"Error: {detail}"
                    except:
                        pass
                    st.error(error_msg)

            except httpx.ConnectError:
                st.error("I'm having trouble connecting to my backend server right now.")
            except httpx.TimeoutException:
                st.error("The request timed out. The agent is taking too long to think!")
