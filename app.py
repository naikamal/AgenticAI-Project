import streamlit as st
import streamlit.components.v1 as components
import time
from src.controller import ControllerAgent

# ------------------------
# Utility Functions
# ------------------------
def copy_button(text, label="📋 Copy"):
    """Renders a copy-to-clipboard button for given text."""
    components.html(f"""
        <button onclick="navigator.clipboard.writeText(`{text}`)" 
        style="padding:4px 8px; margin-top:5px; border:none; background:#444; color:white; 
               border-radius:6px; cursor:pointer; font-size:0.8rem;">
        {label}</button>
    """, height=40)

# ------------------------
# Page Setup
# ------------------------
st.set_page_config(page_title="AI Tool Agent", page_icon="🤖", layout="wide")
st.title("🤖 AI Tool Agent")
st.write("Ask me anything — I’ll decide whether to use **search, calculator, docs, or my own reasoning**.")

agent = ControllerAgent()

# ------------------------
# Sidebar
# ------------------------
st.sidebar.title("⚙️ Settings")
temperature = st.sidebar.slider("Model Temperature", 0.0, 1.0, 0.0)
debug_mode = st.sidebar.checkbox("Show Debug Info", value=False)

st.sidebar.subheader("📂 Upload Document")
uploaded_file = st.sidebar.file_uploader("Upload PDF/Text", type=["pdf", "txt", "docx"])
if uploaded_file:
    save_path = f"data/{uploaded_file.name}"
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success(f" File `{uploaded_file.name}` uploaded. Ready for doc-based queries.")

# ------------------------
# Session State
# ------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------
# Chat Input
# ------------------------
query = st.chat_input("Type your question...")
if query:
    # Save user message
    st.session_state.history.append({
        "role": "user",
        "content": query,
        "time": time.strftime("%H:%M:%S")
    })

    # Process assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start = time.time()
            answer = agent.answer(query)
            end = time.time()
            tool_used = getattr(st.session_state, "last_tool", "N/A")
            reasoning = getattr(st.session_state, "last_reason", "N/A")
            response_time = round(end - start, 2)

    st.session_state.history.append({
        "role": "assistant",
        "content": answer,
        "tool": tool_used,
        "why": reasoning,
        "time_taken": response_time,
        "time": time.strftime("%H:%M:%S")
    })

# ------------------------
# Chat Replay
# ------------------------
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(f"🧑 **You ({msg['time']})**")
            st.markdown(msg["content"])
            copy_button(msg["content"], "Copy Question")
        else:
            st.markdown(f"🤖 **Agent ({msg['time']})**")
            st.markdown(msg["content"])
            copy_button(msg["content"], "Copy Answer")

            # Extra info: tool + response time
            if "tool" in msg:
                st.info(f"🛠 Tool Used: `{msg['tool']}` | ⏱ {msg['time_taken']} sec \n\n**Reason:** {msg['why']}")
