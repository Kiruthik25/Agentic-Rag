import os
import streamlit as st
import requests
import uuid
import logfire
from dotenv import load_dotenv


# Load environment variables explicitly from the root directory
env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(dotenv_path=env_path)


# Initialize Logfire
try:
    token = os.getenv("LOGFIRE_TOKEN")
    if not token:
        print("ERROR: LOGFIRE_TOKEN is empty or None!")
    logfire.configure(token=token)
    # logfire.instrument_requests() # Disabled due to OpenTelemetry bug on Windows: MeterProvider.get_meter() got multiple values for argument 'version'
    LOGFIRE_STATUS = "Connected & Tracing"
except Exception as e:
    print(f"Logfire Init Error in UI: {e}")
    LOGFIRE_STATUS = f"Standby (Error: {e})"
    


# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
)

# --- AVATARS ---
AI_AVATAR = "🤖"
USER_AVATAR = "👤"


# --- SESSION MANAGEMENT ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    logfire.info(f"✨ New User Session Created: {st.session_state.session_id}")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "context_panel_open" not in st.session_state:
    st.session_state.context_panel_open = True


# --- SIDEBAR ---
with st.sidebar:
    st.title("🧠 Agent OS")
    st.markdown("---")
    st.success(f"Logfire: {LOGFIRE_STATUS}")
    st.info(f"Memory ID: {st.session_state.session_id[:8]}")
    
    if st.button("🗑️ Clear History & Memory", width="stretch", type="primary"):
        logfire.warn(f"🗑️ Memory Wipe Triggered for session: {st.session_state.session_id}")
        st.session_state.messages = []
        st.session_state.pop("context_turn", None)
        st.session_state.pop("context_picker", None)
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

def show_steps(steps: list[str], turn: int) -> None:
    if steps:
        with st.expander("Intent and search details", key=f"answer-details-{turn}"):
            for step in steps:
                st.caption(step)


def toggle_context_panel() -> None:
    st.session_state.context_panel_open = not st.session_state.context_panel_open


def remember_context_turn() -> None:
    st.session_state.context_turn = st.session_state.context_picker


# --- MAIN CHAT ---
st.title("🤖 Enterprise Agentic Assistant")
panel_open = st.session_state.context_panel_open
context_width = "minmax(15rem, 2fr)" if panel_open else "max-content"
st.html(f"""
<style>
@media (min-width: 801px) {{
    .st-key-chat-workspace [data-testid="stHorizontalBlock"] {{
        display: grid;
        grid-template-columns: minmax(0, 3fr) {context_width};
        align-items: start;
    }}
    .st-key-chat-workspace [data-testid="stColumn"] {{
        width: auto;
        min-width: 0;
    }}
    .st-key-chat-history,
    [data-testid="stLayoutWrapper"]:has(> .st-key-chat-history) {{
        height: max(14rem, calc(100dvh - 19rem)) !important;
        max-height: max(14rem, calc(100dvh - 19rem)) !important;
    }}
    .st-key-context-chunks,
    [data-testid="stLayoutWrapper"]:has(> .st-key-context-chunks) {{
        height: max(8rem, calc(100dvh - 28rem)) !important;
        max-height: max(8rem, calc(100dvh - 28rem)) !important;
    }}
}}
</style>
""")
with st.container(key="chat-workspace"):
    chat_column, context_column = st.columns([3, 2])
    with chat_column:
        chat_history = st.container(key="chat-history", height=520, autoscroll=True)

with chat_history:
    for turn, message in enumerate(st.session_state.messages):
        avatar = AI_AVATAR if message["role"] == "assistant" else USER_AVATAR
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            show_steps(message.get("steps", []), turn)

# --- RETRIEVED CONTEXT ---
with context_column:
    st.button(
        "Hide context" if panel_open else "Show context",
        on_click=toggle_context_panel,
        width="stretch",
    )
    if panel_open:
        st.subheader("Retrieved context")
        source_turns = {
            index: message
            for index, message in enumerate(st.session_state.messages)
            if message.get("sources")
        }
        if source_turns:
            if st.session_state.get("context_turn") not in source_turns:
                st.session_state.context_turn = next(reversed(source_turns))
            st.session_state.context_picker = st.session_state.context_turn
            selected_turn = st.selectbox(
                "Question",
                options=list(source_turns),
                format_func=lambda index: source_turns[index]["question"],
                key="context_picker",
                on_change=remember_context_turn,
            )
            with st.container(key="context-chunks", height=390):
                for number, source in enumerate(source_turns[selected_turn]["sources"], start=1):
                    preview = " ".join(source.split())[:100]
                    with st.expander(
                        f"Chunk {number} · {preview}",
                        key=f"source-{selected_turn}-{number}",
                    ):
                        st.info(source)
        else:
            st.caption("Retrieved sources will appear here.")


# Render the saved conversation and sources before waiting for the backend.
# Streamlit can stop a run at a UI call, so keep the request after both panes.
if prompt := st.chat_input("Ask about your documentation..."):
    with chat_history, logfire.span(
        "💬 User Chat Interaction",
        user_query=prompt,
        session_id=st.session_state.session_id,
    ):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=AI_AVATAR):
            with st.status("🔍 Agent is thinking...", expanded=True) as status:
                try:
                    with logfire.span("📡 Calling RAG Backend"):
                        base_url = os.getenv("BACKEND_URL", "http://localhost:8000")
                        url = f"{base_url}/query"
                        payload = {"q": prompt, "thread_id": st.session_state.session_id}
                        response = requests.post(url, json=payload, timeout=60)
                        data = response.json()
                    status.update(label="✅ Answer Synthesized", state="complete", expanded=False)
                except Exception as e:
                    logfire.error(f"❌ UI-Backend Connection Failed: {e}")
                    status.update(label="❌ Connection Failed", state="error")
                    st.error("Backend Offline.")
                    data = None

            if data is not None:
                sources = data.get("sources") or []
                if sources:
                    st.session_state.context_turn = len(st.session_state.messages)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data.get("answer") or "No response.",
                        "steps": data.get("thought_process") or [],
                        "sources": sources,
                        "question": prompt,
                    }
                )
                logfire.info("✅ Chat cycle completed successfully.")
                st.rerun()
