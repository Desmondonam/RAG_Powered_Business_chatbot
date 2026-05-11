import os
# Must be set before any protobuf-dependent package (chromadb, google-genai) is imported
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="ShieldGuard Insurance Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Chat bubble tweaks */
    .stChatMessage [data-testid="stChatMessageContent"] { border-radius: 12px; }
    /* Source chip */
    .source-chip {
        background: #e8ecf4;
        border-left: 3px solid #1e3a5f;
        padding: 6px 10px;
        margin: 4px 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.82em;
        color: #2c3e50;
    }
    /* Sample question buttons */
    div[data-testid="stHorizontalBlock"] button {
        border: 1px solid #1e3a5f !important;
        border-radius: 20px !important;
        font-size: 0.82em !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_QUESTIONS = [
    "What does home insurance cover?",
    "How do I file a claim?",
    "What is a deductible?",
    "Difference between term and whole life insurance?",
    "Does health insurance cover pre-existing conditions?",
    "What auto insurance discounts are available?",
]


def _get_api_key() -> str:
    try:
        return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        return os.getenv("GOOGLE_API_KEY", "")


@st.cache_resource(show_spinner=False)
def _init_rag(api_key: str):
    from src.vectorstore import build_vectorstore
    from src.rag_chain import create_rag_chain

    vectorstore = build_vectorstore(api_key)
    chain = create_rag_chain(vectorstore, api_key)
    return chain


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ ShieldGuard")
    st.caption("AI Insurance Assistant")
    st.divider()

    auto_key = _get_api_key()
    if auto_key:
        st.success("Google AI API key loaded", icon="✅")
        api_key = auto_key
    else:
        api_key = st.text_input(
            "Google AI API Key",
            type="password",
            placeholder="AIza...",
            help="Free key at https://aistudio.google.com/",
        )

    st.divider()
    st.markdown(
        """
**Powered by**
- 🔗 LangChain RAG pipeline
- 🗄️ ChromaDB vector store
- 🤖 Google Gemini 2.5 Flash

**Knowledge base**
- 500+ insurance Q&A pairs
- Home, Auto, Life & Health policy docs
- Claims case records
"""
    )
    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.session_state.pop("rag_chain", None)
        st.session_state.pop("loaded_key", None)
        _init_rag.clear()
        st.rerun()

# ── Session state init ────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Main header ───────────────────────────────────────────────────────────────
st.title("🛡️ ShieldGuard Insurance Assistant")
st.markdown("*Your AI-powered guide to policies, claims, and coverage options*")
st.divider()

# ── API key gate ──────────────────────────────────────────────────────────────
if not api_key:
    st.info("👈 Enter your **Google AI API key** in the sidebar to get started.")
    st.markdown(
        """
### Getting Started
1. Visit [Google AI Studio](https://aistudio.google.com/) and create a **free** API key.
2. Paste it in the sidebar.
3. The knowledge base loads automatically — then ask anything!

> For Streamlit Cloud deployment, add `GOOGLE_API_KEY` as a secret in your app settings.
"""
    )
    st.stop()

# ── Load RAG chain ─────────────────────────────────────────────────────────────
rag_chain = None
if "rag_chain" not in st.session_state or st.session_state.get("loaded_key") != api_key:
    with st.spinner("⏳ Loading insurance knowledge base — this takes ~30 s on first run…"):
        try:
            rag_chain = _init_rag(api_key)
            st.session_state.rag_chain = rag_chain
            st.session_state.loaded_key = api_key
        except Exception as e:
            st.error(f"Initialization failed: {e}")
            st.stop()
else:
    rag_chain = st.session_state.rag_chain

# ── Display existing messages ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources", expanded=False):
                for src in msg["sources"]:
                    st.markdown(
                        f'<div class="source-chip">{src}</div>',
                        unsafe_allow_html=True,
                    )

# ── Welcome + sample questions (shown only at start) ──────────────────────────
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            """
Hello! I'm **Alex**, your ShieldGuard Insurance Assistant. I can help you with:

- 🏠 **Home, Auto, Life & Health** insurance explained
- 📝 **Claims** — how to file and what to expect
- 💰 **Premiums, deductibles, and coverage** amounts
- ❓ **General FAQ** — policies, bundling, cancellations, and more

What can I help you with today?
"""
        )

    st.markdown("**Quick questions to get you started:**")
    cols = st.columns(3)
    selected_q = None
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if cols[i % 3].button(q, key=f"sq_{i}", use_container_width=True):
            selected_q = q
else:
    selected_q = None

# ── Chat input ────────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask about insurance policies, claims, or coverage…")

user_input: str | None = prompt or selected_q

if user_input:
    from src.rag_chain import get_response

    # Show user bubble
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            answer, sources = get_response(
                rag_chain,
                user_input,
                st.session_state.chat_history,
            )
        st.markdown(answer)
        if sources:
            with st.expander("📚 Sources", expanded=False):
                for src in sources:
                    st.markdown(
                        f'<div class="source-chip">{src}</div>',
                        unsafe_allow_html=True,
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    st.session_state.chat_history.append((user_input, answer))
