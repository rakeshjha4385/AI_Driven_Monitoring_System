import os
import streamlit as st
from dotenv import load_dotenv

_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

from src.dashboard.components.sidebar import render_sidebar       # noqa: E402
from src.conversational_ai.llm_interface import LocalLLM          # noqa: E402

st.set_page_config(
    page_title="AI Assistant", page_icon="🤖", layout="wide"
)
render_sidebar()

st.title("🤖 Monitoring AI Assistant")

# ---------------------------------------------------------------------------
# Model status banner
# ---------------------------------------------------------------------------
ollama_ok = LocalLLM.is_available()

if ollama_ok:
    local_models = LocalLLM.list_local_models()
    model_labels = {
        "mistral:latest": "⚡ Mistral 7B (fast, recommended)",
        "llama3:8b":      "🧠 Llama 3 8B (deeper reasoning)"
    }
    display_names = [
        model_labels.get(m, m) for m in local_models
        if m in model_labels
    ]
    model_map = {v: k for k, v in model_labels.items()
                 if k in local_models}

    st.success(
        f"✅ **Local LLM active** — running on your Apple M2 Pro via Ollama  "
        f"| {len(local_models)} model(s) available locally"
    )
else:
    display_names = []
    model_map = {}
    st.warning(
        "⚠️ **Ollama not running** — using rule-based fallback.  "
        "Start it with: `ollama serve`"
    )

st.divider()

# ---------------------------------------------------------------------------
# Controls row
# ---------------------------------------------------------------------------
col_model, col_temp, col_clear = st.columns([2, 1, 1])

with col_model:
    if display_names:
        selected_label = st.selectbox(
            "Model", display_names,
            help="Both models run 100% locally on your laptop."
        )
        selected_model = model_map.get(selected_label, "mistral:latest")
    else:
        selected_model = "mistral"
        st.info("Rule-based mode")

with col_temp:
    temperature = st.slider(
        "Temperature", 0.0, 1.0, 0.3, 0.1,
        help="Lower = focused answers. Higher = creative."
    )

with col_clear:
    st.write("")
    st.write("")
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.assistant = None
        st.rerun()

# ---------------------------------------------------------------------------
# Suggested questions (wider range since LLM handles free-form)
# ---------------------------------------------------------------------------
st.subheader("💬 Example Questions")

suggested = [
    "Which feature has the highest drift?",
    "Explain PSI in simple terms",
    "What does an anomaly mean in this dataset?",
    "How many anomalies were detected and why?",
    "Which retailers have the most anomalies?",
    "Should I retrain the model?",
    "What is Isolation Forest?",
    "Compare sales vs inventory drift",
]

cols = st.columns(4)
clicked = None
for i, q in enumerate(suggested):
    if cols[i % 4].button(q, key=f"sq_{i}"):
        clicked = q

st.divider()

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I'm your AI Monitoring Assistant powered by a **local LLM** "
                "running entirely on your laptop 🤖\n\n"
                "I have full context about your retail dataset, drift results, "
                "and anomaly detection output. Ask me **anything** — I can explain "
                "ML concepts, analyse specific features, give recommendations, "
                "or answer questions about individual retailers and categories."
            ) if ollama_ok else (
                "Hello! I'm running in **rule-based mode** (Ollama not detected). "
                "Start Ollama with `ollama serve` for full LLM capabilities.\n\n"
                "I can still answer basic drift, anomaly, and system health questions."
            )
        }
    ]

if "assistant" not in st.session_state:
    st.session_state.assistant = None

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# Accept input
# ---------------------------------------------------------------------------
prompt = st.chat_input("Ask anything about the dataset, drift, anomalies, or ML …")
if clicked:
    prompt = clicked

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build / reuse assistant
    if st.session_state.assistant is None:
        try:
            from src.dashboard.services.chatbot_service import MonitoringAssistant
            st.session_state.assistant = MonitoringAssistant(
                model=selected_model.split(":")[0],
                use_llm=ollama_ok
            )
        except FileNotFoundError:
            with st.chat_message("assistant"):
                st.warning(
                    "No pipeline results found. "
                    "Run the pipeline first from the **Run Pipeline** page."
                )
            st.stop()

    assistant = st.session_state.assistant

    # Build history for multi-turn context (exclude system messages)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[1:-1]  # skip intro + current
        if m["role"] in ("user", "assistant")
    ]

    # Stream or instant response
    with st.chat_message("assistant"):
        if ollama_ok:
            # Streaming — token by token
            response_placeholder = st.empty()
            full_response = ""
            for token in assistant.stream_answer(prompt, history=history):
                full_response += token
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)
        else:
            full_response = assistant.answer(prompt, history=history)
            st.markdown(full_response)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )

# ---------------------------------------------------------------------------
# Footer — model info
# ---------------------------------------------------------------------------
st.divider()
if ollama_ok:
    st.caption(
        f"🖥️ Running locally on **Apple M2 Pro · 16 GB** via Ollama  |  "
        f"Model: **{selected_model}**  |  Temperature: **{temperature}**  |  "
        f"No data leaves your machine."
    )
else:
    st.caption("Rule-based mode — start `ollama serve` for full LLM capabilities.")

