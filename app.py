# app.py
# FRONT END: what the user sees. All agent logic is in tars_agent.py and tars_tools.py.
# Run with:  streamlit run app.py

from pathlib import Path

import streamlit as st
from PIL import Image

from tars_agent import create_chat_history, get_agent_response

BASE_DIR = Path(__file__).resolve().parent


def load_image(name):
    """Load an image from /images, or return None so a missing file never crashes the app."""
    try:
        return Image.open(BASE_DIR / "images" / name)
    except Exception:
        return None


logo = load_image("tars_logo.jpg")
icon = load_image("tars_icon.jpg")
ASSISTANT_AVATAR = icon if icon else "🤖"
USER_AVATAR = "🧑‍💻"

EXAMPLE_QUESTIONS = [
    "What is the profit for Germany?",
    "Can customers return personalized items?",
    "How does our revenue since October 1, 2011 compare to the Q4 revenue target?",
    "Which 5 countries bring in the most revenue?",
]

st.set_page_config(page_title="TARS - Marketing Research Analyst", page_icon=icon if icon else "🤖", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #0b132b 0%, #1c2541 100%); }
    [data-testid="stChatMessage"] { background-color: rgba(255, 255, 255, 0.07); border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Memory: the chat history lives in session_state, so it survives Streamlit reruns ----------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()

# ---------- Sidebar ----------
clicked_example = None
with st.sidebar:
    if icon:
        st.image(icon, width=110)
    st.header("About TARS")
    st.write(
        "TARS is a marketing research analyst for The Keepsake, a fictional online gift retailer. "
        "It can query sales data, look up marketing expenses by country, calculate profit, "
        "and search the company policies and Q4 2011 strategy memo."
    )
    st.subheader("Try asking")
    for i, question in enumerate(EXAMPLE_QUESTIONS):
        if st.button(question, key=f"example_{i}"):
            clicked_example = question
    st.divider()
    if st.button("🗑️ Start new conversation"):
        st.session_state.chat_history = create_chat_history()
        st.rerun()

# ---------- Header ----------
if logo:
    st.image(logo, width="stretch")
st.title("TARS - Marketing Research Analyst")
st.write("Ask TARS about The Keepsake's sales, countries, marketing expenses, policies, and strategy.")

# ---------- Show the conversation so far ----------
for message in st.session_state.chat_history:
    if message["role"] == "system":
        continue
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# ---------- New question (typed, or clicked from the sidebar) ----------
user_prompt = st.chat_input("Ask TARS a question...") or clicked_example

if user_prompt:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_prompt)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("TARS is analyzing..."):
            answer = get_agent_response(user_prompt, st.session_state.chat_history)
        st.markdown(answer)