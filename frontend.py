from pathlib import Path
import html
import streamlit as st
from conversation_store import ConversationStore

st.set_page_config(page_title="Astral · Your thinking space", page_icon="✦", layout="centered", initial_sidebar_state="collapsed")
ROOT = Path(__file__).resolve().parent
st.html(f"<style>{(ROOT / 'assets/style.css').read_text(encoding='utf-8')}</style>")
st.html((ROOT / "assets/etched-accretion.html").read_text(encoding="utf-8"), unsafe_allow_javascript=True)
@st.cache_resource
def get_store():
    return ConversationStore(ROOT / "data/conversations.sqlite3")

store = get_store()

def select_thread(thread_id):
    st.session_state.thread_id = thread_id
    st.query_params.pop('thread', None)
    st.session_state.pop('pending_thread', None)
    st.session_state.pop('pending_prompt', None)

if "thread_id" not in st.session_state:
    # Only a new browser session starts a new chat; Streamlit reruns retain it.
    select_thread(store.create_thread())

busy = bool(st.session_state.get("pending_thread"))
with st.sidebar:
    st.html('<div class="brand"><span class="brand-icon">✦</span> ASTRAL</div>')
    st.caption("A little space for your next big idea.")
    if st.button("＋  New chat", key="new_chat", use_container_width=True, disabled=busy):
        select_thread(store.create_thread())
        st.rerun()
    st.divider()
    st.caption("YOUR CONVERSATIONS")
    search = st.text_input("Search conversations", placeholder="Find a conversation…", label_visibility="collapsed")
    for thread in store.list_threads(st.session_state.thread_id):
        if search.casefold() not in (thread["title"] + thread["id"]).casefold():
            continue
        if st.button(thread["title"], key=thread["id"], type="primary" if thread["id"] == st.session_state.thread_id else "secondary", help=f"Thread: {thread['id']}", use_container_width=True, disabled=busy):
            select_thread(thread["id"])
            st.rerun()
    st.divider()
    st.caption("Saved on this computer · Drag the sidebar edge to resize. Use the arrow above to collapse.")

thread_id = st.session_state.thread_id
messages = store.messages(thread_id)
mode = 'astral-conversation' if messages else 'astral-welcome'
st.html(f'<span id="{mode}" aria-hidden="true"></span>')
st.html('<div class="brand"><span class="brand-icon">✦</span> ASTRAL <span class="brand-tag">YOUR THINKING SPACE</span></div>')
if messages:
    st.caption(f"Thread · {thread_id}")
if not messages:
    st.html('''<section class="intro"><div class="eyebrow">A LITTLE SPACE FOR BIG IDEAS</div>
    <h1>Big ideas start<br><em>with one thought.</em></h1>
    <p>Explore an idea. Find a fresh perspective. Pick up where you left off.</p></section>''')
def render_conversation(messages):
    for message in messages:
        with st.chat_message(message["role"], avatar="assistant" if message["role"] == "assistant" else "user"):
            if message["role"] == "assistant":
                st.markdown(message["content"])
            else:
                st.html(f'<div class="user-text">{html.escape(message["content"])}</div>')
    return {'rendered_messages': len(messages)}


render_conversation(messages)
if busy and st.session_state.get('pending_prompt') is not None:
    # Show the submitted text immediately. Its durable save happens inside the
    # same query trace as generation, after this rerun has rendered the row.
    render_conversation([{'role': 'user', 'content': st.session_state.pending_prompt}])
unanswered = bool(messages and messages[-1]["role"] == "user")
if unanswered and not busy:
    st.info("This message has no completed reply yet. Retry the response or start a new chat.")
    if st.button("Retry response"):
        st.session_state.pending_thread = thread_id
        st.rerun()
prompt = st.chat_input("What's on your mind?", max_chars=12000, disabled=busy or unanswered)
if prompt:
    st.session_state.pending_prompt = prompt
    st.session_state.pending_thread = thread_id
    st.rerun()
if st.session_state.get("pending_thread") == thread_id:
    try:
        with st.chat_message("assistant", avatar="assistant"):
            ai_message = st.write_stream(store.query(thread_id, st.session_state.get('pending_prompt')))
        if not isinstance(ai_message, str) or not ai_message.strip():
            raise ValueError("The model returned no text")
        # The completed AIMessage is already saved by the LangGraph checkpointer.
    except Exception:
        st.session_state.response_error = True
    finally:
        st.session_state.pop("pending_thread", None)
        st.session_state.pop('pending_prompt', None)
    st.rerun()
if st.session_state.pop("response_error", False):
    st.error("The reply could not be completed. Your message is saved. Check GROQ_API_KEY, your connection and API limits, then retry.")
st.html('<div class="footnote">A little curiosity goes a long way. <span>AI can make mistakes.</span></div>')






