import streamlit as st
import requests
import os
from urllib.parse import quote
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
STORAGE_URL = os.getenv("SUPABASE_STORAGE_URL")

session = requests.Session()
session.trust_env = False
proxies = {"http": None, "https": None}



st.set_page_config(
    page_title="AI Agent for Q&A", 
    layout="wide"
)


if "authenticated" not in st.session_state:
    st.session_state.authenticated = True
if "messages" not in st.session_state:
    st.session_state.messages = []
if "sessions" not in st.session_state:
    st.session_state.sessions = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = {}
if "current_sid_tracker" not in st.session_state:
    st.session_state.current_sid_tracker = None
if "editing_session_id" not in st.session_state:
    st.session_state.editing_session_id = None
if "editing_title" not in st.session_state:
    st.session_state.editing_title = ""


st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .block-container {
        padding-top: 5rem !important;
        padding-bottom: 0rem !important;
        max-width: 96% !important;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
    }
    [data-testid="stBottom"] {
        background: transparent !important;
        padding-bottom: 0rem !important;
    }
    [data-testid="stBottom"] > div {
        background: transparent !important;
    }
    .stChatInputContainer {
        padding-bottom: 0.5rem !important;
        max-width: 250px !important;
        margin: 0 auto !important;
    }
    footer {
        display: none !important;
    }
    h1 {
        margin-top: 1rem !important;
        padding-top: 0 !important;
    }
    .white-json-box {
        color: #1a1a1a;
        font-family: 'Inter', 'Segoe UI', Helvetica, sans-serif;
        font-size: 0.95rem;
        line-height: 1.6;
        margin-top: 10px;
        white-space: pre-wrap;
    }
    .white-json-box h1, .white-json-box h2, .white-json-box h3 {
        margin-top: 12px !important;
        font-size: 0.95rem !important;
        border: none !important;
    }
    .white-json-box .st-emotion-cache-15zrgzn {
        display: none;
    }
    [data-testid="stMarkdownContainer"] .white-json-box h3 a {
        display: none !important;
    }
    .stFileUploader {
        padding-top: 0;
        padding-bottom: 0;
    }
    div.stButton > button:first-child[data-testid="baseButton-primary"] {
        border-radius: 20px;
        border-color: #2e7d32;
        background-color: #e8f5e9;
        color: #2e7d32;
        transition: all 0.3s;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    .thinking-container {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 16px;
        color: #1a1a1a;
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        background: rgba(255, 255, 255, 0.4);
        backdrop-filter: blur(5px);
        border: 1px solid rgba(255, 255, 255, 0.3);
        border-radius: 12px;
        margin: 10px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        animation: pulse 1.5s infinite ease-in-out;
    }
    .spinner {
        width: 18px;
        height: 18px;
        border: 2px solid #ddd;
        border-top: 2px solid #1565c0;
        border-radius: 50%;
        animation: spin 0.8s linear infinite;
    }
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    @keyframes pulse {
        0% { opacity: 0.7; }
        50% { opacity: 1; }
        100% { opacity: 0.7; }
    }
    </style>
    """, unsafe_allow_html=True)

def load_sessions():
    try:
        response = session.get(f"{BACKEND_URL}/sessions", proxies=proxies, timeout=30)
        if response.status_code == 200:
            st.session_state.sessions = response.json()
    except Exception as e:
        print(f"Error loading sessions: {e}")

def load_messages(session_id):
    if not session_id:
        return []
    try:
        response = session.get(f"{BACKEND_URL}/sessions/{session_id}/messages", proxies=proxies, timeout=30)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error loading messages: {e}")
    return []

def load_session_files(session_id):
    if not session_id:
        return
    try:
        response = session.get(f"{BACKEND_URL}/sessions/{session_id}/files", proxies=proxies, timeout=30)
        if response.status_code == 200:
            st.session_state.processed_files[session_id] = set(response.json())
    except Exception as e:
        print(f"Error loading session files: {e}")

def create_new_session():
    try:
        response = session.post(f"{BACKEND_URL}/sessions", json={"title": "New Chat"}, proxies=proxies, timeout=30)
        if response.status_code == 200:
            new_session = response.json()
            sid = new_session["id"]
            
            st.query_params["id"] = sid
            return sid
    except Exception as e:
        st.error(f"Error creating session: {e}")
    return None

def delete_session(session_id):
    try:
        response = session.delete(f"{BACKEND_URL}/sessions/{session_id}", proxies=proxies, timeout=30)
        if response.status_code == 200:
            if st.query_params.get("id") == session_id:
                st.query_params.clear()
            st.toast("Chat deleted")
            return True
        else:
            st.error("Failed to delete chat")
            return False
    except Exception as e:
        st.error(f"Error: {e}")
    return False

def rename_session(session_id, new_title):
    if not new_title or not new_title.strip():
        st.error("Title cannot be empty")
        return False
    try:
        response = session.patch(f"{BACKEND_URL}/sessions/{session_id}", json={"title": new_title.strip()}, proxies=proxies, timeout=30)
        if response.status_code == 200:
            load_sessions()
            st.toast("Chat renamed successfully")
            return True
        else:
            st.error("Failed to rename chat")
            return False
    except Exception as e:
        st.error(f"Error: {e}")
        return False

def save_message(session_id, role, content):
    if not session_id: return
    try:
        response = session.post(
            f"{BACKEND_URL}/sessions/{session_id}/messages",
            json={"role": role, "content": content},
            proxies=proxies,
            timeout=30
        )
        if role == "user":
            current_msgs = load_messages(session_id)
            user_msgs = [m for m in current_msgs if m['role'] == 'user']
            if len(user_msgs) <= 1:
                try:
                    title_response = session.post(
                        f"{BACKEND_URL}/generate-title",
                        json={"message": content},
                        proxies=proxies,
                        timeout=30
                    )
                    if title_response.status_code == 200:
                        title = title_response.json().get("title", content[:30])
                    else:
                        title = content[:30] + "..." if len(content) > 30 else content
                except Exception as title_error:
                    print(f"Error generating title: {title_error}")
                    title = content[:30] + "..." if len(content) > 30 else content
                
                session.patch(f"{BACKEND_URL}/sessions/{session_id}", json={"title": title}, proxies=proxies, timeout=30)
                load_sessions()
    except Exception as e:
        print(f"Error saving message: {e}")

def render_styled_response(content):
    try:
        # Render Markdown inside a styled container
        st.markdown('<div class="white-json-box">', unsafe_allow_html=True)
        st.markdown(content)
        st.markdown('</div>', unsafe_allow_html=True)
    except Exception:
        st.markdown(content)

load_sessions()
current_sid = st.query_params.get("id")

if not current_sid:
    new_sid = create_new_session()
    if new_sid:
        st.rerun()

if st.session_state.current_sid_tracker != current_sid:
    messages = load_messages(current_sid)
    load_session_files(current_sid)
    st.session_state.current_sid_tracker = current_sid
else:
    messages = load_messages(current_sid)

st.title("🤖 AI Agent for Q&A")

with st.sidebar:
    
    st.header("Upload Documents")

    uploaded_files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True, key=f"uploader_{current_sid}")
    
    session_files = list(st.session_state.processed_files.get(current_sid, set()))
    if session_files:
        st.markdown("**Active in this chat:**")
        for f in session_files:
            st.markdown(f"📄 [{f}]({STORAGE_URL}/{quote(f)})")
    
    if uploaded_files:
        session_files = st.session_state.processed_files.get(current_sid, set())
        new_files = [f for f in uploaded_files if f.name not in session_files]
        
        if new_files:
            with st.spinner("Processing PDFs..."):
                try:
                    files_payload = [("files", (file.name, file, "application/pdf")) for file in new_files]
                    response = session.post(
                        f"{BACKEND_URL}/upload?session_id={current_sid}", 
                        files=files_payload,
                        proxies=proxies,
                        timeout=180 
                    )
                    if response.status_code == 200:
                        data = response.json()
                        st.success(f"✅ Indexed {data.get('chunks')} new chunks!")
                        if current_sid not in st.session_state.processed_files:
                            st.session_state.processed_files[current_sid] = set()
                        for f in new_files: 
                            st.session_state.processed_files[current_sid].add(f.name)
                    else: st.error(f"Error: {response.text}")
                except Exception as e: st.error(f"Connection Error: {e}")

    st.divider()
    st.header("Chat History")
    if st.button("➕ New Chat", key="new_chat_btn", use_container_width=True):
        if create_new_session():
            st.rerun()
    
    for session_item in st.session_state.sessions:
        sid = session_item["id"]
        is_active = (sid == current_sid)
        is_editing = (st.session_state.editing_session_id == sid)
        
        if is_editing:
            cols = st.columns([0.8, 0.1, 0.1])
            with cols[0]:
                new_term = st.text_input(
                    "Edit title",
                    value=st.session_state.editing_title,
                    key=f"edit_input_{sid}",
                    label_visibility="collapsed"
                )
                st.session_state.editing_title = new_term
            with cols[1]:
                if st.button("✅", key=f"save_{sid}"):
                    if rename_session(sid, new_term):
                        st.session_state.editing_session_id = None
                        st.session_state.editing_title = ""
                        st.rerun()
            with cols[2]:
                if st.button("❌", key=f"cancel_{sid}"):
                    st.session_state.editing_session_id = None
                    st.session_state.editing_title = ""
                    st.rerun()
        else:
            label = f"💬 {session_item['title']}"
            cols = st.columns([0.7, 0.15, 0.15])
            with cols[0]:
                if st.button(
                    label, 
                    key=f"btn_{sid}", 
                    use_container_width=True, 
                    type="primary" if is_active else "secondary"
                ):
                    st.query_params["id"] = sid
                    st.rerun()
            with cols[1]:
                if st.button("✏️", key=f"edit_{sid}"):
                    st.session_state.editing_session_id = sid
                    st.session_state.editing_title = session_item['title']
                    st.rerun()
            with cols[2]:
                if st.button("🗑️", key=f"del_{sid}"):
                    if delete_session(sid):
                        st.rerun()

for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_styled_response(message["content"])
        else:
            st.markdown(message["content"])

if "temp_prompt" in st.session_state and st.session_state.temp_prompt:
    prompt = st.session_state.temp_prompt
    st.session_state.temp_prompt = None
else:
    prompt = st.chat_input("Ask a question or chat with the AI...")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    
    save_message(current_sid, "user", prompt)
    
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown('<div class="thinking-container"><div class="spinner"></div>Searching and thinking...</div>', unsafe_allow_html=True)
        
        full_response = ""
        display_text = ""
        word_buffer = ""
        is_first_chunk = True
        
        history = [{"role": m["role"], "content": m["content"]} for m in messages[-10:]]
        history.append({"role": "user", "content": prompt})
        accessible_files = list(st.session_state.processed_files.get(current_sid, set()))
        
        try:
            with requests.post(
                f"{BACKEND_URL}/chat/crag", 
                json={"query": prompt, "history": history, "accessible_files": accessible_files}, 
                stream=True, 
                proxies=proxies, 
                timeout=180
            ) as response:
                if response.status_code == 200:
                    for chunk in response.iter_content(chunk_size=1, decode_unicode=True):
                        if chunk:
                            full_response += chunk
                            word_buffer += chunk
                            
                            # Flush word-by-word on spaces, newlines, or punctuation for smooth streaming
                            if chunk in (' ', '\n', '\r', '.', ',', ':', ';', '!', '?', '-', ')'):
                                if is_first_chunk and word_buffer.strip():
                                    is_first_chunk = False
                                display_text += word_buffer
                                word_buffer = ""
                                placeholder.markdown(display_text + "▌")
                else:
                    full_response = f"Error: {response.text}"
        except Exception as e:
            full_response = f"Error fetching response: {e}"
        
        # Flush any remaining buffer
        if word_buffer:
            display_text += word_buffer
        
        placeholder.empty()
        render_styled_response(full_response)
        save_message(current_sid, "assistant", full_response)
        
    st.rerun()


