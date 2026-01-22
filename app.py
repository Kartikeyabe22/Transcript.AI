import os
import json
import uuid
import time
import shutil

import numpy as np
import sounddevice as sd
import streamlit as st

from faster_whisper import WhisperModel

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# ==================================================
# STREAMLIT CONFIG
# ==================================================
st.set_page_config(page_title="TranscriptAI", layout="wide")
st.markdown("""
<style>
/* ====== Sidebar Background ====== */
section[data-testid="stSidebar"] {
    background: #0b0f14 !important;
    border-right: 1px solid #1f2937 !important;
}

/* Sidebar content padding */
section[data-testid="stSidebar"] > div {
    padding-top: 1rem !important;
}

/* Sidebar headings */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div {
    color: #e5e7eb !important;
}

/* Divider line inside sidebar */
section[data-testid="stSidebar"] hr {
    border-color: #1f2937 !important;
}

/* ====== Buttons Style in Sidebar ====== */
section[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    background: #111827 !important;
    color: #e5e7eb !important;
    border: 1px solid #1f2937 !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease-in-out !important;
}

/* Hover effect */
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #0b1220 !important;
    border-color: #374151 !important;
    transform: translateY(-1px) !important;
}

/* Focus */
section[data-testid="stSidebar"] .stButton > button:focus {
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.25) !important;
}

/* ====== Icon Buttons (📄 📝 🗑️) ====== */
section[data-testid="stSidebar"] button[kind="secondary"] {
    background: transparent !important;  /* ✅ no box background */
    border: none !important;            /* ✅ remove boundary */
    color: #e5e7eb !important;

    padding: 6px 0px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    min-width: 42px !important;

    transition: all 0.15s ease-in-out !important;
}


/* Make icon buttons feel clickable */
section[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background: #111827 !important;
    border-color: #374151 !important;
    transform: scale(1.03) !important;
}

/* Reduce spacing between columns in each meeting row */
section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] {
    gap: 6px !important;
}

/* Hide Streamlit default "Running..." footer in sidebar */
section[data-testid="stSidebar"] footer {
    visibility: hidden !important;
}
</style>
""", unsafe_allow_html=True)



# ==================================================
# PATHS
# ==================================================
BASE_DIR = os.path.abspath(".")
MEETINGS_DIR = os.path.join(BASE_DIR, "meetings_meta")
VECTOR_DIR = os.path.join(BASE_DIR, "vector_db")

# ✅ NEW: store chat histories permanently
CHATS_DIR = os.path.join(BASE_DIR, "chats")

os.makedirs(MEETINGS_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)
os.makedirs(CHATS_DIR, exist_ok=True)


# ==================================================
# LLM (GROQ)
# ==================================================
@st.cache_resource
def get_llm():
    # ✅ you told me to keep api in code (remove before git)
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.1-8b-instant",
        temperature=0
    )

llm = get_llm()


# ==================================================
# EMBEDDINGS
# ==================================================
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = get_embeddings()


# ==================================================
# WHISPER MODEL (OFFLINE)
# ==================================================
SAMPLE_RATE = 16000
CHUNK_SECONDS = 4
MODEL_SIZE = "small"

@st.cache_resource
def get_whisper_model():
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

whisper_model = get_whisper_model()


# ==================================================
# CHAT HISTORY FILE HELPERS ✅ (PERSIST AFTER REFRESH)
# ==================================================
def chat_path(meeting_id):
    return os.path.join(CHATS_DIR, f"{meeting_id}.json")

def load_chat_history(meeting_id):
    path = chat_path(meeting_id)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return []
    return []

def save_chat_history(meeting_id, messages):
    with open(chat_path(meeting_id), "w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2)


# ==================================================
# MEMORY STORE (IN-RUNTIME)
# ==================================================
if "memory_store" not in st.session_state:
    st.session_state.memory_store = {}

def get_session_history(session_id):
    """
    ✅ Loads history from disk if available.
    ✅ Keeps it in session_state for fast usage.
    """
    if session_id not in st.session_state.memory_store:
        history = ChatMessageHistory()

        old_msgs = load_chat_history(session_id)
        for m in old_msgs:
            if m.get("role") == "user":
                history.add_user_message(m.get("content", ""))
            else:
                history.add_ai_message(m.get("content", ""))

        st.session_state.memory_store[session_id] = history

    return st.session_state.memory_store[session_id]


# ==================================================
# MEETING FILE HELPERS
# ==================================================
def meeting_path(meeting_id):
    return os.path.join(MEETINGS_DIR, f"{meeting_id}.json")

@st.cache_data
def load_meetings():
    meetings = []
    for file in os.listdir(MEETINGS_DIR):
        path = os.path.join(MEETINGS_DIR, file)
        if file.endswith(".json") and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    meetings.append(json.load(f))
            except Exception:
                pass

    meetings.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return meetings

def save_meeting(meeting):
    with open(meeting_path(meeting["id"]), "w", encoding="utf-8") as f:
        json.dump(meeting, f, indent=2)

    st.cache_data.clear()

def delete_meeting(meeting_id):
    meta = meeting_path(meeting_id)
    vec = os.path.join(VECTOR_DIR, meeting_id)
    chat_file = chat_path(meeting_id)

    if os.path.exists(meta):
        os.remove(meta)

    if os.path.exists(vec):
        shutil.rmtree(vec, ignore_errors=True)

    # ✅ delete chat history file too
    if os.path.exists(chat_file):
        os.remove(chat_file)

    # ✅ clear memory too
    if meeting_id in st.session_state.memory_store:
        del st.session_state.memory_store[meeting_id]

    st.cache_data.clear()


# ==================================================
# SESSION DEFAULTS
# ==================================================
if "current_meeting_id" not in st.session_state:
    st.session_state.current_meeting_id = None

if "view_mode" not in st.session_state:
    st.session_state.view_mode = "chat"  # chat | transcript | notes | new

# Audio state
if "audio_chunks" not in st.session_state:
    st.session_state.audio_chunks = []

if "is_recording" not in st.session_state:
    st.session_state.is_recording = False

if "draft_transcript" not in st.session_state:
    st.session_state.draft_transcript = ""


# ==================================================
# AUDIO HELPERS
# ==================================================
def record_one_chunk():
    audio = sd.rec(
        int(CHUNK_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    return audio.flatten()

def transcribe_chunks_to_text(chunks):
    if len(chunks) == 0:
        return ""

    full_audio = np.concatenate(chunks)

    segments, info = whisper_model.transcribe(
        full_audio,
        language=None,
        beam_size=5
    )

    text = ""
    for seg in segments:
        text += seg.text

    return text.strip()


# ==================================================
# SIDEBAR (CHATGPT STYLE LIST)
# ==================================================
st.sidebar.markdown("<h1 style='text-align:center; margin-bottom:10px;'>📂 Meetings</h2>", unsafe_allow_html=True)


def new_meeting_callback():
    st.session_state.current_meeting_id = None
    st.session_state.view_mode = "new"
    st.session_state.audio_chunks = []
    st.session_state.is_recording = False
    st.session_state.draft_transcript = ""

st.sidebar.button("➕ New Meeting", use_container_width=True, on_click=new_meeting_callback)

st.sidebar.divider()

meetings = load_meetings()
meeting_by_id = {m["id"]: m for m in meetings}

if len(meetings) == 0:
    st.sidebar.info("No meetings yet. Create one!")
else:
    for m in meetings:
        row = st.sidebar.columns([6, 1, 1, 1])

        def make_chat_callback(mid):
            def callback():
                st.session_state.current_meeting_id = mid
                st.session_state.view_mode = "chat"
            return callback

        def make_transcript_callback(mid):
            def callback():
                st.session_state.current_meeting_id = mid
                st.session_state.view_mode = "transcript"
            return callback

        def make_notes_callback(mid):
            def callback():
                st.session_state.current_meeting_id = mid
                st.session_state.view_mode = "notes"
            return callback

        def make_delete_callback(mid):
            def callback():
                delete_meeting(mid)
                st.session_state.current_meeting_id = None
                st.session_state.view_mode = "new"
            return callback

        row[0].button(
            m["title"],
            key=f"open_{m['id']}",
            use_container_width=True,
            on_click=make_chat_callback(m["id"])
        )
        row[1].button("📄", key=f"trans_{m['id']}", on_click=make_transcript_callback(m["id"]))
        row[2].button("📝", key=f"notes_{m['id']}", on_click=make_notes_callback(m["id"]))
        row[3].button("🧹", key=f"del_{m['id']}", on_click=make_delete_callback(m["id"]))


# ==================================================
# TITLE
# ==================================================
st.markdown("<h2 style='text-align:center;'>TranscriptAI</h2>", unsafe_allow_html=True)
st.divider()


# ==================================================
# NEW MEETING PAGE (VOICE → TEXT)
# ==================================================
if st.session_state.current_meeting_id is None:

    st.subheader("➕ Create New Meeting ")

    title = st.text_input("Meeting title", placeholder="Example: Meeting1, Client Call...")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🎙️ Start Recording", use_container_width=True):
            st.session_state.audio_chunks = []
            st.session_state.draft_transcript = ""
            st.session_state.is_recording = True

    with col2:
        if st.button("🛑 Stop & Transcribe", use_container_width=True):
            st.session_state.is_recording = False
            st.info("⏳ Transcribing full audio...")
            st.session_state.draft_transcript = transcribe_chunks_to_text(st.session_state.audio_chunks)

            if st.session_state.draft_transcript.strip():
                st.success("✅ Transcript ready!")
            else:
                st.warning("⚠️ No speech detected. Try speaking louder / closer to mic.")

    with col3:
        if st.button("🧹 Reset", use_container_width=True):
            st.session_state.audio_chunks = []
            st.session_state.draft_transcript = ""
            st.session_state.is_recording = False
            st.rerun()

    st.divider()

    if st.session_state.is_recording:
        st.warning("🎙️ Recording... keep speaking (records every 4 seconds)")
        chunk = record_one_chunk()
        st.session_state.audio_chunks.append(chunk)

        st.write(f"✅ Chunks recorded: {len(st.session_state.audio_chunks)}")
        st.caption("Click **Stop & Transcribe** when finished.")
        st.rerun()

    st.markdown("### 📝 Transcript Preview (Editable)")
    transcript = st.text_area("", value=st.session_state.draft_transcript, height=300)

    def save_meeting_callback():
        if not title.strip():
            st.error("Title required.")
            return

        if not transcript.strip():
            st.error("Transcript required. Record and transcribe first.")
            return

        meeting_id = str(uuid.uuid4())

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = splitter.create_documents([transcript])

        Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=os.path.join(VECTOR_DIR, meeting_id)
        )

        save_meeting({
            "id": meeting_id,
            "title": title.strip(),
            "transcript": transcript,
            "created_at": int(time.time())
        })

        st.success("✅ Meeting saved!")

        st.session_state.current_meeting_id = meeting_id
        st.session_state.view_mode = "chat"

    st.button("💾 Save Meeting", use_container_width=True, on_click=save_meeting_callback)
    st.stop()


# ==================================================
# LOAD MEETING
# ==================================================
meeting_id = st.session_state.current_meeting_id

if meeting_id not in meeting_by_id:
    st.warning("Meeting not found. Please select another.")
    st.stop()

meeting = meeting_by_id[meeting_id]


# ==================================================
# LOAD VECTOR DB (CACHED)
# ==================================================
@st.cache_resource
def get_vectorstore(meeting_id):
    return Chroma(
        persist_directory=os.path.join(VECTOR_DIR, meeting_id),
        embedding_function=embeddings
    )

vectorstore = get_vectorstore(meeting_id)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# ==================================================
# PROMPTS + CHAINS (RAG + MEMORY)
# ==================================================
qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are TranscriptAI.\n"
     "Use ALL three sources when answering:\n"
     "1) Meeting context (transcript chunks) for what was discussed in the meeting.\n"
     "2) Chat history for follow-up questions, continuity, and what the user already asked.\n"
     "3) General knowledge for best practices, explanations, examples, and guidance.\n\n"
     "Rules:\n"
     "- If you are stating something that happened in the meeting, it MUST come from meeting context.\n"
     "- If it is not present in the meeting context, say clearly: 'Not found in transcript' and then give a general answer.\n"
     "- Be concise, accurate, and helpful."
    ),
    ("system", "Meeting context:\n\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])


doc_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(retriever, doc_chain)

chat_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)


# ==================================================
# MAIN VIEW MODES
# ==================================================
st.subheader(f"📌 {meeting['title']}")

# Transcript view
if st.session_state.view_mode == "transcript":
    st.markdown("### 📄 Transcript")
    st.text_area("", meeting["transcript"], height=450)
    st.stop()

# Notes view
if st.session_state.view_mode == "notes":
    st.markdown("### 📝 Meeting Notes")

    notes_prompt = f"""
Create concise, crisp bullet meeting notes ONLY based on transcript.
No extra info, no hallucinations.

Transcript:
{meeting['transcript']}
"""
    with st.spinner("Generating notes..."):
        notes = llm.invoke(notes_prompt).content

    st.write(notes)
    st.stop()

# Chat view
st.markdown("### 💬 Chat")

history = get_session_history(meeting_id)

for msg in history.messages:
    role = "user" if msg.type == "human" else "assistant"
    st.chat_message(role).write(msg.content)

query = st.chat_input("Ask anything about this meeting...")

if query:
    with st.spinner("Thinking..."):
        chat_chain.invoke(
            {"input": query},
            config={"configurable": {"session_id": meeting_id}}
        )

    # ✅ Save chat history so it persists after refresh
    history = get_session_history(meeting_id)
    to_save = []
    for msg in history.messages:
        role = "user" if msg.type == "human" else "assistant"
        to_save.append({"role": role, "content": msg.content})

    save_chat_history(meeting_id, to_save)

    st.rerun()
