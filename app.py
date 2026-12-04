import os
import threading

import streamlit as st

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide")

# main.py imports PyTorch, Whisper and LangChain, so the first load is slow.
# main.py also calls load_dotenv(), so GROQ_API_KEY is read from .env.
with st.spinner("Loading models and libraries... the first load can take a minute."):
    from main import run_pipeline
    from core.vector_store import load_vector_store

UPLOAD_DIR = os.path.join("downloads", "uploads")
ALLOWED_TYPES = ["mp3", "wav", "m4a", "aac", "ogg", "flac", "mp4", "mkv", "mov", "webm", "avi"]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
@st.cache_resource
def get_lock():
    """One lock shared by every browser tab, so only one video is processed at a time."""
    return threading.Lock()


def reset_vector_collection():
    """Delete the previous video's chunks so chat answers never mix two videos."""
    if os.path.isdir("vector_db"):
        try:
            load_vector_store().delete_collection()
        except Exception:
            pass


def save_upload(uploaded_file) -> str:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
st.session_state.setdefault("result", None)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("processing", False)
st.session_state.setdefault("error", None)

processing = st.session_state.processing


# ----------------------------------------------------------------------------
# Sidebar: input
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("🎬 AI Video Assistant")
    st.caption("Transcribe, summarise and chat with any video or meeting recording.")

    mode = st.radio("Input type", ["YouTube URL", "Upload file"], horizontal=True, disabled=processing)

    url = ""
    uploaded = None
    if mode == "YouTube URL":
        url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            disabled=processing,
        ).strip()
    else:
        uploaded = st.file_uploader("Audio or video file", type=ALLOWED_TYPES, disabled=processing)

    ready = bool(url) if mode == "YouTube URL" else uploaded is not None
    process = st.button(
        "Processing..." if processing else "Process",
        type="primary",
        use_container_width=True,
        disabled=(not ready) or processing,
    )

    st.divider()
    st.caption(
        "Pipeline: yt-dlp → Whisper (local) → Groq LLM → ChromaDB + "
        "sentence-transformers → RAG chat"
    )


# ----------------------------------------------------------------------------
# Start a job: set the flag and rerun so the button shows as disabled
# ----------------------------------------------------------------------------
if process and not processing:
    st.session_state.processing = True
    st.session_state.error = None
    st.rerun()


# ----------------------------------------------------------------------------
# Run the pipeline (only while the processing flag is set)
# ----------------------------------------------------------------------------
if processing:
    lock = get_lock()

    if not os.getenv("GROQ_API_KEY"):
        st.session_state.error = "GROQ_API_KEY is missing. Add it to your .env file and restart the app."
        st.session_state.processing = False
        st.rerun()

    if not lock.acquire(blocking=False):
        st.session_state.error = (
            "Another video is already being processed. Please wait for it to finish."
        )
        st.session_state.processing = False
        st.rerun()

    try:
        with st.status(
            "Processing... Whisper runs on CPU, so long videos can take several minutes. "
            "Please don't click again.",
            expanded=True,
        ) as status:
            st.write("Downloading and chunking audio, transcribing, analysing and indexing...")
            reset_vector_collection()
            source = url if mode == "YouTube URL" else save_upload(uploaded)
            result = run_pipeline(source)
            status.update(label="Done", state="complete", expanded=False)
        st.session_state.result = result
        st.session_state.messages = []
    except Exception as e:
        st.session_state.error = f"Processing failed: {e}"
    finally:
        lock.release()
        st.session_state.processing = False

    st.rerun()  # re-enable the button and show the result or the error


# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
if st.session_state.error:
    st.error(st.session_state.error)

result = st.session_state.result

if result is None:
    st.title("🎬 AI Video Assistant")
    st.write("Turn any video or meeting recording into something you can read, search and talk to.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Add a source**\n\nPaste a YouTube URL or upload an audio/video file in the sidebar.")
    c2.markdown("**2. Get insights**\n\nA title, summary, action items, decisions and open questions.")
    c3.markdown("**3. Ask questions**\n\nChat with the transcript. Answers come only from what was said.")
else:
    st.header(result["title"])

    words = len(result["transcript"].split())
    m1, m2 = st.columns(2)
    m1.metric("Transcript length", f"{words:,} words")
    m2.metric("Approx. reading time", f"{max(1, words // 200)} min")

    tab_summary, tab_actions, tab_decisions, tab_questions, tab_transcript, tab_chat = st.tabs(
        ["Summary", "Action items", "Key decisions", "Open questions", "Transcript", "Chat"]
    )

    with tab_summary:
        st.markdown(result["summary"])
        st.download_button("Download summary", result["summary"], file_name="summary.md")

    with tab_actions:
        st.markdown(result["action_items"])

    with tab_decisions:
        st.markdown(result["key_decisions"])

    with tab_questions:
        st.markdown(result["open_questions"])

    with tab_transcript:
        st.text_area("Full transcript", result["transcript"], height=400)
        st.download_button("Download transcript", result["transcript"], file_name="transcript.txt")

    with tab_chat:
        st.caption("Answers are generated only from the transcript of this video.")
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        question = st.chat_input("Ask something about the video...")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = result["rag_chain"].invoke(question)
                    except Exception as e:
                        answer = f"Sorry, something went wrong: {e}"
                st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})