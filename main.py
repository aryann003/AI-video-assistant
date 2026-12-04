import hashlib
import os

from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import get_actionable_items, get_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_questions
from core.vector_store import load_vector_store

load_dotenv()

CACHE_DIR = "downloads"


def get_transcript(source: str) -> str:
    """Return the transcript, reusing a saved copy if this source was already processed."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.md5(source.encode()).hexdigest()
    cache_path = os.path.join(CACHE_DIR, f"{key}.txt")

    if os.path.exists(cache_path):
        print("Using cached transcript.")
        with open(cache_path, encoding="utf-8") as f:
            return f.read()

    chunks = process_input(source)
    transcript = transcribe_all(chunks)
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(transcript)
    return transcript


def reset_vector_collection():
    """Clear old chunks so reruns and new videos don't mix in the vector store."""
    if os.path.isdir("vector_db"):
        try:
            load_vector_store().delete_collection()
        except Exception:
            pass


def run_pipeline(source: str):
    print("Starting AI Video Assistant")

    transcript = get_transcript(source)
    print(f"Raw transcription (first 300 characters): {transcript[:300]}")

    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = get_actionable_items(transcript)
    decisions = get_decisions(transcript)
    questions = extract_questions(transcript)

    reset_vector_collection()
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    source = input("Enter YouTube URL or local file path: ").strip()
    result = run_pipeline(source)

    print("\nTITLE:", result["title"])
    print("\nSUMMARY:\n", result["summary"])
    print("\nACTION ITEMS:\n", result["action_items"])
    print("\nKEY DECISIONS:\n", result["key_decisions"])
    print("\nOPEN QUESTIONS:\n", result["open_questions"])

    # Phase 2 — Chat with your meeting via RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_questions(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")