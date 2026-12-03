from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import get_actionable_items, get_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_questions

load_dotenv()


def run_pipeline(source: str):
    print("Starting AI Video Assistant")

    chunks = process_input(source)

    transcript = transcribe_all(chunks)
    print(f"Raw transcription (first 300 characters): {transcript[:300]}")

    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = get_actionable_items(transcript)
    decisions = get_decisions(transcript)
    questions = extract_questions(transcript)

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