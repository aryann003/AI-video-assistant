# AI Video Assistant

Turn a YouTube video or a meeting recording into a transcript, a structured summary and a knowledge base you can ask questions about.

The assistant downloads or converts the audio, transcribes it locally with Whisper, analyses it with an LLM, and indexes the transcript so answers to your questions come only from what was actually said (Retrieval-Augmented Generation).

## Features

- **Flexible input:** a YouTube URL or a local audio/video file
- **Local transcription:** OpenAI Whisper runs on your machine, so no audio leaves it
- **Title and summary:** long transcripts are split into chunks, summarised separately, then combined
- **Meeting insights:** action items (task, owner, deadline), key decisions and open questions
- **Chat with the video (RAG):** questions are answered from the most relevant transcript passages, and the assistant says so when the answer is not in the transcript

## How it works

```
YouTube URL / local file
        │
        ▼
 utils/audio_processor.py   download (yt-dlp) → WAV 16 kHz mono → 10-minute chunks
        │
        ▼
 core/transcriber.py        Whisper transcribes each chunk → one transcript
        │
        ├──► core/summarize.py   title + chunked summary          (Groq LLM)
        ├──► core/extractor.py   action items, decisions, questions (Groq LLM)
        │
        ▼
 core/vector_store.py       split into 500-character chunks → embeddings → ChromaDB
        │
        ▼
 core/rag_engine.py         retrieve top 4 chunks → LLM answers using only that context
```

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Audio | yt-dlp, pydub, FFmpeg |
| Speech-to-text | OpenAI Whisper (local) |
| LLM orchestration | LangChain (LCEL) |
| LLM | Groq (`openai/gpt-oss-120b`) via `langchain-groq` |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local) |
| Vector database | ChromaDB |

## Project structure

```
AI-video-assistant/
├── main.py                 # command-line entry point and pipeline
├── core/
│   ├── transcriber.py      # Whisper model loading and transcription
│   ├── summarize.py        # title and summary generation
│   ├── extractor.py        # action items, decisions, open questions
│   ├── vector_store.py     # chunking, embeddings, ChromaDB
│   └── rag_engine.py       # retrieval-augmented question answering
├── utils/
│   └── audio_processor.py  # download, convert and chunk audio
├── requirements.txt
└── .env                    # your API key (not committed)
```

## Getting started

### Prerequisites

- Python 3.12
- [FFmpeg](https://ffmpeg.org/download.html) installed and available on your PATH
  - Windows: `winget install Gyan.FFmpeg`, then restart your terminal
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`
- A free [Groq API key](https://console.groq.com)

### Installation

```bash
git clone https://github.com/aryann003/AI-video-assistant.git
cd AI-video-assistant

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key
```

Optional: choose the Whisper model size (`tiny`, `base`, `small`, `medium`). The default is `small`.

```
WHISPER_MODEL=base
```

Smaller models are much faster on a CPU but a little less accurate.

## Usage

```bash
python main.py
```

1. Enter a YouTube URL or the path to a local audio/video file.
2. Wait for the pipeline to finish. Transcription is the slowest step on a CPU.
3. Read the title, summary, action items, key decisions and open questions.
4. Ask questions about the video in the chat prompt. Type `exit` to quit.

The Whisper and embedding models are downloaded automatically on the first run and cached afterwards.

## Notes and limitations

- **Speed:** Whisper on a CPU can take several minutes for long videos. A GPU or a smaller model speeds it up.
- **Rate limits:** the free Groq tier has request and token limits, and one video makes several LLM calls.
- **One video at a time:** the vector database is stored in `vector_db/` and shared between runs, so delete that folder before processing a new video if you want chat answers from that video only.
- **Grounded answers:** if something is not in the transcript, the assistant says it could not find it instead of guessing.

## Roadmap

- REST API for processing videos and chatting programmatically
- Timestamp citations in chat answers
- Structured (JSON) action items
- Separate vector collection per video

## Security

Never commit your `.env` file. It is listed in `.gitignore`.