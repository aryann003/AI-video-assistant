import os
from faster_whisper import WhisperModel

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None


def load_model():
    global _model
    if _model is None:
        print("loading model ...")
        _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        print("whisper model loaded successfully")
    return _model


def transcribe_chunk(chunk_path: str, translate: bool = False) -> str:
    model = load_model()
    task = "translate" if translate else "transcribe"
    segments, _ = model.transcribe(chunk_path, task=task)
    return " ".join(segment.text.strip() for segment in segments)


def transcribe_all(chunks: list, translate: bool = False):
    full_transcript = ""
    for chunk in chunks:
        full_transcript += transcribe_chunk(chunk, translate=translate) + " "

    print("Transcription completed")
    return full_transcript