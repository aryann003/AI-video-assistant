from utils.audio_processor import process_input
from core.transcriber import transcribe_all

source = "https://www.youtube.com/watch?v=JoF0Z7nVSrA"
chunks = process_input(source)
print(transcribe_all(chunks))
