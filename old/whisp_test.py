import torch
import whisper 
from pathlib import Path
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
model_name = "small"
print(f"Loading Whisper model: {model_name}")
model = whisper.load_model(model_name, device=device)
audio_path = Path("../voice-agent.v2/test_data/patient_audio.wav")
print(f"Transcribing file: {audio_path}")
result = model.transcribe(str(audio_path), language="en")
print("\n--- TRANSCRIPTION ---")
print(result["text"])