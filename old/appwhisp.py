
import torch
import whisper
import gradio as gr
from pathlib import Path
from pydub import AudioSegment
import tempfile

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model_name = "medium" #"large-v3" 
print(f"Loading Whisper model: {model_name}")
model = whisper.load_model(model_name, device=device)

def preprocess_audio(input_path: Path) -> Path:

    audio = AudioSegment.from_file(str(input_path))
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)

    target_dBFS = -20.0
    change_in_dBFS = target_dBFS - audio.dBFS
    audio = audio.apply_gain(change_in_dBFS)

    tmp_dir = tempfile.mkdtemp()
    clean_path = Path(tmp_dir) / "clean.wav"
    audio.export(str(clean_path), format="wav")
    return clean_path

def transcribe_audio_auto(audio_file):


    if audio_file is None:
        return "No audio received.", ""


    if isinstance(audio_file, dict):
        file_path = audio_file.get("name") or audio_file.get("path")
    else:
        file_path = audio_file

    if not file_path:
        return "Invalid audio input.", ""

    path = Path(file_path)
    if not path.exists():
        return f"File not found: {path}", ""

    status = "Processing..."
    print(f"Received audio: {path}")

    clean_path = preprocess_audio(path)
    print(f"Preprocessed audio saved to: {clean_path}")

    try:
        result = model.transcribe(
            str(clean_path),
            language="en",
            temperature=0.0,
        )
        text = result["text"]
        status = "Done"
    except Exception as e:
        text = ""
        status = f"Error: {e}"

    return status, text

with gr.Blocks() as demo:
    gr.Markdown("# Whisper Speech-to-Text (Auto Transcribe)")

    with gr.Row():
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Speak or upload; transcription runs automatically",
        )

    status_box = gr.Textbox(label="Status", value="Idle", interactive=False)
    output_text = gr.Textbox(label="Transcription")

    audio_input.change(
        fn=transcribe_audio_auto,
        inputs=audio_input,
        outputs=[status_box, output_text],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
