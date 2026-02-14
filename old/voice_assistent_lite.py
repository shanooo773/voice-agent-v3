"""Lightweight version of voice assistant using tiny models for quick testing."""
import torch
import whisper
import gradio as gr
from pathlib import Path
from pydub import AudioSegment
import tempfile

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    SpeechT5Processor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
)
from datasets import load_dataset

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Use tiny models for faster startup
whisper_model_name = "tiny"  # Lightweight Whisper model
print(f"Loading Whisper model: {whisper_model_name}")
asr_model = whisper.load_model(whisper_model_name, device=device)

# Use smaller LLM
LLM_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
print(f"Loading LLM: {LLM_NAME}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

try:
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_NAME,
        quantization_config=bnb_config,
        device_map="auto" if device == "cuda" else "cpu",
    )
    print(f"✓ LLM loaded successfully")
except Exception as e:
    print(f"Could not load quantized LLM: {e}, falling back to full precision")
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_NAME,
        device_map="auto" if device == "cuda" else "cpu",
    )

# SpeechT5 TTS initialization
print("Loading SpeechT5 TTS models...")
tts_processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
tts_model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(device)
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)

# Load speaker embeddings
try:
    embeddings_dataset = load_dataset(
        "Matthijs/cmu-arctic-xvectors",
        split="validation",
        trust_remote_code=True,
    )
    speaker_embeddings = torch.tensor(
        embeddings_dataset[7306]["xvector"]
    ).unsqueeze(0).to(device)
    print("Loaded speaker embeddings")
except Exception as e:
    print(f"Could not load speaker embeddings: {e}, using random")
    speaker_embeddings = torch.randn(1, 512).to(device)

print("✓ All models loaded successfully!")


def tts_with_speecht5(text: str):
    """Generate speech using SpeechT5 TTS."""
    if not text.strip():
        return None

    # Process text
    inputs = tts_processor(text=text, return_tensors="pt").to(device)

    # Generate speech
    with torch.no_grad():
        speech = tts_model.generate_speech(
            inputs["input_ids"],
            speaker_embeddings,
            vocoder=vocoder
        )

    # Return at 16kHz (SpeechT5 output rate)
    return 16000, speech.cpu().numpy()


def preprocess_audio(input_path: Path) -> Path:
    """Normalize audio to 16kHz, mono, and consistent loudness."""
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


def generate_reply(user_text: str) -> str:
    """Generate reply using small LLM."""
    system_prompt = (
        "You are a helpful assistant. "
        "Answer the user's question directly and clearly in a few sentences. "
        "Do not use emojis, hashtags, or social-media style language. "
        "Be concise."
    )

    prompt = f"{system_prompt}\n\nUser: {user_text}\nAssistant:"

    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output[0], skip_special_tokens=True)

    if "Assistant:" in full_text:
        reply = full_text.split("Assistant:", 1)[-1].strip()
    else:
        reply = full_text.strip()

    return reply


def handle_voice_chat(audio_file, messages):
    """Handle voice input, generate response, and synthesize speech."""
    if messages is None:
        messages = []

    assistant_audio = None

    if audio_file is None:
        return messages, "No audio received.", assistant_audio

    if isinstance(audio_file, dict):
        file_path = audio_file.get("name") or audio_file.get("path")
    else:
        file_path = audio_file

    if not file_path:
        return messages, "Invalid audio input.", assistant_audio

    path = Path(file_path)
    if not path.exists():
        return messages, f"File not found: {path}", assistant_audio

    status = "Transcribing..."
    print(f"Received audio: {path}")

    clean_path = preprocess_audio(path)
    print(f"Preprocessed audio saved to: {clean_path}")

    try:
        asr_result = asr_model.transcribe(
            str(clean_path),
            language="en",
            temperature=0.0,
        )
        user_text = asr_result["text"].strip()
    except Exception as e:
        return messages, f"ASR error: {e}", assistant_audio

    if not user_text:
        return messages, "Could not understand audio.", assistant_audio

    print(f"User text: {user_text}")
    status = "Generating response..."

    messages.append({"role": "user", "content": user_text})

    try:
        reply = generate_reply(user_text)
    except Exception as e:
        return messages, f"LLM error: {e}", assistant_audio

    messages.append({"role": "assistant", "content": reply})
    status = "Generating speech..."

    try:
        audio_res = tts_with_speecht5(reply)
        if audio_res is not None:
            assistant_audio = audio_res 
        status = "Done"
    except Exception as e:
        status = f"TTS error: {e}"

    return messages, status, assistant_audio


with gr.Blocks() as demo:
    gr.Markdown("# Voice Assistant: Whisper + TinyLlama + SpeechT5 (Lightweight)")

    with gr.Row():
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Speak or upload audio, then click 'Send Voice Message'",
        )

    status_box = gr.Textbox(label="Status", value="Idle", interactive=False)

    chat = gr.Chatbot(label="Conversation", height=400)
    assistant_audio = gr.Audio(label="Assistant Voice", interactive=False)

    submit_btn = gr.Button("Send Voice Message")

    submit_btn.click(
        fn=handle_voice_chat,
        inputs=[audio_input, chat],
        outputs=[chat, status_box, assistant_audio],
    )

if __name__ == "__main__":
    print("Starting Gradio app on http://0.0.0.0:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
