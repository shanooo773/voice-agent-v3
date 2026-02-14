import torch
import whisper
import gradio as gr
from pathlib import Path
from pydub import AudioSegment
import tempfile
import sys

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
DIA2_PACKAGE_PARENT = ROOT_DIR / "dia2"
DIA2_PACKAGE_DIR = DIA2_PACKAGE_PARENT / "dia2"
for _p in (DIA2_PACKAGE_PARENT, DIA2_PACKAGE_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.append(_ps)

from dia2 import Dia2, GenerationConfig, SamplingConfig

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

whisper_model_name = "medium"
print(f"Loading Whisper model: {whisper_model_name}")
asr_model = whisper.load_model(whisper_model_name, device=device)

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"Loading LLM: {LLM_NAME}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_NAME,
    quantization_config=bnb_config,
    device_map="cuda" if device == "cuda" else "cpu",
)

DEFAULT_DIA2_REPO = "nari-labs/Dia2-2B"
_dia2 = None


def get_dia2():
    global _dia2
    if _dia2 is None:
       
        print(f"Loading Dia2 TTS: {DEFAULT_DIA2_REPO} (GPU)")
        _dia2 = Dia2.from_repo(DEFAULT_DIA2_REPO, device="cuda", dtype="bfloat16")
    return _dia2


def tts_with_dia2(text: str):
    """
    Text -> (sample_rate, waveform) for Gradio Audio via Dia2.
    """
    if not text.strip():
        return None

    dia = get_dia2()
    script = f"[S1] {text}"

    config = GenerationConfig(
        cfg_scale=6.0,
        text=SamplingConfig(temperature=0.6, top_k=50),
        audio=SamplingConfig(temperature=0.8, top_k=50),
        use_cuda_graph=True,
    )

    result = dia.generate(
        script,
        config=config,
        output_wav=None,
        verbose=False,
        prefix_speaker_1=None,
        prefix_speaker_2=None,
        include_prefix=False,
    )

    sr = result.sample_rate
    wav = result.waveform.detach().cpu().numpy()
    return sr, wav


def preprocess_audio(input_path: Path) -> Path:
    """
    Use pydub to convert to mono, 16kHz, normalized WAV.
    Returns path to cleaned file.
    """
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
            max_new_tokens=160,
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
    """
    audio_file: from Gradio Audio (filepath or dict)
    messages: list of {"role": ..., "content": ...}
    Returns: (updated_messages, status, assistant_audio)
    assistant_audio: (sample_rate, waveform) or None
    """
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
        audio_res = tts_with_dia2(reply)
        if audio_res is not None:
            assistant_audio = audio_res  # (sr, wav)
        status = "Done"
    except Exception as e:
        status = f"TTS error: {e}"

    return messages, status, assistant_audio


with gr.Blocks() as demo:
    gr.Markdown("# Voice Assistant: Whisper + Qwen + Dia2")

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
    demo.launch(server_name="0.0.0.0", server_port=7860,share=True,)