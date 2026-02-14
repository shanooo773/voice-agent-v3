import base64
import io
import sys
import tempfile
from pathlib import Path
from typing import List, Literal, Optional

import torch
import whisper
import soundfile as sf
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pydub import AudioSegment
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# --------------------
# Import Dia2 from local checkout
# --------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DIA2_PACKAGE_PARENT = ROOT_DIR / "dia2"
DIA2_PACKAGE_DIR = DIA2_PACKAGE_PARENT / "dia2"
for _p in (DIA2_PACKAGE_PARENT, DIA2_PACKAGE_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.append(_ps)

from dia2 import Dia2, GenerationConfig, SamplingConfig  # type: ignore

# --------------------
# Devices
# --------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --------------------
# Whisper (ASR)
# --------------------
whisper_model_name = "medium"
print(f"Loading Whisper model: {whisper_model_name}")
# If you get CUDA OOM, consider forcing this to "cpu"
asr_model = whisper.load_model(whisper_model_name, device=device)

# --------------------
# LLM (Qwen2.5-1.5B-Instruct, 4-bit via bitsandbytes)
# --------------------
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

# --------------------
# Dia2 (TTS)
# --------------------
DEFAULT_DIA2_REPO = "nari-labs/Dia2-2B"
_dia2 = None


def get_dia2():
    global _dia2
    if _dia2 is None:
        print(f"Loading Dia2 TTS: {DEFAULT_DIA2_REPO} (GPU)")
        _dia2 = Dia2.from_repo(DEFAULT_DIA2_REPO, device="cuda", dtype="bfloat16")
        # If GPU OOM, switch to:
        # _dia2 = Dia2.from_repo(DEFAULT_DIA2_REPO, device="cpu", dtype="float32")
    return _dia2


def tts_with_dia2(text: str):
    """
    Text -> (sample_rate, waveform) via Dia2.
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


# --------------------
# Audio preprocessing
# --------------------
def preprocess_audio_bytes(audio_bytes: bytes, input_ext: str = "webm") -> Path:
    """
    Take raw audio bytes (e.g. from MediaRecorder webm/ogg),
    convert to mono 16kHz normalized WAV, return temp file path.
    """
    tmp_dir = tempfile.mkdtemp()
    input_path = Path(tmp_dir) / f"input.{input_ext}"
    with open(input_path, "wb") as f:
        f.write(audio_bytes)

    audio = AudioSegment.from_file(str(input_path))
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)

    target_dBFS = -20.0
    change_in_dBFS = target_dBFS - audio.dBFS
    audio = audio.apply_gain(change_in_dBFS)

    clean_path = Path(tmp_dir) / "clean.wav"
    audio.export(str(clean_path), format="wav")
    return clean_path


# --------------------
# Conversation + LLM
# --------------------
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


def generate_reply_from_messages(messages: List[Message]) -> str:
    """
    Build conversation prompt from all messages and generate reply.
    """
    system_prompt = (
        "You are a helpful voice assistant. "
    "Answer naturally, in 1–3 short sentences. "
    "Do not repeat the entire conversation. "
    "Do not say 'Assistant:' before your answer."
    )

    convo = ""
    for m in messages:
        role = "User" if m.role == "user" else "Assistant"
        convo += f"{role}: {m.content}\n"

    prompt = f"{system_prompt}\n\n{convo}Assistant:"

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


# --------------------
# FastAPI app
# --------------------
app = FastAPI(title="Voice Assistant Backend", version="0.1.0")

# CORS so your React app (running on another port/domain) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in production, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TurnResponse(BaseModel):
    user_text: str
    reply_text: str
    audio_wav_b64: str
    messages: List[Message]


@app.post("/turn", response_model=TurnResponse)
async def turn_endpoint(
    file: UploadFile = File(...),
    # optional: previous messages as JSON string; can be empty
    messages_json: Optional[str] = Form(default="[]"),
):
    """
    Full turn:
    - takes an audio file (e.g. from MediaRecorder)
    - transcribes with Whisper
    - gets reply from Qwen (using full conversation)
    - synthesizes with Dia2
    - returns user_text, reply_text, and base64 WAV audio + updated messages
    """
    # Read raw bytes
    audio_bytes = await file.read()

    # Preprocess (convert to WAV, mono, 16k)
    # Guess extension from content_type if we can
    input_ext = "webm"
    if file.content_type:
        if "wav" in file.content_type:
            input_ext = "wav"
        elif "ogg" in file.content_type:
            input_ext = "ogg"
        elif "mpeg" in file.content_type or "mp3" in file.content_type:
            input_ext = "mp3"

    clean_path = preprocess_audio_bytes(audio_bytes, input_ext=input_ext)

    # Whisper ASR
    asr_result = asr_model.transcribe(
        str(clean_path),
        language="en",
        temperature=0.0,
    )
    user_text = asr_result["text"].strip()
    if not user_text:
        raise ValueError("Could not understand audio")

    # Parse previous messages
    import json as _json

    try:
        prev_messages_raw = _json.loads(messages_json)
        prev_messages = [Message(**m) for m in prev_messages_raw]
    except Exception:
        prev_messages = []

    # Update conversation
    messages = prev_messages + [Message(role="user", content=user_text)]

    # LLM response
    reply_text = generate_reply_from_messages(messages)
    messages.append(Message(role="assistant", content=reply_text))

    # TTS
    tts_res = tts_with_dia2(reply_text)
    if tts_res is None:
        raise ValueError("TTS returned empty result")
    sr, wav = tts_res

    # Convert NumPy waveform to WAV bytes in-memory
    buf = io.BytesIO()
    # wav shape: (channels, samples) or (1, samples)
    # soundfile expects (samples, channels)
    if wav.ndim == 2 and wav.shape[0] <= 4:
        wav_to_write = wav.T
    else:
        wav_to_write = wav

    sf.write(buf, wav_to_write, sr, format="WAV")
    buf.seek(0)
    audio_bytes_out = buf.read()

    # Base64 for easy sending in JSON
    audio_b64 = base64.b64encode(audio_bytes_out).decode("utf-8")

    return TurnResponse(
        user_text=user_text,
        reply_text=reply_text,
        audio_wav_b64=audio_b64,
        messages=messages,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}