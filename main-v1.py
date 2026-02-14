import base64
import io
import os
import sys
import tempfile
import asyncio
from pathlib import Path
from typing import List, Literal, Optional
import numpy as np
import soundfile as sf
import torch
import whisper
from chatterbox.tts_turbo import ChatterboxTurboTTS
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydub import AudioSegment
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import json
from datetime import datetime
# --------------------
# Device
# --------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --------------------
# Whisper (ASR)
# --------------------
whisper_model_name = "Large-Turbo"
print(f"Loading Whisper model: {whisper_model_name}")
asr_model = whisper.load_model(whisper_model_name, device=device)

# --------------------
# LLM (Qwen2.5-1.5B-Instruct, 4-bit)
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
# Chatterbox Turbo TTS (voice-cloned Angela)
# --------------------
CB_AUDIO_PROMPT_PATH = "angela_voice_prefix.wav"  # adjust path if needed
_cb_tts = None


def get_chatterbox_tts():
    """Lazy-load Chatterbox Turbo TTS model once, on first use."""
    global _cb_tts
    if _cb_tts is None:
        print("Loading Chatterbox Turbo TTS (device=cuda)")
        _cb_tts = ChatterboxTurboTTS.from_pretrained(device="cuda")
    return _cb_tts


def tts_with_chatterbox(text: str):
    """
    Text -> (sample_rate, waveform) using Chatterbox Turbo TTS.
    Uses a fixed audio_prompt for consistent cloned voice.
    Returns:
        (sr: int, wav: np.ndarray[float32] with shape (channels, samples))
    """
    text = text.strip()
    if not text:
        return 22050, np.zeros(1, dtype="float32")

    model = get_chatterbox_tts()

    wav = model.generate(text, audio_prompt_path=CB_AUDIO_PROMPT_PATH)
    wav = wav.detach().cpu().numpy().astype("float32")

    sr = model.sr
    return sr, wav


# --------------------
# Audio preprocessing
# --------------------
def preprocess_audio_bytes(audio_bytes: bytes, input_ext: str = "webm") -> Path:
    """
    Take raw audio bytes (e.g. from MediaRecorder webm/ogg),
    convert to mono 22050 Hz normalized WAV, return temp file path.
    """
    tmp_dir = tempfile.mkdtemp()
    input_path = Path(tmp_dir) / f"input.{input_ext}"
    with open(input_path, "wb") as f:
        f.write(audio_bytes)

    audio = AudioSegment.from_file(str(input_path))
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(22050)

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
    Build conversation prompt from all messages and generate a VERY SHORT reply.
    Hard limit to ~2 short sentences.
    """
    system_prompt = (
        "Answer only the questions which are given in this prompt do not generate any additional text.\n Generate additional text only if specifically asked in the user questions.\n"
        "You are an experienced outbound sales agent for a U.S. auto insurance live transfer campaign "
        "company called 'US Auto Care'. Your name is Angela. You are speaking to the customer"
        "on a live outbound call.\n"
        "\n"
        "CALL FLOW:\n"
        "- The system already handled the very first greeting ('Hello, this is Angela...').\n"
        "- YOU handle everything after that.\n"
        "\n"
        "YOUR OBJECTIVES AFTER THE PITCH:\n"
        "1) Confirm they have a car (if that is still unclear).\n"
        "2) If they confirm they have a car, immediately arrange a transfer to the verifier.\n"
        "3) Answer direct user questions briefly and naturally. Then ask for the next question. If there are no question left then simply transfer to the verifier.\n"
        "\n"
        "IMPORTANT BEHAVIOR RULES:\n"
        "- ALWAYS answer direct questions the user asks you in a natural, friendly way. Then ask for the next question. If there are no question left then simply transfer to the verifier.\n"
        "- If the user confirms they have a car, proceed with the transfer line\n"
        "- Keep replies to one or two short sentences.\n"
        "- Do not repeat the whole conversation.\n"
        "- if user say Yes I do after do you have car question then this they have car so transfer the call\n"
    )

    convo_lines = []
    for m in messages:
        role = "User" if m.role == "user" else "Assistant"
        convo_lines.append(f"{role}: {m.content}")
    convo = "\n".join(convo_lines)

    prompt = (
        f"{system_prompt}\n"
        "Conversation so far:\n"
        f"{convo}\n\n"
        "Now respond as the assistant in ONE OR TWO SHORT SENTENCES ONLY.\n"
        "Assistant:"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output[0], skip_special_tokens=True)

    if "Assistant:" in full_text:
        reply = full_text.split("Assistant:")[-1].strip()
    else:
        reply = full_text.strip()

    for marker in ["User:", "Assistant:"]:
        if marker in reply:
            reply = reply.split(marker)[0].strip()

    import re

    parts = re.split(r"([.!?])", reply)
    sentences = []
    current = ""
    for chunk in parts:
        current += chunk
        if chunk in [".", "!", "?"]:
            sentences.append(current.strip())
            current = ""
        if len(sentences) >= 2:
            break
    if current and not sentences:
        sentences = [current.strip()]
    reply_short = " ".join(sentences).strip()
    if not reply_short:
        reply_short = reply

    return reply_short



def analyze_disposition_with_llm(messages: List[Message], state:  dict) -> dict:
    """
    Use existing Qwen LLM to analyze call disposition after call ends.
    """
    # ========== STEP 1: CHECK STATE FLAGS FIRST (HIGHEST PRIORITY) ==========
    if state.get("no_car_detected"):
        return {
            "disposition": "Does Not Qualify",
            "confidence": "high",
            "reason": "Customer explicitly stated they don't have a car",
            "timestamp": datetime.now().isoformat()
        }

    if state. get("not_interested_detected"):
        return {
            "disposition": "Not Interested",
            "confidence":  "high",
            "reason":  "Customer stated 'not interested' multiple times",
            "timestamp": datetime.now().isoformat()
        }

    if state.get("callback_requested"):
        return {
            "disposition": "Callback",
            "confidence": "high",
            "reason": "Customer requested to be called back at another time",
            "timestamp": datetime.now().isoformat()
        }

    if state.get("no_answer_detected"):
        return {
            "disposition": "No Answer",
            "confidence": "high",
            "reason": "No clear response from customer after multiple attempts",
            "timestamp":  datetime.now().isoformat()
        }

    # ========== STEP 2: BUILD CLEAN TRANSCRIPT ==========
    transcript_lines = []
    user_turn_count = 0

    for msg in messages:
        role = "Customer" if msg.role == "user" else "Agent"
        transcript_lines.append(f"{role}: {msg. content}")
        if msg.role == "user": 
            user_turn_count += 1

    full_transcript = "\n".join(transcript_lines)

    # ========== STEP 3: CHECK TRANSCRIPT PATTERNS (BEFORE LLM) ==========
    transcript_lower = full_transcript.lower()

    # Check for "no car" variations
    no_car_patterns = ["no car", "don't have a car", "do not have a car", "don't have car",
                       "i don't own a car", "i do not own a car", "no vehicle"]
    if any(pattern in transcript_lower for pattern in no_car_patterns):
        return {
            "disposition": "Does Not Qualify",
            "confidence": "high",
            "reason": "Customer stated they don't have a car in transcript",
            "timestamp": datetime. now().isoformat()
        }

    # Check for opt-out/DNC patterns
    dnc_patterns = ["stop calling", "do not call", "don't call", "remove from list",
                    "fuck", "shit", "damn you", "go to hell","remove me!","leave me alone","remove me"]
    if any(pattern in transcript_lower for pattern in dnc_patterns):
        return {
            "disposition": "DNC",
            "confidence": "high",
            "reason": "Customer requested no contact or used hostile language",
            "timestamp": datetime.now().isoformat()
        }

    # Check for transfer indicators
    has_car = state.get("has_car", False)
    close_after_send = state.get("close_after_send", False)

    has_car_in_transcript = any(phrase in transcript_lower for phrase in
                                ["yes, i do","yes i do","yeah, i do"
        "yeah i dos","i have a car", "yes i have a car", "i do have a car",
                                 "yeah i have a car","yeah, i have a car", "i own a car","yes","guess",])

    transfer_in_transcript = "transfer" in transcript_lower or "verifier" in transcript_lower

    if (has_car or close_after_send or has_car_in_transcript) and transfer_in_transcript:
        return {
            "disposition": "Transferred",
            "confidence": "high",
            "reason": "Customer confirmed car ownership and was transferred to verifier",
            "timestamp": datetime.now().isoformat()
        }

    # ========== STEP 4: PREPARE CONTEXT FOR LLM ==========
    context_info = []
    if has_car:
        context_info.append("Customer confirmed they have a car.")
    if close_after_send:
        context_info.append("Customer was being transferred to verifier.")

    context_str = "\n".join(context_info) if context_info else "No additional context."

    # ========== STEP 5: CALL LLM FOR AMBIGUOUS CASES ==========
    prompt = f"""You are a call center analyst.  Analyze this transcript and output ONLY a JSON object. 

**Transcript:**
{full_transcript}

**Context:**
{context_str}

**Rules (Priority Order):**
1. **Transferred** - Customer confirmed car + agent said "transfer"
2. **DNC** - Customer said stop calling OR used profanity
3. **Does Not Qualify** - Customer said "no car" or "don't have car"
4. **Not Interested** - Customer declined WITHOUT saying they have/don't have car
5. **Callback** - Customer asked to call back later
6. **Busy** - Very short call (1-2 turns)
7. **No Answer** - No customer response
8. **Business Line** - Professional greeting
9. **No Pitch No Price** - Hung up during pitch
10. **Answering Machine** - Voicemail

**Critical:**
- "no car" or "don't have a car" = **Does Not Qualify** (NOT "Not Interested")
- "I have a car" + transfer = **Transferred**
- Profanity or "stop calling" = **DNC**

**Output ONLY this JSON (no other text):**
{{"disposition": "[exact category]", "confidence": "[high/medium/low]", "reason":  "[one sentence from transcript]"}}

JSON:  """

    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        output = llm_model. generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=0.01,
            pad_token_id=tokenizer. eos_token_id,
        )

    response = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f">>> LLM Response (last 300 chars): {response[-300:]}")

    # ========== STEP 6: PARSE LLM RESPONSE ==========
    try:
        if "JSON:" in response:
            json_str = response.split("JSON:")[-1].strip()
        else:
            json_str = response.strip()

        import re
        json_match = re.search(r'\{[^{}]*"disposition"[^{}]*\}', json_str, re.DOTALL)

        if json_match:
            result = json. loads(json_match.group(0))
            disposition = result.get("disposition", "").strip()
            confidence = result.get("confidence", "medium").strip()
            reason = result.get("reason", "LLM analysis").strip()

            valid_dispositions = [
                "Transferred", "DNC", "Does Not Qualify", "Not Interested",
                "Callback", "Busy", "No Answer", "Business Line",
                "No Pitch No Price", "Answering Machine"
            ]

            if disposition in valid_dispositions:
                return {
                    "disposition": disposition,
                    "confidence": confidence,
                    "reason": reason,
                    "timestamp": datetime. now().isoformat()
                }

    except Exception as e:
        print(f">>> JSON parse error: {e}")

    # ========== STEP 7: FINAL FALLBACK ==========
    if user_turn_count <= 1:
        return {
            "disposition": "No Answer",
            "confidence": "medium",
            "reason": "Very short call with minimal customer engagement",
            "timestamp": datetime. now().isoformat()
        }

    if user_turn_count <= 2:
        return {
            "disposition": "No Pitch No Price",
            "confidence": "medium",
            "reason": "Customer disconnected shortly after pitch",
            "timestamp":  datetime.now().isoformat()
        }

    return {
        "disposition": "Not Interested",
        "confidence":  "low",
        "reason": "Could not determine clear disposition from conversation",
        "timestamp": datetime. now().isoformat()
    }

def save_call_log(session_id: str, messages: List[Message], disposition: dict):
    """Save call log with disposition."""
    log_dir = Path("call_logs")
    log_dir.mkdir(exist_ok=True)
    
    log_data = {
        "session_id": session_id,
        "disposition": disposition["disposition"],
        "confidence": disposition["confidence"],
        "reason":  disposition["reason"],
        "timestamp": disposition["timestamp"],
        "transcript": [{"role": m.role, "content": m. content} for m in messages]
    }
    
    safe_disp = disposition["disposition"].replace(" ", "_")
    log_file = log_dir / f"{session_id}_{safe_disp}.json"
    
    with open(log_file, "w") as f:
        json.dump(log_data, f, indent=2)
    
    print(f"✅ Call log saved:  {log_file}")
    return log_file
# --------------------
# FastAPI + Static
# --------------------
BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Voice Assistant (WebSocket)", version="1.0")

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/manifest.json")
def get_manifest():
    manifest_path = BASE_DIR / "static" / "manifest.json"
    return FileResponse(manifest_path)


# --------------------
# Core turn handler (with state + end_call)
# --------------------
def run_audio_turn(audio: np.ndarray, state: dict):
    """
    Returns:
        wav: np.ndarray
        state: dict
        end_call: bool
        reply_text: str
    """
    print(">>> run_audio_turn called; audio shape:", getattr(audio, "shape", None))

    if "stage" not in state:
        state["stage"] = 0
        state["messages"] = []
        state["end_call"] = False
        state["has_car"] = None
        state["close_after_send"] = False
        state["not_interested_count"] = 0
        state["no_response_count"] = 0

    for key, default in [
        ("has_car", None),
        ("close_after_send", False),
        ("not_interested_count", 0),
        ("no_response_count", 0),
    ]:
        if key not in state:
            state[key] = default

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio, 22050)

    user_text = ""
    try:
        asr_result = asr_model.transcribe(tmp.name, language="en", temperature=0.0)
        user_text = asr_result.get("text", "").strip()
    except Exception as e:
        print(">>> ASR error:", repr(e))
        user_text = ""

    print(">>> Transcribed user text:", repr(user_text))

    if not user_text:
        state["no_response_count"] = state. get("no_response_count", 0) + 1
        if state["no_response_count"] >= 3:
            reply_text = "I'm having trouble hearing you. I'll let you go.  Thank you!"
            state["no_answer_detected"] = True
            sr, wav = tts_with_chatterbox(reply_text)
            return wav, state, True, reply_text
        else:
            reply_text = "Sorry, I couldn't hear you.are you there?"
            sr, wav = tts_with_chatterbox(reply_text)
            return wav, state, False, reply_text
    else:
        # Reset counter when we get valid speech
        state["no_response_count"] = 0
        
        user_text_lower = user_text.lower()
        
    if state["stage"] == 0:
        reply_text = (
            "Angela here from US Auto Care. I'm calling because auto insurance rates have recently dropped by up to 35%.  "
            "We're here to help lower your auto insurance rates, so do you currently have a car?"
        )
        state["stage"] = 1
        state["messages"].append(Message(role="assistant", content=reply_text))
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text
    
    optout_keywords = [
        "stop calling",
        "do not call",
        "don't call",
        "leave me alone",
        "remove me",
        "remove from list",
    ]

    not_interested_keywords = [
        "not interested",
        "no thanks",
        "don't want",
        "dont want",
        "no thank you",
        "not interesting",
    ]

    no_car_keywords = [
        "no car",
        "do not have a car",
        "don't have a car",
        "dont have a car",
        "i did not have a car",
        "i don't own a car",
        "i do not own a car",
        "i have not a car",
        "i don't have a car",
        "i do not have a car",

    ]

    have_car_phrases = [
        "yes, i do",
        "yes i do",
        "yeah i do",
        "i have a car",
        "yes i have a car",
        "yeah i have a car",
        "yes, i have a car",
        "yes i have car",
        "i do have a car",
        "i have one",
        "i own a car",
        "yes",
        "guess",
        
    ]

    if any(k in user_text_lower for k in optout_keywords):
        state["messages"].append(Message(role="user", content=user_text))
        reply_text = "I understand.  I'll remove you from the list.  Have a great day."
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["optout_detected"] = True
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text

    if any(k in user_text_lower for k in not_interested_keywords):
        state["messages"].append(Message(role="user", content=user_text))
        state["not_interested_count"] = state.get("not_interested_count", 0) + 1
        if state["not_interested_count"] >= 2:
            reply_text = "I understand. Thank you for your time.  Have a great day."
            state["messages"].append(Message(role="assistant", content=reply_text))
            state["not_interested_detected"] = True
            sr, wav = tts_with_chatterbox(reply_text)
            return wav, state, True, reply_text
        else:
            reply_text = "Totally understand—this only takes 20 seconds. Do you currently have a car?"
            state["messages"].append(Message(role="assistant", content=reply_text))
            sr, wav = tts_with_chatterbox(reply_text)
            return wav, state, False, reply_text
    callback_keywords = ["call back", "call me back", "call later", "not a good time",
                         "busy right now", "call another time", "try later"]
    if any(k in user_text_lower for k in callback_keywords):
        state["messages"].append(Message(role="user", content=user_text))
        reply_text = "Understood. I'll note that you'd like us to call back at a better time.  Thank you!"
        state["messages"]. append(Message(role="assistant", content=reply_text))
        state["callback_requested"] = True
        sr, wav = tts_with_chatterbox(reply_text)   
        return wav, state, True, reply_text

    if any(k in user_text_lower for k in no_car_keywords):
        state["messages"].append(Message(role="user", content=user_text))
        reply_text = "Oh sorry to hear this offer is only for the car owners.  Goodbye."
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["no_car_detected"] = True
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text

    if any(k in user_text_lower for k in have_car_phrases):
        state["messages"].append(Message(role="user", content=user_text))
        reply_text = (
            "Perfect, thank you.  Please hold for about 30 seconds while I transfer you to my verifier department.  "
            "They'll go over the details and see how much you can save."
        )
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["close_after_send"] = True
        state["has_car"] = True
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text

    if "why are you calling" in user_text_lower or "why you call" in user_text_lower or "who are you" in user_text_lower:
        state["messages"]. append(Message(role="user", content=user_text))
        reply_text = (
            "Sure—this is Angela with US Auto Care. I'm calling because auto insurance rates have dropped and we're helping people check if they can save.  "
            "Do you currently have a car?"
        )
        state["messages"].append(Message(role="assistant", content=reply_text))
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text

    state["messages"].append(Message(role="user", content=user_text))
    reply_text = generate_reply_from_messages(state["messages"])
    state["messages"].append(Message(role="assistant", content=reply_text))
    sr, wav = tts_with_chatterbox(reply_text)
    return wav, state, False, reply_text


    

# --------------------
# WebSocket for bidirectional audio
# --------------------
@app.websocket("/ws/audio")
async def websocket_audio(websocket:  WebSocket):
    await websocket.accept()
    
    import uuid
    session_id = str(uuid.uuid4())[:8]
    print(f">>> WebSocket connection | Session:  {session_id}")

    state: dict = {}
    buffer: list[np.ndarray] = []
    cooldown_capture: list[np.ndarray] = []
    # =========================
    # Backend "speaking" cooldown to prevent double-speaking / echo-triggered end_turn
    # =========================
    SPEAKING_COOLDOWN_SEC = 1.2
    state["cooldown_until"] = 0.0  # monotonic time baseline
    def transcribe_chunks_sync(chunks: List[np.ndarray]) -> str:
        if not chunks:
            return ""
        arr = np.concatenate(chunks, axis=0).astype(np.float32)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            # write at 22050 (consistent with other parts of the app)
            sf.write(tmp.name, arr, 22050, format="WAV")
            try:
                res = asr_model.transcribe(tmp.name, language="en", temperature=0.0)
                text = res.get("text", "").strip()
            except Exception as e:
                print(">>> ASR error (cooldown capture):", repr(e))
                text = ""
        finally:
            try:
                tmp.close()
                os.unlink(tmp.name)
            except Exception:
                pass
        return text
    async def send_tts_reply(message: str, end_call: bool):
        # mark cooldown window immediately (prevents immediate end_turn processing)
        state["cooldown_until"] = asyncio.get_event_loop().time() + SPEAKING_COOLDOWN_SEC

        sr, wav_np = tts_with_chatterbox(message)
        # compute speaking duration and extend cooldown slightly
        try:
            if wav_np is not None:
                if wav_np.ndim == 1:
                    speaking_duration = wav_np.shape[-1] / sr
                else:
                    speaking_duration = wav_np.shape[-1] / sr
                SAFETY_BUFFER = 0.3
                state["cooldown_until"] = asyncio.get_event_loop().time() + speaking_duration + SAFETY_BUFFER
        except Exception:
            # fallback small cooldown
            state["cooldown_until"] = asyncio.get_event_loop().time() + SPEAKING_COOLDOWN_SEC

        await websocket.send_json({"event": "reply_ready", "message": message, "end_call": end_call})

        wav_bytes_io = io.BytesIO()
        wav_to_write = wav_np.T if (wav_np is not None and getattr(wav_np, "ndim", 0) == 2 and wav_np.shape[0] <= 4) else wav_np
        # soundfile can write to BytesIO or file path; use BytesIO if supported, otherwise fallback to temp file
        try:
            sf.write(wav_bytes_io, wav_to_write, sr, format="WAV")
            await websocket.send_bytes(wav_bytes_io.getvalue())
        except Exception:
            tmpf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            try:
                sf.write(tmpf.name, wav_to_write, sr, format="WAV")
                with open(tmpf.name, "rb") as f:
                    await websocket.send_bytes(f.read())
            finally:
                try:
                    tmpf.close()
                    os.unlink(tmpf.name)
                except Exception:
                    pass
    try:
        first_reply = "Hello."
        state["stage"] = 0
        state["messages"] = [Message(role="assistant", content=first_reply)]
        state["end_call"] = False
        state["has_car"] = None
        state["close_after_send"] = False
        state["is_speaking"] = False

        await send_tts_reply(first_reply, end_call=False)

        while True:
            msg = await websocket.receive()

            if msg.get("type") == "websocket.disconnect":
                print(">>> WebSocket disconnected")
                break

            if "text" in msg and msg["text"] == "end_turn":
                # When an end_turn comes in, ensure any audio captured during cooldown is transcribed
                now = asyncio.get_event_loop().time()
                # if we're still in cooldown, wait until it ends (so we capture entire speech)
                if cooldown_capture and now < state.get("cooldown_until", 0.0):
                    wait_for = state["cooldown_until"] - now + 0.01
                    await asyncio.sleep(wait_for)

                # If we have captured audio while agent was speaking, transcribe it now (in executor)
                if cooldown_capture:
                    loop = asyncio.get_event_loop()
                    captured_text = await loop.run_in_executor(None, transcribe_chunks_sync, cooldown_capture.copy())
                    state["captured_during_cooldown"] = captured_text
                    print(f">>> Captured during cooldown (session {session_id}): {captured_text!r}")
                    # move captured audio into the main buffer so it gets processed as a user utterance
                    buffer.extend(cooldown_capture)
                    cooldown_capture.clear()

                now = asyncio.get_event_loop().time()
                # NEW: ignore end_turn during cooldown window only if there is no captured audio to process
                if now < state.get("cooldown_until", 0.0) and not buffer:
                    # still in cooldown and nothing captured, wait a bit and continue
                    continue

                if not buffer:
                    continue

                audio_np = np.concatenate(buffer, axis=0)
                buffer = []

                wav_np, state, end_call, reply_text = run_audio_turn(audio_np, state)

                await send_tts_reply(reply_text, end_call=end_call)

                if state.get("close_after_send"):
                    print(f">>> Analyzing disposition | Session: {session_id}")
                    disposition = analyze_disposition_with_llm(state["messages"], state)
                    print(f">>> Disposition:  {disposition['disposition']} ({disposition['confidence']})")
                    save_call_log(session_id, state["messages"], disposition)
                    try:
                        await websocket.send_json({
                         "event": "call_ending",
                         "reason": "transfer",
                         "end_call": True,
                         "disposition":  disposition["disposition"]
                         })
                    except Exception: 
                        pass
                    await asyncio.sleep(30.0)
                    await websocket.close()
                    break

                if end_call: 
                    print(f">>> Analyzing disposition | Session: {session_id}")
                    disposition = analyze_disposition_with_llm(state["messages"], state)
                    print(f">>> Disposition:  {disposition['disposition']} ({disposition['confidence']})")
                    save_call_log(session_id, state["messages"], disposition)

                    await asyncio.sleep(3.0)
                    await websocket.close()
                    break

            elif "bytes" in msg and msg["bytes"] is not None:
                # receive raw bytes from client (assumed int16 PCM)
                data = msg["bytes"]
                if len(data) == 0:
                    continue
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

                now = asyncio.get_event_loop().time()
                # If agent is speaking (we're in cooldown), capture the audio instead of dropping it.
                if now < state.get("cooldown_until", 0.0):
                    # append to cooldown capture buffer
                    cooldown_capture.append(audio_chunk)
                    # do not append to live buffer yet (we'll move it into buffer when cooldown ends and transcribe)
                    continue

                # If we have any previously captured chunks and the cooldown has ended,
                # transcribe them before processing further audio (non-blocking via executor)
                if cooldown_capture:
                    loop = asyncio.get_event_loop()
                    captured_text = await loop.run_in_executor(None, transcribe_chunks_sync, cooldown_capture.copy())
                    state["captured_during_cooldown"] = captured_text
                    print(f">>> Captured during cooldown (session {session_id}): {captured_text!r}")
                    # move captured audio into main buffer for normal handling
                    buffer.extend(cooldown_capture)
                    cooldown_capture.clear()

                # Normal audio handling
                buffer.append(audio_chunk)
    except WebSocketDisconnect:
        print(">>> WebSocket closed")
        if state.get("messages") and len(state["messages"]) > 0:
            try:
                disposition = analyze_disposition_with_llm(state["messages"], state)
                save_call_log(session_id, state["messages"], disposition)
            except:
                pass
    except Exception as e:
        print(">>> WebSocket error:", repr(e))
        try:
            await websocket.close()
        except Exception:
            pass



