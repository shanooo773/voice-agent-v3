import base64
import io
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
whisper_model_name = "large-v2"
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
        return None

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



def analyze_disposition_with_llm(messages:  List[Message], state: dict) -> dict:
    """
    Use existing Qwen LLM to analyze call disposition after call ends.
    """
    # Build transcript
    transcript_lines = []
    user_turn_count = 0
    
    
    for msg in messages:
        role = "Customer" if msg.role == "user" else "Agent"
        transcript_lines.append(f"{role}: {msg.content}")
        if msg.role == "user": 
            user_turn_count += 1
    
    full_transcript = "\n".join(transcript_lines)
    
    # Check state for hints
    has_car = state.get("has_car", False)
    close_after_send = state.get("close_after_send", False)
    
    # Add context about call outcome
    context_info = []
    if has_car: 
        context_info.append("Customer confirmed they have a car.")
    if close_after_send:
        context_info.append("Customer was transferred to verifier.")
    
    context_str = "\n".join(context_info) if context_info else "No additional context."
    
    # Improved disposition analysis prompt with clear rules
    prompt = f"""You are a call center quality analyst.  Analyze this call and determine the EXACT disposition. 

**Call Transcript:**
{full_transcript}

**Additional Context:**
{context_str}

**Disposition Rules (follow this priority order):**

1. **Transferred** - Use if: 
   - Customer confirmed having a car AND was told they'll be transferred
   - Agent said "transfer you to verifier" or "hold for 30 seconds"
   - Look for:  "I have a car", "yes", "yeah" + transfer language

2. **DNC (Do Not Call)** - Use if:
   - Customer said "stop calling", "do not call", "remove from list"
   - Customer used profanity or abusive language
   - Customer threatened to report or asked "how did you get my number"

3. **Does Not Qualify** - Use if:
   - Customer explicitly said "no car", "don't have a car", "don't own a car"
   - Customer doesn't meet basic requirement

4. **Not Interested** - Use ONLY if:
   - Customer politely declined with "not interested", "no thanks"
   - Customer showed clear disinterest WITHOUT confirming car ownership
   - Customer did NOT confirm having a car

5. **Callback** - Use if:
   - Customer asked to "call back", "call later", "not a good time"

6. **Busy** - Use if:
   - Very short conversation (1-2 exchanges)
   - Customer was rushed but not explicitly declining

7. **No Answer** - Use if:
   - Customer never responded or only silence

8. **Business Line** - Use if:
   - Professional greeting like "how may I help you"

9. **No Pitch No Price** - Use if:
   - Customer hung up during/after pitch without engagement

10. **Answering Machine** - Voicemail detected

**IMPORTANT:**
- If customer said "I have a car", "yes", "yeah" → likely **Transferred**
- If customer was hostile/profane → **DNC**
- If customer said "no car" → **Does Not Qualify**
- Only use "Not Interested" if they politely declined WITHOUT confirming car

**Output ONLY valid JSON:**
{{"disposition": "[exact name]", "confidence": "[high/medium/low]", "reason":  "[specific evidence from transcript]"}}

JSON: """

    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)
    
    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            temperature=0.05,  # Very low for consistency
            pad_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    
    print(f">>> LLM Raw Response: {response[-200:]}")  # Debug
    
    # Extract JSON
    try:
        if "JSON:" in response:
            json_str = response.split("JSON:")[-1].strip()
        else:
            json_str = response. strip()
        
        # Find JSON object
        import re
        json_match = re.search(r'\{[^{}]*"disposition"[^{}]*\}', json_str)
        if json_match:
            result = json.loads(json_match.group(0))
            disposition = result.get("disposition", "No Pitch No Price")
            
            # Post-processing validation based on state
            if close_after_send or has_car:
                # Override if clear transfer happened
                if "transfer" in full_transcript.lower():
                    disposition = "Transferred"
                    result["reason"] = "Customer confirmed car and was transferred to verifier"
            
            return {
                "disposition": disposition,
                "confidence": result.get("confidence", "medium"),
                "reason": result.get("reason", "Analysis completed"),
                "timestamp": datetime.now().isoformat()
            }
    except Exception as e:
        print(f">>> JSON Parse Error: {e}")
    
    # Fallback with state-based logic
    if close_after_send or has_car:
        return {
            "disposition": "Transferred",
            "confidence": "high",
            "reason": "Customer confirmed having a car and was transferred",
            "timestamp": datetime.now().isoformat()
        }
    
    # Check transcript for obvious patterns
    transcript_lower = full_transcript.lower()
    
    if "i have a car" in transcript_lower or "yes i have" in transcript_lower:
        return {"disposition": "Transferred", "confidence": "high", 
                "reason": "Customer confirmed car ownership", "timestamp": datetime.now().isoformat()}
    
    if any(word in transcript_lower for word in ["fuck", "hell", "stop calling"]):
        return {"disposition": "DNC", "confidence": "high",
                "reason": "Customer used hostile language or requested no contact", "timestamp": datetime.now().isoformat()}
    
    if "no car" in transcript_lower or "don't have a car" in transcript_lower:
        return {"disposition": "Does Not Qualify", "confidence": "high",
                "reason": "Customer does not own a vehicle", "timestamp": datetime.now().isoformat()}
    
    return {
        "disposition": "No Pitch No Price",
        "confidence": "low",
        "reason": "Could not determine clear disposition",
        "timestamp": datetime.now().isoformat()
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

    for key, default in [
        ("has_car", None),
        ("close_after_send", False),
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
        reply_text = "Sorry, I couldn't hear you clearly. Could you repeat that for me?"
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text

    user_text_lower = user_text.lower()

    if state["stage"] == 0:
        reply_text = (
            "Angela here from US Auto Care. I’m calling because auto insurance rates have recently dropped by up to 35%. "
            "We’re here to help lower your auto insurance rates, so do you currently have a car?"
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
    ]

    not_interested_keywords = [
        "not interested",
        "no thanks",
        "don't want",
        "dont want",
        "no thank you",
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
        "i have a car",
        "yes i have a car",
        "yeah i have a car",
        "yes, i have a car",
        "yes i have car",
        "i do have a car",
        "i have one",
        "i own a car",
    ]

    if any(k in user_text_lower for k in optout_keywords):
        reply_text = "I understand. I’ll remove you from the list. Have a great day."
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text

    if any(k in user_text_lower for k in not_interested_keywords):
        reply_text = "Totally understand—this only takes 20 seconds. Do you currently have a car?"
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text

    if any(k in user_text_lower for k in no_car_keywords):
        reply_text = "Oh sorry to hear this offer is only for the car owners. Goodbye."
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text

    if any(k in user_text_lower for k in have_car_phrases):
        reply_text = (
            "Perfect, thank you. Please hold for about 30 seconds while I transfer you to my verifier department. "
            "They’ll go over the details and see how much you can save."
        )
        state["close_after_send"] = True
        state["has_car"] = True
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text

    if "why are you calling" in user_text_lower or "why you call" in user_text_lower or "who are you" in user_text_lower:
        reply_text = (
            "Sure—this is Angela with US Auto Care. I’m calling because auto insurance rates have dropped and we’re helping people check if they can save. "
            "Do you currently have a car?"
        )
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

    # =========================
    # Backend "speaking" cooldown to prevent double-speaking / echo-triggered end_turn
    # =========================
    SPEAKING_COOLDOWN_SEC = 1.2
    state["cooldown_until"] = 0.0  # monotonic time baseline

    async def send_tts_reply(message: str, end_call: bool):
        # mark cooldown window immediately (prevents immediate end_turn processing)
        # Use a small protective cooldown while TTS is generated and sent
        state["cooldown_until"] = asyncio.get_event_loop().time() + SPEAKING_COOLDOWN_SEC

        sr, wav_np = tts_with_chatterbox(message)
        # compute speaking duration and extend cooldown slightly
        try:
            if wav_np is not None:
                if wav_np.ndim == 1:
                    speaking_duration = wav_np.shape[-1] / sr
                else:
                    # wav_np shape assumed (channels, samples) or (samples,) - ensure correct index
                    speaking_duration = wav_np.shape[-1] / sr
                SAFETY_BUFFER = 0.3
                state["cooldown_until"] = asyncio.get_event_loop().time() + speaking_duration + SAFETY_BUFFER
        except Exception:
            # fallback small cooldown
            state["cooldown_until"] = asyncio.get_event_loop().time() + SPEAKING_COOLDOWN_SEC

        await websocket.send_json({"event": "reply_ready", "message": message, "end_call": end_call})

        wav_bytes_io = io.BytesIO()
        wav_to_write = wav_np.T if (wav_np is not None and wav_np.ndim == 2 and wav_np.shape[0] <= 4) else wav_np
        # soundfile can write to BytesIO directly
        sf.write(wav_bytes_io, wav_to_write, sr, format="WAV")
        await websocket.send_bytes(wav_bytes_io.getvalue())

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
                # NEW: ignore end_turn during cooldown window (prevents double voice at start)
                now = asyncio.get_event_loop().time()
                if now < state.get("cooldown_until", 0.0):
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
                # NEW: drop mic audio during cooldown to avoid echo being ASR'd
                now = asyncio.get_event_loop().time()
                if now < state.get("cooldown_until", 0.0):
                    continue

                data = msg["bytes"]
                if len(data) == 0:
                    continue
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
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



