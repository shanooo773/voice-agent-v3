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
import re
import json
from datetime import datetime

# --------------------
# Device
# --------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --------------------
# Whisper (ASR)d
# --------------------
whisper_model_name = "medium"
print(f"Loading Whisper model: {whisper_model_name}")
asr_model = whisper.load_model(whisper_model_name, device=device)

# --------------------
# LLM (4-bit quantized)
# --------------------
LLM_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_NAME,
    device_map="cuda" if torch.cuda.is_available() else "cpu",
    quantization_config=bnb_config,
    trust_remote_code=True,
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
    Returns (sr, wav np.float32).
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
# Audio preprocessing (utility)
# --------------------
def preprocess_audio_bytes(audio_bytes: bytes, input_ext: str = "webm") -> Path:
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
# Conversation + LLM utilities
# --------------------
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


def generate_reply_from_messages(messages: List[Message]) -> str:
    system_prompt = (
        "You are an experienced outbound sales agent named Angela for a U.S. auto insurance live transfer "
        "campaign called 'US Auto Care'. Your goal is to qualify customers quickly and transfer qualified leads "
        "to a verifier. Keep replies professional, concise, and focused on the goal.\n"
        "- NEVER ask 'How can I help/assist you'.\n"
        "- If the customer confirms car ownership, produce a short transfer line and allow immediate transfer.\n"
        "- If the customer expresses not interested, produce a brief professional rebuttal (1-2 short sentences) followed by the car ownership. If car ownship is confirmed then proceed to transfer."
        "that attempts to keep the conversation moving toward qualification. After one strong rebuttal, if the customer "
        "remains not interested, politely close.\n"
        "- Keep replies to one or two short sentences only followed by a question or transfer\n"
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
        "Now respond as the assistant in ONE OR TWO SHORT SENTENCES ONLY. Assistant:"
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
    # truncate to two sentences
  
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
    # outbound enforcement
    last_user = None
    for m in reversed(messages):
        if m.role == "user":
            last_user = m.content.lower()
            break
    insurance_keywords = ["car", "insurance", "vehicle", "auto", "policy", "premium", "quote", "rate", "coverage"]
    assist_phrases = ["how can i assist", "how can i help", "can i assist", "can i help", "may i help", "how can i assist you today", "may i assist"]
    if any(p in reply_short.lower() for p in assist_phrases):
        return "I can help you with the US Auto Care insurance program."
    if last_user and not any(k in last_user for k in insurance_keywords):
        return "I can help you with the US Auto Care insurance program."
    return reply_short
def generate_rebuttal_for_not_interested(last_user_text: str, messages: List[Message]) -> str:
    system_prompt = (
    "You are Angela, an experienced outbound insurance agent for US Auto Care. "
    "When a customer says they are 'not interested', your job is to craft a *brief, professional, and friendly rebuttal* (1–2 short sentences). "
    "Always clearly mention that the savings check is *completely free of cost*. "
    "Encourage curiosity gently, suggesting that they might be interested to know how much they could save, "
    "and offer to connect them on a quick call with a verifier who can tell them about their free savings. "
    "Never be pushy; your tone should be inviting and respectful. "
    "If this is a final refusal, politely close the conversation with thanks and do not rebut again.\n"
    "Never ask 'how can I assist/help'. Do not mention you are following a script or that you are AI.\n"
    "Craft each response as if you were really speaking with the customer.\n"
    "\n"
    "EXAMPLES:\n"
    " - 'I understand, but the savings check is completely free — would you like to quickly find out how much you could save? My verifier can tell you in just a minute.'\n"
    " - 'No problem at all. Many people are curious — it’s no obligation and totally free. If you want, I can have my verifier let you know your savings now.'\n"
    " - 'Before we hang up, would you like to know your free savings amount? It takes just a second and costs nothing.'\n"
    "If the customer already declined previously or repeats their refusal, respond with:\n"
    " - 'Of course, thank you for your time. Have a great day.'\n"
    "ONLY reply with the actual sentence(s) you would say, not an explanation or template."
)
    convo_lines = []
    for m in messages[-6:]:
        role = "User" if m.role == "user" else "Assistant"
        convo_lines.append(f"{role}: {m.content}")
    convo = "\n".join(convo_lines)
    prompt = f"{system_prompt}\nConversation:\n{convo}\nCustomer last said: {last_user_text}\n\nRebuttal:"
    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)
    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    if "Rebuttal:" in full_text:
        reply = full_text.split("Rebuttal:")[-1].strip()
    else:
        reply = full_text.strip()
 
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
    if any(p in reply_short.lower() for p in ["how can i help", "how can i assist"]):
        return "I can help you with the US Auto Care insurance program."
    return reply_short


def analyze_disposition_with_llm(messages: List[Message], state: dict) -> dict:
    # Reordered priority to satisfy business rules:
    # 1) Has car + transfer -> Transferred
    # 2) Explicit opt-out / DNC -> DNC
    # 3) No car -> Does Not Qualify
    # 4) Not Interested (only if car status never confirmed)
    # 5) Callback / others...
    # Also ensure profanity alone in interruptions does NOT auto-trigger DNC (so profanity removed from direct DNC pattern list).
    if state.get("has_car") and state.get("close_after_send"):
        return {"disposition": "Transferred", "confidence": "high",
                "reason": "Customer confirmed car ownership and was transferred to verifier", "timestamp": datetime.now().isoformat()}
    if state.get("optout_detected") or state.get("dnc_detected"):
        return {"disposition": "DNC", "confidence": "high",
                "reason": "Customer requested no contact or explicit opt-out", "timestamp": datetime.now().isoformat()}
    if state.get("no_car_detected"):
        return {"disposition": "Does Not Qualify", "confidence": "high",
                "reason": "Customer explicitly stated they don't have a car", "timestamp": datetime.now().isoformat()}
    if state.get("not_interested_detected"):
        # Only classify as Not Interested if we never had a confirmed car
        if not state.get("has_car"):
            return {"disposition": "Not Interested", "confidence": "high",
                    "reason": "Customer declined the offer without confirming car ownership", "timestamp": datetime.now().isoformat()}
    if state.get("already_insured_detected"):
    # Only classify as Not Interested if we never had a confirmed car
        
        return {"disposition": "Already have insurance", "confidence": "high",
                "reason": "Customer declined the offer without confirming car ownership", "timestamp": datetime.now().isoformat()}
    if state.get("callback_requested"):
        return {"disposition": "Callback", "confidence": "high",
                "reason": "Customer requested to be called back at another time", "timestamp": datetime.now().isoformat()}
    if state.get("no_answer_detected"):
        return {"disposition": "No Answer", "confidence": "high",
                "reason": "No clear response from customer after multiple attempts", "timestamp": datetime.now().isoformat()}

    # build transcript including interruptions (for disposition only)
    transcript_lines = []
    user_turn_count = 0
    for msg in messages:
        role = "Customer" if msg.role == "user" else "Agent"
        transcript_lines.append(f"{role}: {msg.content}")
        if msg.role == "user":
            user_turn_count += 1
    interruptions = state.get("interruptions", []) or []
    # interruptions are now structured dicts with timestamp and agent_turn_index
    for intr in interruptions:
        text = intr.get("text") if isinstance(intr, dict) else str(intr)
        ati = intr.get("agent_turn_index") if isinstance(intr, dict) else None
        ts = intr.get("timestamp") if isinstance(intr, dict) else None
        meta = f"(at agent_turn_index={ati} ts={ts})" if (ati is not None or ts is not None) else ""
        transcript_lines.append(f"Customer (interruption) {meta}: {text}")
        user_turn_count += 1
    full_transcript = "\n".join(transcript_lines)
    transcript_lower = full_transcript.lower()

    # quick rules
    no_car_patterns = ["no car", "don't have a car", "do not have a car", "don't have car",
                       "i don't own a car", "i do not own a car", "no vehicle"]
    if any(p in transcript_lower for p in no_car_patterns):
        return {"disposition": "Does Not Qualify", "confidence": "high",
                "reason": "Customer stated they don't have a car in transcript", "timestamp": datetime.now().isoformat()}

    # DNC patterns limited to explicit opt-out phrases only; profanity alone in interruptions will NOT auto-trigger DNC
    dnc_patterns = ["stop calling", "do not call", "don't call", "remove from list", "remove me", "leave me alone"]
    if any(p in transcript_lower for p in dnc_patterns):
        return {"disposition": "DNC", "confidence": "high",
                "reason": "Customer requested no contact", "timestamp": datetime.now().isoformat()}

    has_car_in_transcript = any(phrase in transcript_lower for phrase in [
        "yes, i do", "yes i do", "yeah, i do", "yeah i do", "i have a car",
        "yes i have a car", "i do have a car", "yeah i have a car", "yeah, i have a car",
        "i own a car"
    ])
    transfer_in_transcript = "transfer" in transcript_lower or "verifier" in transcript_lower
    if (state.get("has_car") or state.get("close_after_send") or has_car_in_transcript) and transfer_in_transcript:
        return {"disposition": "Transferred", "confidence": "high",
                "reason": "Customer confirmed car ownership and was transferred to verifier", "timestamp": datetime.now().isoformat()}

    # ambiguous -> call LLM (similar to previous behavior)
    context_info = []
    if state.get("has_car"):
        context_info.append("Customer confirmed they have a car.")
    if state.get("close_after_send"):
        context_info.append("Customer was being transferred to verifier.")
    context_str = "\n".join(context_info) if context_info else "No additional context."
    prompt = f"""You are a call center analyst.  Analyze this transcript and output ONLY a JSON object. 

**Transcript:**
{full_transcript}

**Context:**
{context_str}

**Rules (Priority Order):**
1. **Transferred** - Customer confirmed car + agent said "transfer"
2. **DNC** - Customer said stop calling OR used explicit opt-out phrases OR Profanity OR out of context question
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
- Explicit "stop calling" or "do not call" = **DNC**
- Profanity alone should NOT automatically cause DNC unless accompanied by opt-out phrases

**Output ONLY this JSON (no other text):**
{{"disposition": "[exact category]", "confidence": "[high/medium/low]", "reason":  "[one sentence from transcript]"}}

JSON:  """
    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)
    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=0.01,
            pad_token_id=tokenizer.eos_token_id,
        )
    try:
        input_len = inputs["input_ids"].shape[-1]
        gen_tokens = output[0][input_len:]
        response = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    except Exception:
        response = tokenizer.decode(output[0], skip_special_tokens=True)
    try:
        if "JSON:" in response:
            json_str = response.split("JSON:")[-1].strip()
        else:
            json_str = response.strip()
        json_start = json_str.find("{")
        json_end = json_str.rfind("}")
        if json_start != -1 and json_end != -1 and json_end > json_start:
            candidate = json_str[json_start:json_end + 1]
            result = json.loads(candidate)
            disposition = result.get("disposition", "").strip()
            confidence = result.get("confidence", "medium").strip()
            reason = result.get("reason", "LLM analysis").strip()
            valid_dispositions = ["Transferred", "DNC", "Does Not Qualify", "Not Interested",
                                  "Callback", "Busy", "No Answer", "Business Line",
                                  "No Pitch No Price", "Answering Machine"]
            if disposition in valid_dispositions:
                return {"disposition": disposition, "confidence": confidence,
                        "reason": reason, "timestamp": datetime.now().isoformat()}
    except Exception as e:
        print(">>> JSON parse error:", e)

    # fallbacks
    if user_turn_count <= 1:
        return {"disposition": "No Answer", "confidence": "medium",
                "reason": "Very short call with minimal customer engagement", "timestamp": datetime.now().isoformat()}
    if user_turn_count <= 2:
        return {"disposition": "No Pitch No Price", "confidence": "medium",
                "reason": "Customer disconnected shortly after pitch", "timestamp": datetime.now().isoformat()}
    return {"disposition": "Not Interested", "confidence": "low",
            "reason": "Could not determine clear disposition from conversation", "timestamp": datetime.now().isoformat()}


def save_call_log(session_id: str, messages: List[Message], disposition: dict, interruptions: Optional[List[dict]] = None):
    log_dir = Path("call_logs")
    log_dir.mkdir(exist_ok=True)
    log_data = {
        "session_id": session_id,
        "disposition": disposition["disposition"],
        "confidence": disposition["confidence"],
        "reason": disposition["reason"],
        "timestamp": disposition["timestamp"],
        "transcript": [{"role": m.role, "content": m.content} for m in messages],
    }
    if interruptions:
        log_data["interruptions"] = interruptions
    safe_disp = disposition["disposition"].replace(" ", "_")
    log_file = log_dir / f"{session_id}_{safe_disp}.json"
    with open(log_file, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"✅ Call log saved:  {log_file}")
    return log_file


# ------------------------
# FastAPI + Static server boilerplate
# ------------------------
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


# -------------- LLM INTENT CLASSIFIER FUNCTION --------------
def get_llm_context_for_classification(messages):
    """
    Extract context so that the LLM always sees the latest agent (assistant) prompt and the subsequent user turn.
    This ensures single-word answers are interpreted in context.
    """
    if not messages:
        return ""

    # Find the last assistant (agent) turn
    last_assistant_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "assistant":
            last_assistant_idx = i
            break

    if last_assistant_idx is not None:
        convo_lines = messages[last_assistant_idx:]
    else:
        convo_lines = messages[-6:]  # fallback

    context = "\n".join(f"{m.role.capitalize()}: {m.content}" for m in convo_lines)
    return context
def classify_user_intent_llm(user_text, context):
    """
    Given the user's transcribed text and recent conversation context,
    use the LLM to classify intent.
    """
    prompt = f"""
You are Angela, an expert outbound sales agent for US Auto Care.
You will be given a transcript of the conversation so far and the latest user message.
Your job is to:
1. Classify the user's most recent intent into ONE of these categories (use the exact spelling for the category name):
    - "optout": User wants no further contact (e.g., "stop calling", "remove me", "do not call","do not disturb" etc).
    - "ambiguous": Greetings, chit-chat, unclear, or converting from not interested("ok sure no problem","sure ok", etc) after not interested or anything not matching above.
    - "no_car": User clearly says they do NOT own or have a car (e.g., "I don't have a car", "no vehicle", "no, I don't have any vehicle").
    - "has_car": User affirms car ownership (e.g., "I have a car", "yes I do", "yeah, I own a vehicle", etc).
    - "callback": User requests a callback, says they are busy, unavailable, "in a meeting", etc.
    - "not_interested": User is not interested ("not interested", "no thanks", "not now", doesn't want offer) but NOT an opt-out or explicit car statement.
    - "transfer": Only use if the agent just told the user they are being transferred.
    - "already_insured": User says they already have insurance coverage.

2. Generate a SHORT, professional reply as Angela never ask how can I assist always focus on getting info about do you have car and classify its intent, appropriate for the user's message and intent.

Rules:
- If the last assistant message is a car question and the user says "Yes": intent="has_car". "No": intent="no_car".
- No code blocks, examples, templates, or instructions in your output.
- Please respond with the following JSON object: {{"intent": "...", "reply": "..."}}

---
Conversation transcript so far:
{context}

Latest user message:
User: {user_text}

Respond ONLY with a single, valid JSON object as described.
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)
    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=0.4,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    print(full_text)
    cleaned = full_text.strip()
    # Remove markdown code fences (beginning and end)
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("```", "")
    # Remove bold (markdown)
    cleaned = re.sub(r"\*\*.*?\*\*", "", cleaned)
    # Remove extraneous lines that often preface the JSON (optional for some LLMs)
    cleaned = re.sub(r'(?i)(please respond.*|output must be.*|example:.*|respond only.*)', '', cleaned)

    matches = re.findall(r"\{[\s\S]*?\}", cleaned)
    if not matches:
        print("No JSON found.")
        return "ambiguous", "Could you please clarify if you own or regularly drive a car?"

    for candidate in matches:
        # Remove trailing commas before close
        candidate_clean = re.sub(r",(\s*[\}\]])", r"\1", candidate)
        try:
            result = json.loads(candidate_clean)
            # Make sure BOTH keys exist and are non-blank
            if isinstance(result, dict) and \
            result.get("intent", "").strip() and \
            result.get("reply", "").strip():
                return result["intent"].strip(), result["reply"].strip()
        except Exception as ex:
            print("Failed to parse candidate JSON:", ex)
            print("Candidate:", candidate)
            continue

    print("LLM response did not contain valid, parseable JSON with both intent and reply.")
    return "ambiguous", "Could you please clarify if you own or regularly drive a car?"# -------------- UPDATED HYBRID run_audio_turn --------------
def run_audio_turn(audio: np.ndarray, state: dict):
    """
    Hybrid logic: critical intents via string match (optout, callback), others LLM.
    """
    print(">>> run_audio_turn called; audio shape:", getattr(audio, "shape", None))
    # --- State initialization/checks ---
    if "stage" not in state:
        state["stage"] = 0
        state["messages"] = []
        state["end_call"] = False
        state["has_car"] = None
        state["close_after_send"] = False
        state["not_interested_count"] = 0
        
        state["already_insurance_rebuttal_count"] = 0
        state["no_response_count"] = 0
        state["interruptions"] = []
    for key, default in [("has_car", None), ("close_after_send", False),
                         ("not_interested_count", 0), ("no_response_count", 0),
                         ("interruptions", [])]:
        if key not in state:
            state[key] = default
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        sf.write(tmp.name, audio, 22050)
    finally:
        try:
            tmp.close()
        except Exception:
            pass
    user_text = ""
    try:
        asr_result = asr_model.transcribe(tmp.name, language="en", temperature=0.0)
        user_text = asr_result.get("text", "").strip()
    except Exception as e:
        print(">>> ASR error:", repr(e))
        user_text = ""
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass
    print(">>> Transcribed user text (main turn only):", repr(user_text))
    if not user_text:
        state["no_response_count"] = state.get("no_response_count", 0) + 1
        if state["no_response_count"] >= 3:
            reply_text = "I'm having trouble hearing you. I'll let you go. Thank you!"
            state["no_answer_detected"] = True
            sr, wav = tts_with_chatterbox(reply_text)
            return wav, state, True, reply_text
        else:
            reply_text = "Sorry, I couldn't hear you. Are you there?"
            sr, wav = tts_with_chatterbox(reply_text)
            return wav, state, False, reply_text
    else:
        state["no_response_count"] = 0
        user_text_lower = user_text.lower()
    if state.get("stage", 0) == 0:
        reply_text = ("Angela here from US Auto Care. I'm calling because auto insurance rates have recently dropped by up to 35%. "
                      "We're helping people check if they can save with this new plan. Do you currently have a car?")
        state["stage"] = 1
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["awaiting_car_confirmation"] = True
        state.setdefault("agent_turn_index", 0)
        state["agent_turn_index_for_car_question"] = state["agent_turn_index"]
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text

    # ----------------- HYBRID CRITICAL PHRASES ---------------

    # 1. Opt-out/DNC keywords (regulatory)
    optout_keywords = [
        "stop calling", "do not call", "don't call", "remove from list", 
        "remove me", "leave me alone"
    ]
    for k in optout_keywords:
        if k in user_text_lower:
            reply_text = "I understand. I'll remove you from the list. Have a great day."
            state["messages"].append(Message(role="assistant", content=reply_text))
            state["optout_detected"] = True
            state["dnc_detected"] = True
            sr, wav = tts_with_chatterbox(reply_text)
    not_interested_keywords = ["not interested", "no thanks", "don't want", "dont want", "no thank you", "not now", "not today"]
    no_car_keywords = ["no car", "do not have a car", "don't have a car", "dont have a car", "i don't own a car", "i do not own a car"]
    have_car_phrases = ["i have a car", "yes i have a car", "yeah i have a car", "yes, i have a car","yes, i have car", "i do have a car", "i have one", "i own a car"]
    already_have_insurance_keywords = [
    "already have insurance",
    "i already have insurance",
    "i have insurance",
    "i'm insured",
    "i am insured",
    "currently insured",
    "already covered",
    "i am already covered",
    "i have coverage",
    "i already have coverage",
    "i have my own insurance",
    "i am already insured",
    "got insurance already",
    "have insurance already"
    ]

    # Only append the main user turn to messages (interruptions are NOT appended here)
    state["messages"].append(Message(role="user", content=user_text))

    # opt-out
    if any(k in user_text_lower for k in optout_keywords):
        reply_text = "I understand. I'll remove you from the list. Have a great day."
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["optout_detected"] = True
        state["dnc_detected"] = True
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text

    # not interested -> rebuttal
    if any(k in user_text_lower for k in not_interested_keywords):
        state["not_interested_count"] = state.get("not_interested_count", 0) + 1
        if state["not_interested_count"] == 1:
            rebuttal = (
                "I understand, but your savings check is completely free—would you like to quickly find out how much you could save? "
                "My verifier can let you know right now."
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        elif state["not_interested_count"] == 2:
            rebuttal = (
                "No problem, just to confirm, this is a free and no-obligation savings check—would you like my verifier to quickly show how much you could save?"
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        else:
            closing = "Of course, thank you for your time. Have a great day."
            state["messages"].append(Message(role="assistant", content=closing))
            state["not_interested_detected"] = True
            sr2, wav2 = tts_with_chatterbox(closing)
            return wav2, state, True, closing

    # callbacks
    callback_keywords = ["call back", "call me back", "call later", "not a good time", "busy right now", "call another time", "try later"]
    if any(k in user_text_lower for k in callback_keywords):
        reply_text = "Understood. I'll note that you'd like us to call back at a better time. Thank you!"
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["callback_requested"] = True
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text

    # no car
    if any(k in user_text_lower for k in no_car_keywords):
        reply_text = "Oh sorry — this offer is only for car owners. Goodbye."
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["no_car_detected"] = True
        # clear awaiting flag since explicit no
        state["awaiting_car_confirmation"] = False
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text

    # has car explicit phrases -> transfer immediately
    if any(k in user_text_lower for k in have_car_phrases):
        reply_text = "Perfect please hold while I transfer you to our verifier so they can finalize your savings."
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["close_after_send"] = True
        state["has_car"] = True
        state["awaiting_car_confirmation"] = False
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text


    if any(k in user_text_lower for k in already_have_insurance_keywords):
        state["already_insurance_rebuttal_count"]  = state.get("already_insurance_rebuttal_count", 0) + 1
        if state["already_insurance_rebuttal_count"] == 1:
            rebuttal = (
                "It’s great that you’re thinking ahead. incase,If we offer you something better, then obviously you’d consider switching if it’s a good deal "
                "right? "
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            state["has_car"] = True
            state["awaiting_car_confirmation"] = False            
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        elif state["already_insurance_rebuttal_count"] == 2:
            rebuttal = (
                "No problem, just to confirm, this is a free and no-obligation savings check—would you like my verifier to quickly show how much you could save?"
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        else:
            closing = "Of course, thank you for your time. Have a great day."
            state["messages"].append(Message(role="assistant", content=closing))
            state["already_insured_detected"] = True
            sr2, wav2 = tts_with_chatterbox(closing)
            return wav2, state, True, closing
    # If user replies with short/ambiguous single words like "yes" or "yeah", do NOT treat as confirmation.
    # Instead, request a brief clarification (this prevents accidental qualification).
    short_yes_tokens = ["yes", "yeah", "yep", "ya"]
    user_tokens = [t.strip(".,!?") for t in user_text_lower.split()]
    # if any(t in short_yes_tokens for t in user_tokens) and len(user_tokens) <= 2 and state.get("awaiting_car_confirmation"):
    #     # Clarify rather than assume
    #     clarification = "Thanks — just to confirm, do you personally own or regularly drive the car?"
    #     state["messages"].append(Message(role="assistant", content=clarification))
    #     # keep awaiting_car_confirmation True (still awaiting explicit confirmation)
    #     sr, wav = tts_with_chatterbox(clarification)
    #     return wav, state, False, clarification

    # clarification
    if "why are you calling" in user_text_lower or "why you call" in user_text_lower or "who are you" in user_text_lower:
        reply_text = ("Sure—this is Angela with US Auto Care. I'm calling because auto insurance rates have dropped and we're helping people check if they can save. Do you currently have a car?")
        state["messages"].append(Message(role="assistant", content=reply_text))
        state["awaiting_car_confirmation"] = True
        state["agent_turn_index_for_car_question"] = state.get("agent_turn_index", 0)
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, False, reply_text



    # 2. Callback/busy/try later keywords
    callback_keywords = [
        "busy", "call back", "call me back", "call later", "try later", "another time",
        "not available", "not a good time", "occupied", "can't talk now", "doing other work", 
        "working", "not possible now", "not possible at the moment", "now is not a good time"
    ]
    for k in callback_keywords:
        if k in user_text_lower:
            reply_text = "Understood. I'll note that you'd like us to call back at a better time. Thank you!"
            state["messages"].append(Message(role="assistant", content=reply_text))
            state["callback_requested"] = True
            sr, wav = tts_with_chatterbox(reply_text)
            return wav, state, True, reply_text

    # 3. (Optional) not_interested keywords — add here for bullet proofing

    # ------------------- LLM INTENT CLASSIFIER -------------------
    context = get_llm_context_for_classification(state["messages"])
    print(context)
    print('############################################################')
    intent, suggested_reply = classify_user_intent_llm(user_text, context)
    print(f"LLM classified intent: {intent} | Reply: {suggested_reply}")

    # Store user message in context
    HARDCODED_RESPONSES = {
        "no_car": "Oh sorry — this offer is only for car owners. Goodbye.",
        "optout": "I understand. I'll remove you from the list. Have a great day.",
        "callback": "Understood. I'll note that you'd like us to call back at a better time. Thank you!",
        "has_car": "Perfect — please hold while I transfer you to our verifier so they can finalize your savings."
        # option to add more standardized responses here
    }

    reply_text = HARDCODED_RESPONSES.get(intent, suggested_reply or "")
    print(f"suggested_reply: {suggested_reply}")

    if intent in ["no_car"]:
        state["no_car_detected"] = True
        state["awaiting_car_confirmation"] = False
        
        state["messages"].append(Message(role="assistant", content=reply_text))
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text
    if intent in ["optout"]:
        state["optout_detected"] = True
        state["dnc_detected"] = True
        state["messages"].append(Message(role="assistant", content=reply_text))
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text
    if intent in ["callback"]:
        state["callback_requested"] = True
        state["messages"].append(Message(role="assistant", content=reply_text))
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text
    if intent in ["has_car"]:
        state["close_after_send"] = True
        state["has_car"] = True
        state["awaiting_car_confirmation"] = False
        state["messages"].append(Message(role="assistant", content=reply_text))
        sr, wav = tts_with_chatterbox(reply_text)
        return wav, state, True, reply_text
    if intent == "ambiguous":
        state["awaiting_car_confirmation"] = True
        state["agent_turn_index_for_car_question"] = state.get("agent_turn_index", 0)
        
        state["messages"].append(Message(role="assistant", content=suggested_reply))
        sr, wav = tts_with_chatterbox(suggested_reply)
        return wav, state, False, suggested_reply
    # Not a hardcoded exit: check if not_interested etc
    if intent == "not_interested":
        state["not_interested_count"] = state.get("not_interested_count", 0) + 1
        if state["not_interested_count"] == 1:
            rebuttal = (
                "I understand, but your savings check is completely free—would you like to quickly find out how much you could save? "
                "My verifier can let you know right now."
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        elif state["not_interested_count"] == 2:
            rebuttal = (
                "No problem, just to confirm, this is a free and no-obligation savings check—would you like my verifier to quickly show how much you could save?"
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        else:
            closing = "Of course, thank you for your time. Have a great day."
            state["messages"].append(Message(role="assistant", content=closing))
            state["not_interested_detected"] = True
            sr2, wav2 = tts_with_chatterbox(closing)
            return wav2, state, True, closing

    # fallback
    # If we've already exhausted the allowed rebuttal(s), do not generate further pushy rebuttals via LLM; close politely.
    if state.get("not_interested_count", 0) >= 1:
        closing = "I understand. Thank you for your time. Have a great day."
        state["messages"].append(Message(role="assistant", content=closing))
        state["not_interested_detected"] = True
        sr, wav = tts_with_chatterbox(closing)
        return wav, state, True, closing
    
    if intent == "already_insured":
        state["already_insured_count"] = state.get("already_insured_count", 0) + 1
        if state["already_insured_count"] == 1:
            rebuttal = (
                "It’s great that you’re thinking ahead. incase,If we offer you something better, then obviously you’d consider switching if it’s a good deal "
                "right?"
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            state["has_car"] = True
            state["awaiting_car_confirmation"] = False
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        elif state["already_insured_count"] == 2:
            rebuttal = (
                "No problem, just to confirm, this is a free and no-obligation savings check—would you like my verifier to quickly show how much you could save?"
            )
            state["messages"].append(Message(role="assistant", content=rebuttal))
            sr, wav = tts_with_chatterbox(rebuttal)
            return wav, state, False, rebuttal
        else:
            closing = "Of course, thank you for your time. Have a great day."
            state["messages"].append(Message(role="assistant", content=closing))
            state["already_insured_detected"] = True
            sr2, wav2 = tts_with_chatterbox(closing)
            return wav2, state, True, closing

    # fallback
    # If we've already exhausted the allowed rebuttal(s), do not generate further pushy rebuttals via LLM; close politely.
    if state.get("already_insured_count", 0) >= 1:
        closing = "I understand. Thank you for your time. Have a great day."
        state["messages"].append(Message(role="assistant", content=closing))
        state["already_insured_detected"] = True
        sr, wav = tts_with_chatterbox(closing)
        return wav, state, True, closing

    # reply_text = generate_reply_from_messages(state["messages"])
    # state["messages"].append(Message(role="assistant", content=reply_text))
    # # any assistant message that's a car question should set awaiting_car_confirmation
    # if "do you currently have a car" in reply_text.lower() or "do you have a car" in reply_text.lower() or "to confirm" in reply_text.lower():
    #     state["awaiting_car_confirmation"] = True
    #     state["agent_turn_index_for_car_question"] = state.get("agent_turn_index", 0)
    # sr, wav = tts_with_chatterbox(reply_text)
    # return wav, state, False, reply_text

# --------------------
@app.websocket("/ws/audio")
async def websocket_audio(websocket: WebSocket):
    await websocket.accept()
    import uuid
    session_id = str(uuid.uuid4())[:8]
    print(f">>> WebSocket connection | Session:  {session_id}")

    state: dict = {}
    buffer: List[np.ndarray] = []
    cooldown_capture: List[np.ndarray] = []
    cooldown_active_capture = False
    state["interruptions"] = []
    SPEAKING_COOLDOWN_SEC = 1.5
    INTERRUPTION_SILENCE_TIMEOUT = 1.9
    state["cooldown_until"] = 0.0
    cooldown_last_capture_time = 0.0

    def transcribe_chunks_sync(chunks: List[np.ndarray]) -> str:
        if not chunks:
            return ""
        arr = np.concatenate(chunks, axis=0).astype(np.float32)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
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

    async def flush_cooldown_capture():
        """
        Wait for agent TTS/cooldown to finish, Then for sufficient silence; then group as one interruption.
        """
        nonlocal cooldown_capture, cooldown_active_capture, cooldown_last_capture_time
        if not cooldown_capture:
            cooldown_active_capture = False
            return
        # 1. Wait for end of agent cooldown
        loop = asyncio.get_event_loop()
        now = loop.time()
        while now < state.get("cooldown_until", 0.0):
            await asyncio.sleep(0.05)
            now = loop.time()
        # 2. Wait for silence or max_wait
        max_wait = 6.0
        waited = 0.0
        poll_interval = 0.15
        while True:
            now = loop.time()
            delta = now - cooldown_last_capture_time
            if delta >= INTERRUPTION_SILENCE_TIMEOUT or waited >= max_wait:
                break
            await asyncio.sleep(poll_interval)
            waited += poll_interval
        try:
            captured_text = await loop.run_in_executor(None, transcribe_chunks_sync, cooldown_capture.copy())
        except Exception as e:
            print(">>> Error transcribing cooldown capture:", e)
            captured_text = ""
        if captured_text and captured_text.strip():
            intr = {
                "text": captured_text.strip(),
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "agent_turn_index": state.get("agent_turn_index", 0)
            }
            state.setdefault("interruptions", []).append(intr)
            print(f">>> Stored single interruption (from cooldown): {captured_text!r} | meta: {intr}")
        else:
            print(">>> Cooldown capture transcribed to empty string; nothing stored.")
        cooldown_capture = []
        cooldown_active_capture = False
        cooldown_last_capture_time = 0.0

    async def send_tts_reply(message: str, end_call: bool):
        """
        Sends TTS and sets agent speaking/cooldown window to true playback length + buffer; after audio is delivered.
        """
        nonlocal cooldown_last_capture_time
        state.setdefault("agent_turn_index", 0)
        state["agent_turn_index"] += 1

        state["is_speaking"] = True

        sr, wav_np = tts_with_chatterbox(message)
        if wav_np is not None:
            speaking_duration = wav_np.shape[-1] / sr
        else:
            speaking_duration = 1.0
        SAFETY_BUFFER = 0.7  # robust for streaming

        await websocket.send_json({"event": "reply_ready", "message": message, "end_call": end_call})
        wav_bytes_io = io.BytesIO()
        wav_to_write = wav_np.T if (wav_np is not None and getattr(wav_np, "ndim", 0) == 2 and wav_np.shape[0] <= 4) else wav_np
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
        # Set cooldown after delivery
        state["cooldown_until"] = asyncio.get_event_loop().time() + speaking_duration + SAFETY_BUFFER
        state["is_speaking"] = False
        if "do you currently have a car" in message.lower() or "do you have a car" in message.lower() or "to confirm" in message.lower():
            state["awaiting_car_confirmation"] = True
            state["agent_turn_index_for_car_question"] = state.get("agent_turn_index", 0)

    try:
        first_reply = "Hello."
        state["stage"] = 0
        state["messages"] = [Message(role="assistant", content=first_reply)]
        state["end_call"] = False
        state["has_car"] = None
        state["close_after_send"] = False
        state["is_speaking"] = False
        state["interruptions"] = []
        state["not_interested_count"] = 0
        state["no_response_count"] = 0
        state["agent_turn_index"] = 0
        state["already_insurance_rebuttal_count"] = 0
        state["awaiting_car_confirmation"] = False
        state["agent_turn_index_for_car_question"] = None

        await send_tts_reply(first_reply, end_call=False)

        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                print(">>> WebSocket disconnected")
                break

            # client signals end of a user turn
            if "text" in msg and msg["text"] == "end_turn":
                now = asyncio.get_event_loop().time()
                if cooldown_active_capture:
                    if now < state.get("cooldown_until", 0.0):
                        wait_for = max(0.0, state.get("cooldown_until", 0.0) - now + 0.01)
                        await asyncio.sleep(wait_for)
                    await flush_cooldown_capture()
                now = asyncio.get_event_loop().time()
                if state.get("is_speaking", False) and not buffer:
                    await asyncio.sleep(0.05)
                    if state.get("is_speaking", False) and not buffer:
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
                    save_call_log(session_id, state["messages"], disposition, interruptions=state.get("interruptions", []))
                    try:
                        await websocket.send_json({
                            "event": "call_ending",
                            "reason": "transfer",
                            "end_call": True,
                            "disposition": disposition["disposition"]
                        })
                    except Exception:
                        pass
                    await asyncio.sleep(5.0)
                    try:
                        await websocket.close()
                    except Exception:
                        pass
                    break

                if end_call:
                    print(f">>> Analyzing disposition | Session: {session_id}")
                    disposition = analyze_disposition_with_llm(state["messages"], state)
                    print(f">>> Disposition:  {disposition['disposition']} ({disposition['confidence']})")
                    save_call_log(session_id, state["messages"], disposition, interruptions=state.get("interruptions", []))
                    await asyncio.sleep(4.0)
                    try:
                        await websocket.close()
                    except Exception:
                        pass
                    break

            elif "bytes" in msg and msg["bytes"] is not None:
                data = msg["bytes"]
                if len(data) == 0:
                    continue
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                now = asyncio.get_event_loop().time()

                if state.get("is_speaking", False) or now < state.get("cooldown_until", 0.0):
                    cooldown_capture.append(audio_chunk)
                    cooldown_active_capture = True
                    cooldown_last_capture_time = now
                    continue

                if cooldown_active_capture and cooldown_capture:
                    await flush_cooldown_capture()
                    buffer.append(audio_chunk)
                    continue

                buffer.append(audio_chunk)

    except WebSocketDisconnect:
        print(">>> WebSocket closed (disconnect)")
        try:
            if cooldown_active_capture and cooldown_capture:
                await flush_cooldown_capture()
        except Exception:
            pass
        if state.get("messages") and len(state["messages"]) > 0:
            try:
                disposition = analyze_disposition_with_llm(state["messages"], state)
                save_call_log(session_id, state["messages"], disposition, interruptions=state.get("interruptions", []))
            except Exception:
                pass
    except Exception as e:
        print(">>> WebSocket error:", repr(e))
        try:
            await websocket.close()
        except Exception:
            pass