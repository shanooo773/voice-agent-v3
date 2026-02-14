
import torch
import whisper
import gradio as gr
from pathlib import Path
from pydub import AudioSegment
import tempfile
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

whisper_model_name = "medium"  
print(f"Loading Whisper model: {whisper_model_name}")
asr_model = whisper.load_model(whisper_model_name, device=device)


# LLM_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
# print(f"Loading LLM: {LLM_NAME}")
# tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
# llm_model = AutoModelForCausalLM.from_pretrained(
#     LLM_NAME,
#     dtype=torch.float16 if device.startswith("cuda") else torch.float32,
#     device_map=device,
# )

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
    device_map="cuda",   # or "auto"
)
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

def generate_reply(user_text: str) -> str:
    system_prompt = (
         "You are a helpful assistant. "
    "Answer briefly (1–3 sentences). "
    "Do not use emojis, hashtags, or social-media style language. "
    "Be clear and direct."
    )

    prompt = f"{system_prompt}\n\nUser: {user_text}\nAssistant:"

    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=150,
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

# def generate_reply(user_text: str) -> str:
#     system_prompt = (
#         "You are a helpful AI assistant. "
#         "You will receive exactly one question from the user. "
#         "Your task is to answer ONLY that question in 3–5 sentences. "
#         "Do NOT invent any additional questions or instructions. "
#         "Do NOT output any more 'Instruction:' or 'Response:' lines. "
#         "Just answer the user's question directly."
#     )

#     prompt = f"{system_prompt}\n\nQuestion: {user_text}\nAnswer:"

#     inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)

#     with torch.no_grad():
#         output = llm_model.generate(
#             **inputs,
#             max_new_tokens=120,      # smaller limit; less room to ramble
#             do_sample=True,
#             temperature=0.6,         # a bit lower → more focused
#             top_p=0.9,
#             pad_token_id=tokenizer.eos_token_id,
#         )

#     full_text = tokenizer.decode(output[0], skip_special_tokens=True)

#     # Extract only the part after "Answer:"
#     if "Answer:" in full_text:
#         reply = full_text.split("Answer:", 1)[-1].strip()
#     else:
#         # Fallback: remove the prompt bit if it got echoed
#         reply = full_text.replace(system_prompt, "").strip()

#     return reply
def handle_voice_chat(audio_file, messages):

    if messages is None:
        messages = []

    if audio_file is None:
        return messages, "No audio received."
    if isinstance(audio_file, dict):
        file_path = audio_file.get("name") or audio_file.get("path")
    else:
        file_path = audio_file

    if not file_path:
        return messages, "Invalid audio input."

    path = Path(file_path)
    if not path.exists():
        return messages, f"File not found: {path}"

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
        return messages, f"ASR error: {e}"

    if not user_text:
        return messages, "Could not understand audio."

    status = "Generating response..."
    print(f"User text: {user_text}")

    messages.append({"role": "user", "content": user_text})

    try:
        reply = generate_reply(user_text)
    except Exception as e:
        return messages, f"LLM error: {e}"

    messages.append({"role": "assistant", "content": reply})
    status = "Done"

    return messages, status

with gr.Blocks() as demo:
    gr.Markdown("# Voice Chat: Whisper (ASR) + TinyLlama (LLM)")

    with gr.Row():
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Speak or upload, then click 'Send Voice Message'",
        )

    status_box = gr.Textbox(label="Status", value="Idle", interactive=False)

    chat = gr.Chatbot(label="Conversation", height=400)

    submit_btn = gr.Button("Send Voice Message")

    submit_btn.click(
        fn=handle_voice_chat,
        inputs=[audio_input, chat],
        outputs=[chat, status_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
