
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def load_llm(device: str = "cuda"):
    print(f"Loading LLM: {MODEL_NAME} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        device_map=device,
    )
    return tokenizer, model

def generate_reply(tokenizer, model, user_text: str) -> str:
    system_prompt = "You are a helpful, concise AI assistant. Answer clearly in one or two paragraphs."

    # Simple chat-style prompt without repeating [INST] blocks
    prompt = f"{system_prompt}\nUser: {user_text}\nAssistant:"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output[0], skip_special_tokens=True)

    # Extract text after the last "Assistant:"
    if "Assistant:" in full_text:
        reply = full_text.split("Assistant:")[-1].strip()
    else:
        reply = full_text.strip()

    return reply

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, mdl = load_llm(device)
    ans = generate_reply(tok, mdl, "Hello, who are you?")
    print("LLM reply:", ans)
