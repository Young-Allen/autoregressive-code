import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# =========================
# 配置区域
# =========================
BASE_MODEL = "/mnt/d/models/Qwen2.5-Coder-14B-Instruct"
LORA_PATH = "../output/Qwen2.5-Coder-Frontend/checkpoint-1800"   # 改成你的实际 checkpoint
MAX_NEW_TOKENS = 128

# 是否使用采样
DO_SAMPLE = False
TEMPERATURE = 0.7
TOP_P = 0.9

# 设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# 测试样本
# =========================
example = {
    "instruction": "Generate the next structural skeleton block.",
    "input": """Page type: landing_page
Layout summary: ordered page layout with blocks: hero | content
Block sequence:
hero | content
Current step: 1/2

Global style:
body { background: #333;
 color: #fff;
 font-family: Arial, sans-serif;
 margin: 0;
 padding: 0; }
h1 { font-size: 3em;
 text-align: center; }

Target block style hint:
.hero { height: 50vh;
 background: #000;
 display: flex;
 justify-content: center;
 align-items: center; }

Previous skeleton blocks:
(none)

Next block hint:
hero"""
}

# =========================
# 构造 prompt
# =========================
def build_prompt(tokenizer, example):
    system_prompt = (
        "You are an expert frontend engineer. "
        "Given the page layout context, generate the next structural skeleton block only. "
        "Return only the exact HTML snippet for the next block."
    )

    user_content = f"{example['instruction']}\n\n{example['input']}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return prompt_text


def main():
    print("正在加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        use_fast=False,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("正在加载 base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )

    print("正在加载 LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model.eval()

    prompt_text = build_prompt(tokenizer, example)

    print("\n================ PROMPT ================\n")
    print(prompt_text)

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE if DO_SAMPLE else None,
            top_p=TOP_P if DO_SAMPLE else None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print("\n================ OUTPUT ================\n")
    print(generated_text.strip())


if __name__ == "__main__":
    main()