import os
from pathlib import Path

import yaml
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 配置区域
# =========================
CONFIG_PATH = "../output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/used_config.yaml"

# 第一阶段 LoRA（先合并到基模）
STAGE1_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-Scaffold-Stage1-v5/checkpoint-2000"

# 第二阶段 LoRA（直接加载用于推理）
STAGE2_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/checkpoint-500"

USE_STAGE1_LORA = True
USE_STAGE2_LORA = True

DEVICE = "cuda:5"

example = {
    "instruction": (
        "You are a professional frontend code generation expert. Generate the full HTML content for the target scaffold node based on the webpage description and the existing scaffold."
    ),
    "input": (
        "Webpage idea:\n"
        "Gaming Company: A modern, vibrant design with a bold, center-aligned logo and a top navigation menu for games, news, and community. "
        "The site features a scrolling banner for displaying game trailers, and a footer for social media links and contact information.\n\n"
        "Scaffold nodes:\n"
        "[\n"
        "  {\n"
        "    \"node_id\": 0,\n"
        "    \"node\": \"<header class=\\\"bg-red-500 text-white p-4 flex justify-between items-center\\\"></header>\"\n"
        "  },\n"
        "  {\n"
        "    \"node_id\": 1,\n"
        "    \"node\": \"<main class=\\\"container mx-auto p-4\\\"></main>\"\n"
        "  }\n"
        "]\n\n"
        "Existing scaffold:\n"
        "<html>\n"
        "  <link href=\"https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css\" rel=\"stylesheet\" />\n"
        "  <body class=\"bg-gray-100\">\n"
        "    <header class=\"bg-red-500 text-white p-4 flex justify-between items-center\"></header>\n"
        "    <main class=\"container mx-auto p-4\"></main>\n"
        "  </body>\n"
        "</html>\n\n"
        "Target scaffold node id: 0\n"
        "Target scaffold node:\n"
        "<header class=\"bg-red-500 text-white p-4 flex justify-between items-center\"></header>"
    ),
}

example1 = {
    "instruction": (
        "You are a professional frontend code generation expert. Generate the webpage scaffold structure based on the user's description, including both the scaffold node list and the corresponding scaffold HTML."
    ),
    "input": (
        "Real Estate Brokerage: A multi-column layout featuring prominent images and details of properties for sale or rent. A search bar is located in the top right corner, along with user account information. The footer includes links to testimonials, FAQs, and social media."
    ),
}

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(base_dir: Path, path_str: str) -> str:
    path = Path(path_str)
    if path.is_absolute():
        return str(path.resolve())

    candidates = [
        base_dir / path,
        base_dir.parent / path,
        Path.cwd() / path,
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())

    return str((base_dir / path).resolve())


def clean_output(text: str) -> str:
    text = text.replace("<|im_end|>", "").strip()

    if text.startswith("```html"):
        text = text[len("```html"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text.strip()


def build_messages(example: dict, cfg: dict):
    system_prompt = cfg["prompt"]["system_prompt"].strip()
    use_dataset_instruction = cfg["prompt"].get("use_dataset_instruction", False)

    sample_instruction = str(example.get("instruction", "")).strip()
    if use_dataset_instruction and sample_instruction:
        final_system_prompt = sample_instruction
    else:
        final_system_prompt = system_prompt

    user_content = str(example["input"]).strip()

    return [
        {"role": "system", "content": final_system_prompt},
        {"role": "user", "content": user_content},
    ]


def main():
    config_path = Path(CONFIG_PATH).resolve()
    config_dir = config_path.parent
    cfg = load_yaml(str(config_path))

    model_id = resolve_path(config_dir, cfg["paths"]["model_id"])

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model_dtype = dtype_map[cfg["model"]["dtype"]]

    print("===== Resolved Paths =====")
    print(f"config_path: {config_path}")
    print(f"model_id: {model_id}")
    print(f"stage1_lora_path: {Path(STAGE1_LORA_PATH).resolve()}")
    print(f"stage2_lora_path: {Path(STAGE2_LORA_PATH).resolve()}")
    print("==========================\n")

    print("正在加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=cfg["tokenizer"]["use_fast"],
        trust_remote_code=cfg["tokenizer"]["trust_remote_code"],
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = cfg["tokenizer"]["padding_side"]

    print("正在加载 base model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=model_dtype,
        trust_remote_code=cfg["model"]["trust_remote_code"],
    )

    # =========================
    # 先合并第一阶段 LoRA
    # =========================
    if USE_STAGE1_LORA:
        print(f"正在强制合并 Stage1 LoRA adapter: {STAGE1_LORA_PATH}")
        model = PeftModel.from_pretrained(model, STAGE1_LORA_PATH)
        model = model.merge_and_unload()
        print("Stage1 LoRA 合并完成。")
    else:
        print("不使用 Stage1 LoRA。")

    # =========================
    # 再加载第二阶段 LoRA
    # 注意：第二阶段 LoRA 不 merge，直接挂载推理
    # =========================
    if USE_STAGE2_LORA:
        print(f"正在加载 Stage2 LoRA adapter: {STAGE2_LORA_PATH}")
        model = PeftModel.from_pretrained(model, STAGE2_LORA_PATH)
        print("Stage2 LoRA 加载完成。")
    else:
        print("不使用 Stage2 LoRA，仅测试 Stage1 merged model。")

    # 最后统一放到 GPU
    model.to(DEVICE)
    model.eval()

    messages = build_messages(example1, cfg)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    print("\n=============== MESSAGES ===============")
    print(messages)
    print("\n=============== PROMPT ===============")
    print(prompt_text)

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            num_beams=1,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    pred = clean_output(raw_text)
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=False)

    print("\n=============== FULL OUTPUT ===============")
    print(full_text)
    print("\n=============== RAW GENERATED ===============")
    print(repr(raw_text))
    print("\n=============== CLEANED OUTPUT ===============")
    print(pred)


if __name__ == "__main__":
    main()