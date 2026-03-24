import os
from pathlib import Path

import yaml
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 配置区域
# =========================
CONFIG_PATH = "../output/Qwen2.5-Coder-Scaffold-Stage1-v5/used_config.yaml"
LORA_PATH = "../output/Qwen2.5-Coder-Scaffold-Stage1-v5/checkpoint-3000"
USE_LORA = True
DEVICE = "cuda:7"

example = {
    "instruction": (
        "You are a professional frontend code generation expert. Generate the webpage scaffold structure based on the user's description, including both the scaffold node list and the corresponding scaffold HTML."
    ),
    "input": (
        "Non-profit Organization: A design with a header image, a centered logo, and a top navigation menu for About, Get Involved, and Stories. A two-column layout showcases recent projects and fundraising events, and a footer includes links for donating, volunteering, and social media."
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
    print(f"lora_path: {Path(LORA_PATH).resolve()}")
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
    ).to(DEVICE)

    if USE_LORA:
        print(f"正在加载 LoRA adapter: {Path(LORA_PATH).resolve()}")
        model = PeftModel.from_pretrained(model, LORA_PATH).to(DEVICE)
        # # 验证 LoRA 权重是否加载到内存且非空
        # with torch.no_grad():
        #     for name, param in model.named_parameters():
        #         if "lora_A" in name:
        #             p_sum = param.sum().item()
        #             p_std = param.std().item()
        #             print(f"DEBUG: Layer {name} | Sum: {p_sum:.6f} | Std: {p_std:.6f}")
        #             if p_sum == 0 and p_std == 0:
        #                 print("⚠️ 警告：检测到 LoRA 权重为全 0，权重文件可能损坏或加载失败。")
        #             break
    else:
        print("当前使用基座模型裸测")

    model.eval()

    messages = build_messages(example, cfg)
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
            max_new_tokens=256,
            do_sample=False,
            # temperature=0.4,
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
