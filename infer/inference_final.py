import os
import re
import json
from pathlib import Path

import yaml
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 配置区域
# =========================
CONFIG_PATH = "../output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/used_config.yaml"

# 第一阶段 LoRA（先 merge 到基模）
STAGE1_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-Scaffold-Stage1-v5/checkpoint-2000"

# 第二阶段 LoRA（直接挂载推理）
STAGE2_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/checkpoint-500"

USE_STAGE1_LORA = True
USE_STAGE2_LORA = True

DEVICE = "cuda:7"

# =========================
# 示例输入：只需要给网页描述
# =========================
WEBPAGE_IDEA = (
    "Restaurant Website: A warm, inviting design with a high-quality food image as the background. The top navigation bar displays the restaurant's menu, contact information, and online ordering system. The main content area showcases menu items, customer reviews, and special offers. The footer includes a location map, contact form, and social media links."
)

# 第一阶段任务 instruction
STAGE1_INSTRUCTION = (
    "You are a professional frontend code generation expert. "
    "Generate the webpage scaffold structure based on the user's description, including both the scaffold node list and the corresponding scaffold HTML."
)

# 第二阶段任务 instruction
STAGE2_INSTRUCTION = (
    "You are a professional frontend code generation expert. "
    "Generate the full HTML content for the target scaffold node based on the webpage description and the existing scaffold."
)


# =========================
# 工具函数
# =========================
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
    elif text.startswith("```json"):
        text = text[len("```json"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text.strip()


def extract_json_array(text: str):
    """
    从类似：
    Scaffold nodes:
    [ ... ]
    Scaffold HTML:
    <html>...</html>
    中提取 JSON 数组
    """
    pattern = r"Scaffold nodes:\s*(\[[\s\S]*?\])\s*Scaffold HTML:"
    m = re.search(pattern, text)
    if not m:
        raise ValueError("无法从第一阶段输出中解析出 Scaffold nodes。")
    json_str = m.group(1).strip()
    return json.loads(json_str)


def extract_scaffold_html(text: str):
    pattern = r"Scaffold HTML:\s*([\s\S]*)$"
    m = re.search(pattern, text)
    if not m:
        raise ValueError("无法从第一阶段输出中解析出 Scaffold HTML。")
    return m.group(1).strip()


def normalize_html(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def replace_node_in_html(current_html: str, old_node_html: str, new_node_html: str) -> str:
    """
    用字符串精确替换；如果失败，再做一次 normalize 匹配尝试。
    """
    if old_node_html in current_html:
        return current_html.replace(old_node_html, new_node_html, 1)

    # fallback：宽松匹配
    old_norm = normalize_html(old_node_html)
    current_norm = normalize_html(current_html)

    if old_norm in current_norm:
        # 宽松匹配只能说明有对应片段，但无法安全恢复原始缩进
        # 这里仍建议报错，防止误替换
        raise ValueError(
            "检测到可宽松匹配的 scaffold node，但无法安全进行原始字符串替换。"
            "建议让第一阶段 scaffold HTML 与 scaffold nodes 中 node 字符串保持完全一致。"
        )

    raise ValueError(f"未能在 current_html 中找到待替换的 node:\n{old_node_html}")


def build_chat_messages(system_prompt: str, user_content: str):
    return [
        {"role": "system", "content": system_prompt.strip()},
        {"role": "user", "content": user_content.strip()},
    ]


def generate_text(model, tokenizer, messages, device, max_new_tokens=1024, do_sample=True):
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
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

    return {
        "prompt_text": prompt_text,
        "full_text": full_text,
        "raw_text": raw_text,
        "pred": pred,
    }


def build_stage1_user_input(webpage_idea: str) -> str:
    return webpage_idea.strip()


def build_stage2_user_input(webpage_idea: str, scaffold_nodes: list, existing_scaffold: str, node_id: int, node_html: str) -> str:
    nodes_json = json.dumps(scaffold_nodes, ensure_ascii=False, indent=2)

    user_input = (
        f"Webpage idea:\n"
        f"{webpage_idea}\n\n"
        f"Scaffold nodes:\n"
        f"{nodes_json}\n\n"
        f"Existing scaffold:\n"
        f"{existing_scaffold}\n\n"
        f"Target scaffold node id: {node_id}\n"
        f"Target scaffold node:\n"
        f"{node_html}"
    )
    return user_input


def parse_stage1_output(stage1_text: str):
    scaffold_nodes = extract_json_array(stage1_text)
    scaffold_html = extract_scaffold_html(stage1_text)
    return scaffold_nodes, scaffold_html


# =========================
# 主流程
# =========================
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

# 1) 先 merge 第一阶段 LoRA
if USE_STAGE1_LORA:
    print(f"正在强制合并 Stage1 LoRA adapter: {STAGE1_LORA_PATH}")
    model = PeftModel.from_pretrained(model, STAGE1_LORA_PATH)
    model = model.merge_and_unload()
    print("Stage1 LoRA 合并完成。")
else:
    print("不使用 Stage1 LoRA。")

# 2) 再挂载第二阶段 LoRA
if USE_STAGE2_LORA:
    print(f"正在加载 Stage2 LoRA adapter: {STAGE2_LORA_PATH}")
    model = PeftModel.from_pretrained(model, STAGE2_LORA_PATH)
    print("Stage2 LoRA 加载完成。")
else:
    print("不使用 Stage2 LoRA，仅测试 Stage1 merged model。")

model.to(DEVICE)
model.eval()

# =========================
# 第一阶段：生成 scaffold
# =========================
print("\n\n========================= STAGE 1 =========================")
stage1_user_input = build_stage1_user_input(WEBPAGE_IDEA)
stage1_messages = build_chat_messages(STAGE1_INSTRUCTION, stage1_user_input)

stage1_result = generate_text(
    model=model,
    tokenizer=tokenizer,
    messages=stage1_messages,
    device=DEVICE,
    max_new_tokens=1024,
    do_sample=True,
)

print("\n--------------- STAGE1 MESSAGES ---------------")
print(stage1_messages)
print("\n--------------- STAGE1 PROMPT ---------------")
print(stage1_result["prompt_text"])
print("\n--------------- STAGE1 CLEANED OUTPUT ---------------")
print(stage1_result["pred"])

scaffold_nodes, scaffold_html = parse_stage1_output(stage1_result["pred"])

print("\n--------------- PARSED SCAFFOLD NODES ---------------")
print(json.dumps(scaffold_nodes, ensure_ascii=False, indent=2))
print("\n--------------- PARSED SCAFFOLD HTML ---------------")
print(scaffold_html)

# =========================
# 第二阶段：逐 node 扩写
# =========================
print("\n\n========================= STAGE 2 =========================")
current_html = scaffold_html
expanded_node_results = []

for node_item in scaffold_nodes:
    node_id = node_item["node_id"]
    node_html = node_item["node"]

    print(f"\n>>>>>>>>>> 正在扩写 node_id = {node_id} <<<<<<<<<<")

    stage2_user_input = build_stage2_user_input(
        webpage_idea=WEBPAGE_IDEA,
        scaffold_nodes=scaffold_nodes,
        existing_scaffold=current_html,  # 用当前逐步更新后的 HTML
        node_id=node_id,
        node_html=node_html,
    )

    stage2_messages = build_chat_messages(STAGE2_INSTRUCTION, stage2_user_input)

    stage2_result = generate_text(
        model=model,
        tokenizer=tokenizer,
        messages=stage2_messages,
        device=DEVICE,
        max_new_tokens=1024,
        do_sample=True,
    )

    expanded_node_html = stage2_result["pred"].strip()

    print("\n--------------- STAGE2 USER INPUT ---------------")
    print(stage2_user_input)
    print("\n--------------- STAGE2 CLEANED OUTPUT ---------------")
    print(expanded_node_html)

    expanded_node_results.append({
        "node_id": node_id,
        "old_node": node_html,
        "new_node": expanded_node_html,
    })

    # 将当前 node 替换进 current_html，供后续节点继续使用
    current_html = replace_node_in_html(current_html, node_html, expanded_node_html)

# =========================
# 最终结果
# =========================
print("\n\n========================= FINAL RESULT =========================")
print("\n--------------- EXPANDED NODE RESULTS ---------------")
print(json.dumps(expanded_node_results, ensure_ascii=False, indent=2))

print("\n--------------- FINAL HTML ---------------")
print(current_html)


import re
from pathlib import Path

import yaml
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 配置区域
# =========================
CONFIG_PATH = "../output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/used_config.yaml"

# 这里你可以选择：
# 1. 只用基模
# 2. 用 stage1 merge 后的模型
# 3. 再挂 stage2
#
# 如果你想沿用当前两阶段后的模型能力，就保持下面设置
STAGE1_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-Scaffold-Stage1-v5/checkpoint-2000"
STAGE2_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/checkpoint-500"

USE_STAGE1_LORA = True
USE_STAGE2_LORA = True

DEVICE = "cuda:7"


# 修复任务 instruction
REPAIR_INSTRUCTION = (
    "You are a professional frontend code repair expert. "
    "Repair the given HTML so it becomes a complete, valid, directly runnable webpage. "
    "Preserve the original structure, layout, and content as much as possible. "
    "Do not significantly rewrite the page. "
    "Only fix missing dependencies, invalid or incomplete HTML structure, and small code issues. "
    "If Tailwind utility classes are used, make sure the required Tailwind CDN is included. "
    "Return only the repaired full HTML code. "
    "Do not output explanations. "
    "Do not output markdown."
)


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


def maybe_force_basic_html_cleanup(html_text: str) -> str:
    """
    对模型输出再做一次非常轻量的兜底清洗：
    - 去掉可能的多余前后文本
    - 截取 <html ...> 到 </html>
    """
    html_text = html_text.strip()

    m = re.search(r'<!DOCTYPE html>[\s\S]*</html>', html_text, re.IGNORECASE)
    if m:
        return m.group(0).strip()

    m = re.search(r'<html[\s\S]*</html>', html_text, re.IGNORECASE)
    if m:
        return m.group(0).strip()

    return html_text


def build_messages(instruction: str, user_input: str):
    return [
        {"role": "system", "content": instruction.strip()},
        {"role": "user", "content": user_input.strip()},
    ]


def generate_text(model, tokenizer, messages, device, max_new_tokens=2048):
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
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

    return {
        "prompt_text": prompt_text,
        "full_text": full_text,
        "raw_text": raw_text,
        "pred": pred,
    }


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

if USE_STAGE1_LORA:
    print(f"正在强制合并 Stage1 LoRA adapter: {STAGE1_LORA_PATH}")
    model = PeftModel.from_pretrained(model, STAGE1_LORA_PATH)
    model = model.merge_and_unload()
    print("Stage1 LoRA 合并完成。")
else:
    print("不使用 Stage1 LoRA。")

if USE_STAGE2_LORA:
    print(f"正在加载 Stage2 LoRA adapter: {STAGE2_LORA_PATH}")
    model = PeftModel.from_pretrained(model, STAGE2_LORA_PATH)
    print("Stage2 LoRA 加载完成。")
else:
    print("不使用 Stage2 LoRA。")

model.to(DEVICE)
model.eval()

user_input = (
    "Please repair the following HTML and return a directly runnable final HTML file.\n\n"
    "Requirements:\n"
    "- preserve the original overall structure and content\n"
    "- do not significantly change layout semantics\n"
    "- fix incomplete HTML boilerplate if needed\n"
    "- ensure Tailwind CDN is included if Tailwind classes are used\n"
    "- keep the page content as close to the original as possible\n\n"
    "HTML to repair:\n"
    f"{current_html.strip()}"
)

messages = build_messages(REPAIR_INSTRUCTION, user_input)

result = generate_text(
    model=model,
    tokenizer=tokenizer,
    messages=messages,
    device=DEVICE,
    max_new_tokens=2048,
)

repaired_html = maybe_force_basic_html_cleanup(result["pred"])

print("\n=============== MESSAGES ===============")
print(messages)
print("\n=============== PROMPT ===============")
print(result["prompt_text"])
print("\n=============== RAW GENERATED ===============")
print(repr(result["raw_text"]))
print("\n=============== REPAIRED HTML ===============")
print(repaired_html)

save_path = Path("./repaired_final.html").resolve()
with open(save_path, "w", encoding="utf-8") as f:
    f.write(repaired_html)

print(f"\n修复后的 HTML 已保存到: {save_path}")