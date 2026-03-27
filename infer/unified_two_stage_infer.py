import os
import re
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
STAGE2_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/checkpoint-3000"

USE_STAGE1_LORA = True
USE_STAGE2_LORA = True

DEVICE = "cuda:5"

# 是否在调试阶段使用稳定解码。
# 做 Pass@k 时再改成 True 并重复采样即可。
DO_SAMPLE_STAGE1 = True
DO_SAMPLE_STAGE2 = True
DO_SAMPLE_REPAIR = True

OUTPUT_DIR = "./inference_outputs"

# =========================
# 示例输入：只需要给网页描述
# =========================
WEBPAGE_IDEA = (
    "Restaurant Website: A warm, inviting design with a high-quality food image as the background. "
    "The top navigation bar displays the restaurant's menu, contact information, and online ordering system. "
    "The main content area showcases menu items, customer reviews, and special offers. "
    "The footer includes a location map, contact form, and social media links."
)

# 第一阶段任务 instruction
STAGE1_INSTRUCTION = (
    "You are a professional frontend code generation expert."
    "Generate the webpage scaffold structure based on the user's description, including both the scaffold node list and the corresponding scaffold HTML."
)

# 第二阶段任务 instruction
STAGE2_INSTRUCTION = (
    "You are a professional frontend code generation expert. "
    "Generate the full HTML content for the target scaffold node based on the webpage description and the existing scaffold."
)

# 修复任务 instruction
REPAIR_INSTRUCTION = (
    "You are a professional frontend HTML repair and completion expert. "
    "Given the user's original webpage idea and the current generated HTML, repair and complete the page into a real, valid, directly runnable webpage. "
    "Keep the overall structure, major layout blocks, and most existing content as much as possible. "
    "Do not significantly rewrite the whole page from scratch. "
    "Fix invalid or incomplete HTML structure, missing head/body tags, broken nesting, missing dependencies, and small code issues. "
    "Also enrich the page so it truly matches the user's webpage idea, instead of leaving only simple framework placeholders or plain textual descriptions. "
    "If the webpage idea implies visual sections such as hero images, gallery images, listing cards, testimonials, banners, menus, maps, or promotional sections, fill them with realistic runnable HTML content. "
    "If image display is needed, you may use public web image URLs. "
    "If Tailwind utility classes are used, make sure the required Tailwind CDN stylesheet is included. "
    "Return only the repaired full HTML code. Do not output explanations. Do not output markdown."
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
    pattern = r"Scaffold nodes:\s*(\[[\s\S]*?\])\s*Scaffold HTML:"
    m = re.search(pattern, text)
    if not m:
        raise ValueError("无法从第一阶段输出中解析出 Scaffold nodes。")
    return json.loads(m.group(1).strip())



def extract_scaffold_html(text: str):
    pattern = r"Scaffold HTML:\s*([\s\S]*)$"
    m = re.search(pattern, text)
    if not m:
        raise ValueError("无法从第一阶段输出中解析出 Scaffold HTML。")
    return m.group(1).strip()



def normalize_html(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()



def maybe_force_basic_html_cleanup(html_text: str) -> str:
    html_text = html_text.strip()

    m = re.search(r'<!DOCTYPE html>[\s\S]*</html>', html_text, re.IGNORECASE)
    if m:
        return m.group(0).strip()

    m = re.search(r'<html[\s\S]*</html>', html_text, re.IGNORECASE)
    if m:
        return m.group(0).strip()

    m = re.search(r'<body[\s\S]*</body>', html_text, re.IGNORECASE)
    if m:
        body = m.group(0).strip()
        return (
            "<html>\n"
            "  <head>\n"
            "    <link href=\"https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css\" rel=\"stylesheet\" />\n"
            "  </head>\n"
            f"  {body}\n"
            "</html>"
        )

    return html_text



def ensure_renderable_html(html_text: str) -> str:
    html_text = maybe_force_basic_html_cleanup(html_text)

    has_html = bool(re.search(r"<html[\s>].*</html>", html_text, flags=re.IGNORECASE | re.DOTALL))
    has_head = bool(re.search(r"<head[\s>].*</head>", html_text, flags=re.IGNORECASE | re.DOTALL))
    has_body = bool(re.search(r"<body[\s>].*</body>", html_text, flags=re.IGNORECASE | re.DOTALL))
    has_tailwind = "tailwind.min.css" in html_text

    if has_html and has_head and has_body and has_tailwind:
        return html_text

    body_content = html_text
    body_match = re.search(r"<body[^>]*>([\s\S]*)</body>", html_text, flags=re.IGNORECASE)
    if body_match:
        body_content = body_match.group(1).strip()

    title_match = re.search(r"^\s*([A-Za-z0-9 .,'&:-]{3,80})", WEBPAGE_IDEA)
    title = title_match.group(1).strip() if title_match else "Generated Webpage"

    return f'''<html>
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>{title}</title>
    <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet" />
  </head>
  <body>
{body_content}
  </body>
</html>'''.strip()



def replace_node_in_html(current_html: str, old_node_html: str, new_node_html: str) -> str:
    if old_node_html in current_html:
        return current_html.replace(old_node_html, new_node_html, 1)

    old_norm = normalize_html(old_node_html)
    current_norm = normalize_html(current_html)
    if old_norm in current_norm:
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

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        num_beams=1,
        repetition_penalty=1.05,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    if do_sample:
        gen_kwargs.update({"temperature": 0.7, "top_p": 0.9, "top_k": 50})

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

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



def build_stage2_user_input(
    webpage_idea: str,
    scaffold_nodes: list,
    existing_scaffold: str,
    node_id: int,
    node_html: str,
) -> str:
    nodes_json = json.dumps(scaffold_nodes, ensure_ascii=False, indent=2)
    return (
        f"Webpage idea:\n{webpage_idea}\n\n"
        f"Scaffold nodes:\n{nodes_json}\n\n"
        f"Existing scaffold:\n{existing_scaffold}\n\n"
        f"Target scaffold node id: {node_id}\n"
        f"Target scaffold node:\n{node_html}"
    )



def build_repair_user_input(webpage_idea: str, current_html: str) -> str:
    return (
        f"Webpage idea:\n{webpage_idea}\n\n"
        f"Current generated HTML:\n{current_html}\n\n"
        "Requirements:\n"
        "1. Keep the major structure and existing sections as much as possible.\n"
        "2. Fix invalid HTML and make the page directly runnable in a browser.\n"
        "3. Ensure the page truly matches the webpage idea, not just a skeleton.\n"
        "4. Enrich incomplete areas with realistic webpage content.\n"
        "5. If visual images are needed, you may use public image URLs.\n"
        "6. Return only the final full HTML."
    )



def parse_stage1_output(stage1_text: str) -> Tuple[List[Dict[str, Any]], str]:
    scaffold_nodes = extract_json_array(stage1_text)
    scaffold_html = extract_scaffold_html(stage1_text)
    return scaffold_nodes, scaffold_html



def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)



def save_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)



def save_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# =========================
# 主流程
# =========================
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

    output_dir = str(Path(OUTPUT_DIR).resolve())
    ensure_dir(output_dir)

    print("===== Resolved Paths =====")
    print(f"config_path: {config_path}")
    print(f"model_id: {model_id}")
    print(f"stage1_lora_path: {Path(STAGE1_LORA_PATH).resolve()}")
    print(f"stage2_lora_path: {Path(STAGE2_LORA_PATH).resolve()}")
    print(f"output_dir: {output_dir}")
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
        print("不使用 Stage2 LoRA，仅测试 Stage1 merged model。")

    model.to(DEVICE)
    model.eval()

    # Stage 1
    print("\n\n========================= STAGE 1 =========================")
    stage1_user_input = build_stage1_user_input(WEBPAGE_IDEA)
    stage1_messages = build_chat_messages(STAGE1_INSTRUCTION, stage1_user_input)
    stage1_result = generate_text(
        model=model,
        tokenizer=tokenizer,
        messages=stage1_messages,
        device=DEVICE,
        max_new_tokens=1024,
        do_sample=DO_SAMPLE_STAGE1,
    )

    print("\n--------------- STAGE1 CLEANED OUTPUT ---------------")
    print(stage1_result["pred"])

    scaffold_nodes, scaffold_html = parse_stage1_output(stage1_result["pred"])
    save_text(os.path.join(output_dir, "stage1_raw.txt"), stage1_result["pred"])
    save_json(os.path.join(output_dir, "stage1_scaffold_nodes.json"), scaffold_nodes)
    save_text(os.path.join(output_dir, "stage1_scaffold.html"), scaffold_html)

    # Stage 2
    print("\n\n========================= STAGE 2 =========================")
    current_html = scaffold_html
    expanded_node_results: List[Dict[str, Any]] = []

    for node_item in scaffold_nodes:
        node_id = node_item["node_id"]
        node_html = node_item["node"]

        print(f"\n>>>>>>>>>> 正在扩写 node_id = {node_id} <<<<<<<<<<")

        stage2_user_input = build_stage2_user_input(
            webpage_idea=WEBPAGE_IDEA,
            scaffold_nodes=scaffold_nodes,
            existing_scaffold=current_html,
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
            do_sample=DO_SAMPLE_STAGE2,
        )

        expanded_node_html = stage2_result["pred"].strip()
        print("\n--------------- STAGE2 CLEANED OUTPUT ---------------")
        print(expanded_node_html)

        expanded_node_results.append(
            {
                "node_id": node_id,
                "old_node": node_html,
                "new_node": expanded_node_html,
            }
        )

        current_html = replace_node_in_html(current_html, node_html, expanded_node_html)

    current_html = ensure_renderable_html(current_html)
    save_json(os.path.join(output_dir, "stage2_expanded_nodes.json"), expanded_node_results)
    save_text(os.path.join(output_dir, "stage2_full_before_repair.html"), current_html)

    # Repair
    print("\n\n========================= REPAIR =========================")
    repair_user_input = build_repair_user_input(WEBPAGE_IDEA, current_html)
    repair_messages = build_chat_messages(REPAIR_INSTRUCTION, repair_user_input)
    repair_result = generate_text(
        model=model,
        tokenizer=tokenizer,
        messages=repair_messages,
        device=DEVICE,
        max_new_tokens=3072,
        do_sample=DO_SAMPLE_REPAIR,
    )

    repaired_html = ensure_renderable_html(repair_result["pred"])
    save_text(os.path.join(output_dir, "repair_raw.txt"), repair_result["pred"])
    save_text(os.path.join(output_dir, "final_renderable_page.html"), repaired_html)

    print("\n\n========================= FINAL RESULT =========================")
    print("\n--------------- FINAL HTML ---------------")
    print(repaired_html)
    print("\n已保存文件：")
    print(os.path.join(output_dir, "stage1_raw.txt"))
    print(os.path.join(output_dir, "stage1_scaffold_nodes.json"))
    print(os.path.join(output_dir, "stage1_scaffold.html"))
    print(os.path.join(output_dir, "stage2_expanded_nodes.json"))
    print(os.path.join(output_dir, "stage2_full_before_repair.html"))
    print(os.path.join(output_dir, "repair_raw.txt"))
    print(os.path.join(output_dir, "final_renderable_page.html"))


if __name__ == "__main__":
    main()
