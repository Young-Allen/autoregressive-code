import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================
# Config
# =========================
STAGE2_CONFIG_PATH = "../output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/used_config.yaml"
STAGE1_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-Scaffold-Stage1-v5/checkpoint-2000"
STAGE2_LORA_PATH = "/mnt/d/code/Autoregressive-Design-to-Code/output/Qwen2.5-Coder-NodeExpansion-Stage2-v1/checkpoint-3000"
DEVICE = "cuda:7"

WEBPAGE_IDEA = (
    "Restaurant Website: A warm, inviting design with a high-quality food image as the background. "
    "The top navigation bar displays the restaurant's menu, contact information, and online ordering system. "
    "The main content area showcases menu items, customer reviews, and special offers. "
    "The footer includes a location map, contact form, and social media links."
)

STAGE1_INSTRUCTION = (
    "You are a professional frontend code generation expert. "
    "Generate the webpage scaffold structure based on the user's description, "
    "including both the scaffold node list and the corresponding scaffold HTML."
)

STAGE2_INSTRUCTION = (
    "You are a professional frontend code generation expert. "
    "Generate the full HTML content for the target scaffold node based on the webpage description and the existing scaffold."
)

REPAIR_INSTRUCTION = (
    "You are a professional frontend HTML repair and completion expert. "
    "Given the original webpage description and an almost-complete HTML page generated from scaffold expansion, "
    "repair and improve the HTML into a truly renderable, realistic webpage. "
    "Requirements: "
    "1) Keep the overall layout intent and major content structure from the current HTML; do not radically change the page type. "
    "2) Make the final page match the original webpage description more faithfully. "
    "3) Output a complete, directly renderable HTML document only. Include <html>, a Tailwind CSS CDN <link>, and <body>. "
    "4) Fix broken tags, invalid nesting, missing closing tags, and missing required attributes. "
    "5) Replace placeholder or empty visual areas with realistic content. For images, you may use public network image URLs. "
    "6) Do not return a simplistic wireframe. The final page should look like a realistic finished webpage with meaningful sections, text, images, cards, buttons, forms, and footer details when appropriate. "
    "7) Do not add explanations, markdown fences, or comments outside the final HTML."
)

OUTPUT_DIR = Path("./inference_outputs")
STAGE1_MAX_NEW_TOKENS = 1024
STAGE2_MAX_NEW_TOKENS = 768
REPAIR_MAX_NEW_TOKENS = 2048

# Deterministic generation for stable debugging / evaluation.
DO_SAMPLE_STAGE1 = False
DO_SAMPLE_STAGE2 = False
DO_SAMPLE_REPAIR = False


# =========================
# Utils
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
    text = text.replace("<|endoftext|>", "").strip()

    if text.startswith("```html"):
        text = text[len("```html"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text.strip()


def normalize_html(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_json_array(text: str) -> List[Dict]:
    pattern = r"Scaffold nodes:\s*(\[[\s\S]*?\])\s*Scaffold HTML:"
    m = re.search(pattern, text)
    if not m:
        raise ValueError("Unable to parse scaffold nodes from stage1 output.")
    return json.loads(m.group(1).strip())


def extract_scaffold_html(text: str) -> str:
    pattern = r"Scaffold HTML:\s*([\s\S]*)$"
    m = re.search(pattern, text)
    if not m:
        raise ValueError("Unable to parse scaffold HTML from stage1 output.")
    return m.group(1).strip()


def parse_stage1_output(stage1_text: str) -> Tuple[List[Dict], str]:
    scaffold_nodes = extract_json_array(stage1_text)
    scaffold_html = extract_scaffold_html(stage1_text)
    return scaffold_nodes, scaffold_html


def build_chat_messages(system_prompt: str, user_content: str):
    return [
        {"role": "system", "content": system_prompt.strip()},
        {"role": "user", "content": user_content.strip()},
    ]


def generate_text(
    model,
    tokenizer,
    messages,
    device: str,
    max_new_tokens: int,
    do_sample: bool,
) -> Dict[str, str]:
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


def build_stage2_user_input(
    webpage_idea: str,
    scaffold_nodes: List[Dict],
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


def build_repair_user_input(webpage_idea: str, html_before_repair: str) -> str:
    return (
        f"Original webpage description:\n{webpage_idea}\n\n"
        f"Current HTML to repair and complete:\n{html_before_repair}\n\n"
        "Return the final complete HTML only."
    )


def extract_html_document(text: str) -> str:
    text = clean_output(text)
    m = re.search(r"(<html[\s\S]*?</html>)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def extract_node_html(text: str) -> str:
    text = clean_output(text)
    if not text:
        return text

    html_doc = re.search(r"<html[\s\S]*?</html>", text, flags=re.IGNORECASE)
    if html_doc:
        body_match = re.search(r"<body[^>]*>([\s\S]*?)</body>", html_doc.group(0), flags=re.IGNORECASE)
        if body_match:
            inner = body_match.group(1).strip()
            if inner:
                return inner
        return html_doc.group(0).strip()

    return text.strip()


def inject_tailwind_link(head_html: str) -> str:
    if "tailwind.min.css" in head_html:
        return head_html
    return head_html + '\n    <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet" />'


def ensure_renderable_html(html_text: str) -> str:
    html_text = extract_html_document(html_text)

    if "<html" not in html_text.lower():
        body_content = html_text
        html_text = (
            "<html>\n"
            "  <head>\n"
            '    <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet" />\n'
            "  </head>\n"
            f"  <body>\n{body_content}\n  </body>\n"
            "</html>"
        )

    if "<head" not in html_text.lower():
        html_text = re.sub(
            r"<html([^>]*)>",
            "<html\\1>\n  <head>\n  </head>",
            html_text,
            count=1,
            flags=re.IGNORECASE,
        )

    html_text = re.sub(
        r"(<head[^>]*>)([\s\S]*?)(</head>)",
        lambda m: f"{m.group(1)}{inject_tailwind_link(m.group(2))}\n  {m.group(3)}",
        html_text,
        count=1,
        flags=re.IGNORECASE,
    )

    if "<body" not in html_text.lower():
        body_insert_point = re.search(r"</head>", html_text, flags=re.IGNORECASE)
        if body_insert_point:
            idx = body_insert_point.end()
            html_text = html_text[:idx] + "\n  <body>\n  </body>" + html_text[idx:]

    return html_text.strip()


def make_slot_html(scaffold_html: str, scaffold_nodes: List[Dict]) -> Tuple[str, Dict[int, str]]:
    slot_html = scaffold_html
    slot_map: Dict[int, str] = {}

    for node in scaffold_nodes:
        node_id = int(node["node_id"])
        node_html = str(node["node"])
        slot_token = f"<!--NODE_SLOT_{node_id}-->"
        if node_html in slot_html:
            slot_html = slot_html.replace(node_html, slot_token, 1)
            slot_map[node_id] = slot_token
        else:
            raise ValueError(
                f"Node html for node_id={node_id} was not found in scaffold_html exactly. "
                "Please ensure stage1 scaffold HTML contains the exact node strings from scaffold nodes."
            )

    return slot_html, slot_map


def fill_slot_html(slot_html: str, slot_token: str, replacement_html: str) -> str:
    if slot_token not in slot_html:
        raise ValueError(f"Slot token not found: {slot_token}")
    return slot_html.replace(slot_token, replacement_html, 1)


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# =========================
# Main
# =========================
def main() -> None:
    config_path = Path(STAGE2_CONFIG_PATH).resolve()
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

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=cfg["tokenizer"]["use_fast"],
        trust_remote_code=cfg["tokenizer"]["trust_remote_code"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = cfg["tokenizer"]["padding_side"]

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=model_dtype,
        trust_remote_code=cfg["model"]["trust_remote_code"],
    )

    print("Merging stage1 LoRA into base model...")
    model = PeftModel.from_pretrained(model, STAGE1_LORA_PATH)
    model = model.merge_and_unload()

    print("Loading stage2 LoRA on top of stage1-merged model...")
    model = PeftModel.from_pretrained(model, STAGE2_LORA_PATH)
    model = model.to(DEVICE)
    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------- Stage 1: scaffold generation --------
    print("\n========== STAGE 1: SCAFFOLD GENERATION ==========")
    stage1_messages = build_chat_messages(
        STAGE1_INSTRUCTION,
        build_stage1_user_input(WEBPAGE_IDEA),
    )
    stage1_result = generate_text(
        model,
        tokenizer,
        stage1_messages,
        DEVICE,
        max_new_tokens=STAGE1_MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE_STAGE1,
    )
    print(stage1_result["pred"])
    save_text(OUTPUT_DIR / "stage1_raw.txt", stage1_result["pred"])

    scaffold_nodes, scaffold_html = parse_stage1_output(stage1_result["pred"])
    save_text(OUTPUT_DIR / "stage1_scaffold_nodes.json", json.dumps(scaffold_nodes, ensure_ascii=False, indent=2))
    save_text(OUTPUT_DIR / "stage1_scaffold.html", scaffold_html)

    slot_html, slot_map = make_slot_html(scaffold_html, scaffold_nodes)
    current_html = slot_html

    # -------- Stage 2: node expansion --------
    print("\n========== STAGE 2: NODE EXPANSION ==========")
    stage2_outputs = []
    for node in scaffold_nodes:
        node_id = int(node["node_id"])
        node_html = str(node["node"])
        stage2_user_input = build_stage2_user_input(
            WEBPAGE_IDEA,
            scaffold_nodes,
            existing_scaffold=current_html,
            node_id=node_id,
            node_html=node_html,
        )
        stage2_messages = build_chat_messages(STAGE2_INSTRUCTION, stage2_user_input)
        stage2_result = generate_text(
            model,
            tokenizer,
            stage2_messages,
            DEVICE,
            max_new_tokens=STAGE2_MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE_STAGE2,
        )

        expanded_node_html = extract_node_html(stage2_result["pred"])
        if not expanded_node_html:
            expanded_node_html = node_html

        current_html = fill_slot_html(current_html, slot_map[node_id], expanded_node_html)
        stage2_outputs.append(
            {
                "node_id": node_id,
                "original_node": node_html,
                "expanded_node": expanded_node_html,
            }
        )

        print(f"\n[Expanded node {node_id}]\n{expanded_node_html}\n")

    current_html = ensure_renderable_html(current_html)
    save_text(OUTPUT_DIR / "stage2_expanded_nodes.json", json.dumps(stage2_outputs, ensure_ascii=False, indent=2))
    save_text(OUTPUT_DIR / "stage2_full_before_repair.html", current_html)

    # -------- Repair / completion --------
    print("\n========== REPAIR / COMPLETION ==========")
    repair_messages = build_chat_messages(
        REPAIR_INSTRUCTION,
        build_repair_user_input(WEBPAGE_IDEA, current_html),
    )
    repair_result = generate_text(
        model,
        tokenizer,
        repair_messages,
        DEVICE,
        max_new_tokens=REPAIR_MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE_REPAIR,
    )
    final_html = ensure_renderable_html(repair_result["pred"])
    save_text(OUTPUT_DIR / "final_renderable_page.html", final_html)

    print("\n========== FINAL HTML ==========")
    print(final_html)
    print(f"\nSaved outputs to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
