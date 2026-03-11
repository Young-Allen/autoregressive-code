import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup, Tag, Comment
from datasets import load_dataset
from tqdm import tqdm


# -----------------------------
# 基础工具
# -----------------------------

def normalize_whitespace(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def safe_get_text(tag: Tag, max_len: int = 300) -> str:
    text = normalize_whitespace(tag.get_text(" ", strip=True))
    return text[:max_len]


def tag_to_compact_html(tag: Tag) -> str:
    html = str(tag)
    html = re.sub(r">\s+<", "><", html)
    html = normalize_whitespace(html)
    return html


def clean_css(css: str) -> str:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return normalize_whitespace(css)


def is_meaningful_text(text: str) -> bool:
    if not text:
        return False
    bad_patterns = [
        "lorem ipsum",
        "placeholder",
        "dummy text",
    ]
    lower = text.lower()
    return not any(p in lower for p in bad_patterns)


# -----------------------------
# HTML 解析与清洗
# -----------------------------

def extract_style_and_body(raw_html: str) -> Tuple[str, str]:
    soup = BeautifulSoup(raw_html, "lxml")

    # 删除注释
    for c in soup.find_all(string=lambda x: isinstance(x, Comment)):
        c.extract()

    # 提取所有 style
    style_texts = []
    for style_tag in soup.find_all("style"):
        style_texts.append(style_tag.get_text("\n", strip=True))
        style_tag.decompose()

    # 删除 script / noscript / iframe / meta / link
    for tag_name in ["script", "noscript", "iframe", "meta", "link"]:
        for t in soup.find_all(tag_name):
            t.decompose()

    body = soup.body
    if body is None:
        # 有些样本没有完整 html/body，退化处理
        body_html = str(soup)
    else:
        body_html = "".join(str(x) for x in body.contents)

    style_text = clean_css("\n".join(style_texts))
    body_html = normalize_whitespace(body_html)

    return style_text, body_html


def parse_body_soup(body_html: str) -> BeautifulSoup:
    wrapper = f"<body>{body_html}</body>"
    return BeautifulSoup(wrapper, "lxml")


# -----------------------------
# 页面结构分析
# -----------------------------

SECTION_KEYWORDS = {
    "header": ["header", "navbar", "nav", "topbar"],
    "hero": ["hero", "banner", "jumbotron", "masthead"],
    "features": ["feature", "features", "service", "services"],
    "cards": ["card", "cards", "grid", "list"],
    "pricing": ["pricing", "price", "plan", "plans"],
    "faq": ["faq", "question", "accordion"],
    "testimonial": ["testimonial", "review", "reviews"],
    "form": ["form", "login", "signup", "register", "contact"],
    "footer": ["footer"],
    "sidebar": ["sidebar", "aside", "panel"],
    "slider": ["slider", "carousel", "slide"],
    "content": ["content", "main", "article"],
}


def infer_page_type(body_soup: BeautifulSoup) -> str:
    text = body_soup.get_text(" ", strip=True).lower()
    text = normalize_whitespace(text)

    if any(k in text for k in ["pricing", "features", "testimonial", "get started"]):
        return "landing_page"
    if any(k in text for k in ["dashboard", "analytics", "revenue", "chart"]):
        return "dashboard"
    if any(k in text for k in ["blog", "article", "read more"]):
        return "blog"
    if any(k in text for k in ["login", "sign in", "password", "register"]):
        return "auth_page"
    return "generic_webpage"


def infer_block_type(tag: Tag) -> str:
    attrs = " ".join([
        tag.name or "",
        tag.get("id", "") or "",
        " ".join(tag.get("class", [])) if tag.get("class") else "",
        tag.get("role", "") or "",
        safe_get_text(tag, max_len=80),
    ]).lower()

    for block_type, keywords in SECTION_KEYWORDS.items():
        if any(k in attrs for k in keywords):
            return block_type

    if tag.name == "header":
        return "header"
    if tag.name == "footer":
        return "footer"
    if tag.name == "nav":
        return "navbar"
    if tag.name == "section":
        return "section"
    if tag.name == "aside":
        return "sidebar"
    if tag.name == "main":
        return "content"

    return "content"


def summarize_layout(blocks: List[Dict[str, Any]]) -> str:
    block_types = [b["block_type"] for b in blocks]
    if len(block_types) == 2 and "slider" in block_types and "sidebar" in block_types:
        return "two-column layout with left slider and right sidebar"
    return "ordered page layout with blocks: " + " | ".join(block_types)


# -----------------------------
# 切块逻辑
# -----------------------------

def count_dom_nodes(tag: Tag) -> int:
    count = 1
    for child in tag.children:
        if isinstance(child, Tag):
            count += count_dom_nodes(child)
    return count


def is_repetitive_item(tag: Tag) -> bool:
    """
    判断是否像单个 card/item，不适合直接作为页面主 block。
    """
    attrs = " ".join([
        tag.name or "",
        tag.get("id", "") or "",
        " ".join(tag.get("class", [])) if tag.get("class") else "",
    ]).lower()

    item_keywords = ["item", "card", "entry", "tile"]
    return any(k in attrs for k in item_keywords) and count_dom_nodes(tag) < 15


def get_candidate_blocks(body_soup: BeautifulSoup) -> List[Tag]:
    body = body_soup.body
    if body is None:
        return []

    direct_children = [c for c in body.children if isinstance(c, Tag)]

    # 过滤空节点
    direct_children = [c for c in direct_children if safe_get_text(c) or c.find(True)]

    # 如果 body 下面已经有多个一级块，优先使用一级块
    if len(direct_children) >= 2:
        return direct_children

    # 如果 body 只有一个大容器，往下一层切
    if len(direct_children) == 1:
        root = direct_children[0]
        second_level = [c for c in root.children if isinstance(c, Tag)]
        second_level = [c for c in second_level if safe_get_text(c) or c.find(True)]
        if len(second_level) >= 2:
            return second_level
        return [root]

    return []


def split_large_block(tag: Tag, max_nodes: int = 80) -> List[Tag]:
    """
    如果块太大，尝试按其直接子节点再切一层。
    """
    if count_dom_nodes(tag) <= max_nodes:
        return [tag]

    children = [c for c in tag.children if isinstance(c, Tag)]
    children = [c for c in children if safe_get_text(c) or c.find(True)]

    if len(children) >= 2:
        return children

    return [tag]


def build_blocks(body_html: str) -> List[Dict[str, Any]]:
    body_soup = parse_body_soup(body_html)
    candidates = get_candidate_blocks(body_soup)

    final_tags: List[Tag] = []
    for tag in candidates:
        parts = split_large_block(tag)
        for p in parts:
            # 过滤过小/过碎的重复元素
            if is_repetitive_item(p):
                continue
            html = tag_to_compact_html(p)
            text = safe_get_text(p)
            if len(html) < 20:
                continue
            if not is_meaningful_text(text) and len(html) < 80:
                continue
            final_tags.append(p)

    blocks = []
    for idx, tag in enumerate(final_tags):
        block_html = tag_to_compact_html(tag)
        block_type = infer_block_type(tag)
        blocks.append({
            "block_index": idx,
            "block_type": block_type,
            "markup": block_html,
            "text_preview": safe_get_text(tag, max_len=120),
            "num_nodes": count_dom_nodes(tag),
        })

    return blocks


# -----------------------------
# 数据质量过滤
# -----------------------------

def page_quality_ok(style_text: str, body_html: str, blocks: List[Dict[str, Any]]) -> Tuple[bool, str]:
    if not body_html or len(body_html) < 30:
        return False, "empty_body"

    if len(blocks) < 2:
        return False, "too_few_blocks"

    if len(blocks) > 12:
        return False, "too_many_blocks"

    total_html_len = sum(len(b["markup"]) for b in blocks)
    if total_html_len < 80:
        return False, "too_short"

    return True, "ok"


# -----------------------------
# Manifest 构造
# -----------------------------

def build_page_manifest(sample_id: str, image: Any, raw_html: str) -> Optional[Dict[str, Any]]:
    style_text, body_html = extract_style_and_body(raw_html)
    body_soup = parse_body_soup(body_html)
    page_type = infer_page_type(body_soup)
    blocks = build_blocks(body_html)

    ok, reason = page_quality_ok(style_text, body_html, blocks)
    if not ok:
        return None

    sections = [b["block_type"] for b in blocks]
    layout_summary = summarize_layout(blocks)

    return {
        "page_id": sample_id,
        "source": "WebSight",
        "page_type": page_type,
        "layout_summary": layout_summary,
        "global_style": style_text,
        "sections": sections,
        "num_blocks": len(blocks),
        "blocks": blocks,
        "raw_body": body_html,
    }


# -----------------------------
# SFT 样本构造
# -----------------------------

def build_instruction() -> str:
    return "Generate the next frontend block."


def build_input_text(manifest: Dict[str, Any], step_idx: int) -> str:
    """
    step_idx: 当前要预测的 block index
    """
    sections = " | ".join(manifest["sections"])
    prev_blocks = manifest["blocks"][:step_idx]
    next_block = manifest["blocks"][step_idx]

    if prev_blocks:
        prev_text = "\n\n".join(
            f"[BLOCK {b['block_index']} | {b['block_type']}]\n{b['markup']}"
            for b in prev_blocks
        )
    else:
        prev_text = "(none)"

    input_text = f"""Page type: {manifest['page_type']}
Layout summary: {manifest['layout_summary']}
Global style:
{manifest['global_style'] if manifest['global_style'] else '(none)'}

Block sequence:
{sections}

Current step: {step_idx + 1}/{manifest['num_blocks']}

Previous blocks:
{prev_text}

Next block hint:
{next_block['block_type']}"""

    return normalize_whitespace(input_text)


def build_sft_examples_from_manifest(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    examples = []
    for step_idx, block in enumerate(manifest["blocks"]):
        examples.append({
            "id": f"{manifest['page_id']}_block_{step_idx}",
            "instruction": build_instruction(),
            "input": build_input_text(manifest, step_idx),
            "output": block["markup"],
            "meta": {
                "page_id": manifest["page_id"],
                "page_type": manifest["page_type"],
                "block_index": step_idx,
                "num_blocks": manifest["num_blocks"],
                "block_type": block["block_type"],
                "sections": manifest["sections"],
            }
        })
    return examples


# -----------------------------
# 主流程
# -----------------------------

def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def process_dataset_local(
    local_dir: str,
    out_dir: str,
    max_samples: Optional[int] = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    print("Loading local parquet files...")

    ds = load_dataset(
        "parquet",
        data_files=os.path.join(local_dir, "data/*.parquet"),
        split="train"
    )

    manifests: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []

    total = len(ds) if max_samples is None else min(len(ds), max_samples)

    for i in tqdm(range(total), desc="Processing WebSight"):
        item = ds[i]

        raw_html = item.get("text", "")
        image = item.get("image", None)

        if not raw_html or "<html" not in raw_html.lower():
            continue

        page_id = f"websight_{i:08d}"
        manifest = build_page_manifest(page_id, image, raw_html)

        if manifest is None:
            continue

        manifests.append(manifest)
        train_rows.extend(build_sft_examples_from_manifest(manifest))

    manifest_path = os.path.join(out_dir, "page_manifest.jsonl")
    train_path = os.path.join(out_dir, "train.jsonl")

    save_jsonl(manifest_path, manifests)
    save_jsonl(train_path, train_rows)

    print(f"Saved manifests: {manifest_path} ({len(manifests)} pages)")
    print(f"Saved train data: {train_path} ({len(train_rows)} samples)")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--local_dir",
        type=str,
        required=True,
        help="Path to local WebSight folder"
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=200
    )

    args = parser.parse_args()

    process_dataset_local(
        local_dir=args.local_dir,
        out_dir=args.out_dir,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()