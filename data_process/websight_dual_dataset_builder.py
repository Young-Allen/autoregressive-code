import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from bs4 import BeautifulSoup, Comment, Tag
from datasets import load_dataset
from tqdm import tqdm


# ============================================================
# Basic text / html utilities
# ============================================================

def normalize_whitespace(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def compact_html(html: str) -> str:
    html = re.sub(r">\s+<", "><", html)
    return normalize_whitespace(html)

def safe_text(tag: Tag, max_len: int = 240) -> str:
    txt = normalize_whitespace(tag.get_text(" ", strip=True))
    return txt[:max_len]

def has_semantic_keyword(text: str, keywords: List[str]) -> bool:
    low = text.lower()
    return any(k in low for k in keywords)


# ============================================================
# HTML extraction / cleaning
# ============================================================

def extract_style_and_body(raw_html: str) -> Tuple[str, str]:
    soup = BeautifulSoup(raw_html, "lxml")

    for c in soup.find_all(string=lambda x: isinstance(x, Comment)):
        c.extract()

    styles = []
    for style_tag in soup.find_all("style"):
        styles.append(style_tag.get_text("\n", strip=True))
        style_tag.decompose()

    for tag_name in ["script", "noscript", "iframe", "meta", "link", "svg"]:
        for t in soup.find_all(tag_name):
            t.decompose()

    body = soup.body
    if body is None:
        body_html = str(soup)
    else:
        body_html = "".join(str(x) for x in body.contents)

    style_text = normalize_whitespace("\n".join(styles))
    body_html = normalize_whitespace(body_html)
    return style_text, body_html

def parse_body_soup(body_html: str) -> BeautifulSoup:
    return BeautifulSoup(f"<body>{body_html}</body>", "lxml")

def assign_uid_to_dom(body_soup: BeautifulSoup) -> None:
    idx = 0
    for tag in body_soup.body.find_all(True):
        tag["data-oai-uid"] = f"u{idx}"
        idx += 1

def strip_internal_attrs_from_tag(tag: Tag) -> Tag:
    tag_copy = BeautifulSoup(str(tag), "lxml")
    root = tag_copy.find(True)
    if root is None:
        return tag
    for t in tag_copy.find_all(True):
        if t.has_attr("data-oai-uid"):
            del t["data-oai-uid"]
    return root

def tag_to_clean_compact_html(tag: Tag) -> str:
    clean_tag = strip_internal_attrs_from_tag(tag)
    return compact_html(str(clean_tag))


# ============================================================
# CSS parsing and assignment
# ============================================================

CSS_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}", re.S)
GLOBAL_SELECTOR_TOKENS = {"html", "body", ":root", "*"}
TAG_ONLY_GLOBALS = {
    "div", "section", "main", "article", "header", "footer", "nav", "aside",
    "p", "span", "h1", "h2", "h3", "h4", "h5", "h6", "button", "a", "img",
    "ul", "ol", "li", "form", "input", "textarea", "label"
}

def parse_css_rules(css_text: str) -> List[Dict[str, str]]:
    css_text = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    rules = []
    for m in CSS_RULE_RE.finditer(css_text):
        selector = normalize_whitespace(m.group(1))
        body = normalize_whitespace(m.group(2))
        if selector and body:
            rules.append({
                "selector": selector,
                "body": body,
                "rule": f"{selector} {{ {body} }}",
            })
    return rules

def selector_is_global(selector: str) -> bool:
    parts = [normalize_whitespace(p) for p in selector.split(",")]
    for part in parts:
        if any(tok in part for tok in GLOBAL_SELECTOR_TOKENS):
            return True
        stripped = re.sub(r"[:.#\[].*", "", part).strip()
        if stripped in TAG_ONLY_GLOBALS and all(sym not in part for sym in [".", "#", "[", ":"]):
            return True
    return False

def collect_uids(tag: Tag) -> Set[str]:
    uids = set()
    if isinstance(tag, Tag) and tag.has_attr("data-oai-uid"):
        uids.add(tag["data-oai-uid"])
    for child in tag.find_all(True):
        if child.has_attr("data-oai-uid"):
            uids.add(child["data-oai-uid"])
    return uids

def safe_select(soup: BeautifulSoup, selector: str) -> List[Tag]:
    try:
        return soup.select(selector)
    except Exception:
        return []

def root_selector_candidates(tag: Tag) -> Set[str]:
    cands = {tag.name}
    if tag.get("id"):
        cands.add(f"#{tag.get('id')}")
    if tag.get("class"):
        for c in tag.get("class", []):
            cands.add(f".{c}")
    return cands

def selector_matches_root(selector: str, tag: Tag) -> bool:
    selector_parts = [normalize_whitespace(p) for p in selector.split(",")]
    cands = root_selector_candidates(tag)
    for part in selector_parts:
        for cand in cands:
            if part == cand:
                return True
            if part.startswith(cand + " "):
                return True
            if part.startswith(cand + ":"):
                return True
            if part == f"{tag.name}{cand}" and cand.startswith("#"):
                return True
    return False

def assign_styles_to_blocks(
    body_soup: BeautifulSoup,
    rules: List[Dict[str, str]],
    block_tags: List[Tag],
) -> Tuple[str, List[str]]:
    block_uid_sets = [collect_uids(tag) for tag in block_tags]
    global_rules: List[str] = []
    local_rule_lists: List[List[str]] = [[] for _ in block_tags]

    for rule in rules:
        selector = rule["selector"]
        text_rule = rule["rule"]

        if selector_is_global(selector):
            global_rules.append(text_rule)
            for i, tag in enumerate(block_tags):
                if selector_matches_root(selector, tag):
                    local_rule_lists[i].append(text_rule)
            continue

        matched = safe_select(body_soup, selector)
        matched_uids = {x.get("data-oai-uid") for x in matched if x.has_attr("data-oai-uid")}
        matched_uids.discard(None)

        if not matched_uids:
            global_rules.append(text_rule)
            continue

        touched = []
        for i, uid_set in enumerate(block_uid_sets):
            if matched_uids & uid_set:
                touched.append(i)

        if len(touched) == 1:
            local_rule_lists[touched[0]].append(text_rule)
        else:
            global_rules.append(text_rule)
            for i, tag in enumerate(block_tags):
                if selector_matches_root(selector, tag):
                    local_rule_lists[i].append(text_rule)

    global_style = "\n".join(dict.fromkeys(global_rules))
    local_styles = ["\n".join(dict.fromkeys(x)) for x in local_rule_lists]
    return global_style, local_styles


# ============================================================
# DOM / block analysis
# ============================================================

SEMANTIC_KEYWORDS = [
    "hero", "banner", "masthead", "cta", "call-to-action", "content", "feature", "features",
    "service", "services", "pricing", "price", "plan", "plans", "testimonial", "review",
    "faq", "question", "accordion", "footer", "header", "navbar", "nav", "menu", "sidebar",
    "aside", "search", "product", "products", "store", "portfolio", "gallery", "card", "cards",
    "form", "signup", "login", "register", "reservation", "booking", "contact", "widget", "chat",
    "image", "cover", "showcase", "tour", "virtual", "article", "blog", "post"
]

BLOCK_TYPE_RULES = [
    ("navbar", ["navbar", "topbar", "navigation"]),
    ("header", ["header"]),
    ("hero", ["hero", "banner", "masthead", "parallax", "cover", "showcase"]),
    ("cta", ["cta", "call-to-action", "reserve a table", "book now", "reserve", "get started"]),
    ("form", ["reservation", "booking", "signup", "register", "login", "contact-form"]),
    ("search", ["search"]),
    ("features", ["feature", "features", "service", "services", "menu", "tour", "virtual-tour", "virtual tours"]),
    ("cards", ["card", "cards", "portfolio", "gallery", "grid", "product", "products", "article"]),
    ("testimonial", ["testimonial", "review", "reviews"]),
    ("faq", ["faq", "question", "accordion"]),
    ("sidebar", ["sidebar", "aside", "panel"]),
    ("widget", ["widget", "chat", "live-chat", "floating"]),
    ("footer", ["footer"]),
    ("content", ["content", "main", "article", "section"]),
]

SEMANTIC_CONTAINER_TAGS = {"section", "article", "nav", "header", "footer", "aside", "main"}
CANDIDATE_TAGS = SEMANTIC_CONTAINER_TAGS | {"div"}

def count_nodes(tag: Tag) -> int:
    n = 1
    for child in tag.children:
        if isinstance(child, Tag):
            n += count_nodes(child)
    return n

def get_attr_text(tag: Tag) -> str:
    return " ".join([
        tag.name or "",
        tag.get("id", "") or "",
        " ".join(tag.get("class", [])) if tag.get("class") else "",
        tag.get("role", "") or "",
    ]).lower()

def semantic_score(tag: Tag) -> int:
    text = get_attr_text(tag)
    score = 0
    if tag.name in SEMANTIC_CONTAINER_TAGS:
        score += 3
    if has_semantic_keyword(text, SEMANTIC_KEYWORDS):
        score += 3
    if tag.has_attr("id"):
        score += 1
    if tag.has_attr("class"):
        score += 1
    if safe_text(tag):
        score += 1
    if tag.has_attr("style"):
        score += 1
    return score

def should_keep_block(tag: Tag) -> bool:
    attr_text = get_attr_text(tag)
    text = safe_text(tag)
    nodes = count_nodes(tag)

    if tag.name in SEMANTIC_CONTAINER_TAGS:
        return True
    if has_semantic_keyword(attr_text, SEMANTIC_KEYWORDS):
        return True
    if nodes >= 3:
        return True
    if text:
        return True
    if tag.has_attr("style"):
        return True
    return False

def infer_block_type(tag: Tag) -> str:
    attr_text = (get_attr_text(tag) + " " + safe_text(tag, max_len=120)).lower()

    if tag.name == "nav":
        return "navbar"
    if tag.name == "header":
        return "header"
    if tag.name == "footer":
        return "footer"
    if tag.name == "aside":
        return "sidebar"

    if has_semantic_keyword(attr_text, ["live-chat", "chat", "widget"]):
        return "widget"

    if has_semantic_keyword(attr_text, ["cta", "reserve a table", "book now", "reserve", "get started"]):
        return "cta"

    has_form_controls = tag.find("form") is not None or tag.find(["input", "textarea", "select"]) is not None
    if has_form_controls and has_semantic_keyword(attr_text, ["reservation", "booking", "signup", "register", "login", "contact", "form"]):
        return "form"

    if tag.get("id", "").lower() == "menu" and tag.name != "nav":
        return "features"

    for block_type, kws in BLOCK_TYPE_RULES:
        if has_semantic_keyword(attr_text, kws):
            return block_type

    if not safe_text(tag) and has_semantic_keyword(attr_text, ["image", "hero", "banner", "gallery", "cover"]):
        return "hero"

    return "content"

def direct_tag_children(tag: Tag) -> List[Tag]:
    return [c for c in tag.children if isinstance(c, Tag)]

def semantic_direct_children(tag: Tag) -> List[Tag]:
    out = []
    for child in direct_tag_children(tag):
        if child.name not in CANDIDATE_TAGS:
            continue
        if semantic_score(child) >= 3:
            out.append(child)
    return out

def select_root_container(body: Tag) -> Tag:
    children = direct_tag_children(body)
    if len(children) == 1 and count_nodes(children[0]) > 3:
        return children[0]
    return body

# -------------------------------------------------------------------
# 【核心修改 1】：Stage 1 专用 - 严格获取顶层 DOM 骨架
# -------------------------------------------------------------------
def discover_top_level_blocks(body_soup: BeautifulSoup) -> List[Tag]:
    body = body_soup.body
    root = select_root_container(body)

    level1 = semantic_direct_children(root)
    if not level1:
        level1 = [c for c in direct_tag_children(root) if should_keep_block(c)]

    dedup = []
    seen = set()
    for tag in level1:
        uid = tag.get("data-oai-uid")
        if uid and uid not in seen and should_keep_block(tag):
            dedup.append(tag)
            seen.add(uid)
            
    return dedup

# -------------------------------------------------------------------
# 【核心修改 2】：Stage 2 专用 - 递归遍历找出所有内部包含元素的容器
# -------------------------------------------------------------------
def discover_all_refinable_containers(body_soup: BeautifulSoup) -> List[Tag]:
    refinable_tags = []
    seen = set()
    
    for tag in body_soup.body.find_all(True):
        uid = tag.get("data-oai-uid")
        if not uid or uid in seen:
            continue
            
        if tag.name in CANDIDATE_TAGS or has_semantic_keyword(get_attr_text(tag), SEMANTIC_KEYWORDS):
            children = direct_tag_children(tag)
            if len(children) > 0:
                refinable_tags.append(tag)
                seen.add(uid)
                
    return refinable_tags

def build_skeleton_markup(tag: Tag) -> str:
    """构建纯净的空壳骨架标签 (例如: <main id="content" class="container"></main>)"""
    attrs = []
    for k, v in tag.attrs.items():
        if k == "data-oai-uid":
            continue
        if isinstance(v, list):
            v = " ".join(v)
        attrs.append(f'{k}="{v}"')
    attrs_text = " ".join(attrs).strip()
    open_tag = f"<{tag.name}{(' ' + attrs_text) if attrs_text else ''}>"
    close_tag = f"</{tag.name}>"
    if tag.name in {"img", "input", "br", "hr", "meta", "link"}:
        return open_tag[:-1] + " />"
    return open_tag + close_tag


# ============================================================
# Page-level metadata
# ============================================================

def infer_page_type(block_types: List[str], body_soup: BeautifulSoup) -> str:
    bt = set(block_types)
    text = normalize_whitespace(body_soup.get_text(" ", strip=True)).lower()

    if {"hero", "features"} & bt or any(k in text for k in ["get started", "our services", "testimonials"]):
        return "landing_page"
    if {"cards"} & bt and any(k in text for k in ["product", "store", "shop", "buy"]):
        return "ecommerce_page"
    if {"form"} & bt and any(k in text for k in ["sign in", "login", "register", "password"]):
        return "auth_page"
    if {"sidebar"} & bt and any(k in text for k in ["dashboard", "analytics", "revenue", "report"]):
        return "dashboard"
    if any(k in text for k in ["restaurant", "book now", "reserve a table"]):
        return "business_landing_page"
    return "generic_webpage"

def summarize_layout(blocks: List[Dict[str, Any]]) -> str:
    seq = [b["block_type"] for b in blocks]
    if not seq:
        return "empty layout"
    if len(seq) == 1:
        return f"single-block layout with {seq[0]}"
    return "ordered page layout with blocks: " + " | ".join(seq)


# ============================================================
# Manifest construction
# ============================================================

def build_page_manifest(sample_id: str, raw_html: str) -> Optional[Dict[str, Any]]:
    style_text, body_html = extract_style_and_body(raw_html)
    if not body_html:
        return None

    body_soup = parse_body_soup(body_html)
    assign_uid_to_dom(body_soup)

    # 1. 严格提取顶层骨架 (Stage 1)
    top_level_tags = discover_top_level_blocks(body_soup)
    if len(top_level_tags) < 2 or len(top_level_tags) > 12:
        return None

    # 2. 递归提取所有可填充容器 (Stage 2)
    refinable_tags = discover_all_refinable_containers(body_soup)

    css_rules = parse_css_rules(style_text)
    
    global_style, top_local_styles = assign_styles_to_blocks(body_soup, css_rules, top_level_tags)
    _, refine_local_styles = assign_styles_to_blocks(body_soup, css_rules, refinable_tags)

    rollout_blocks: List[Dict[str, Any]] = []
    for i, tag in enumerate(top_level_tags):
        rollout_blocks.append({
            "block_id": f"b{i}",
            "block_index": i,
            "block_type": infer_block_type(tag),
            "skeleton_markup": compact_html(build_skeleton_markup(tag)),
            "local_style": top_local_styles[i]
        })

    refine_blocks: List[Dict[str, Any]] = []
    for i, tag in enumerate(refinable_tags):
        skeleton = compact_html(build_skeleton_markup(tag))
        full = tag_to_clean_compact_html(tag)
        if skeleton == full:
            continue
            
        refine_blocks.append({
            "block_id": f"r{i}",
            "block_index": i,
            "block_type": infer_block_type(tag),
            "skeleton_markup": skeleton,
            "full_markup": full,
            "local_style": refine_local_styles[i]
        })

    page_type = infer_page_type([b["block_type"] for b in rollout_blocks], body_soup)
    layout_summary = summarize_layout(rollout_blocks)

    return {
        "page_id": sample_id,
        "source": "WebSight",
        "page_type": page_type,
        "layout_summary": layout_summary,
        "global_style": global_style,
        "num_blocks": len(rollout_blocks),
        "sections": [b["block_type"] for b in rollout_blocks],
        "rollout_blocks": rollout_blocks,
        "refine_blocks": refine_blocks,
        "raw_body": compact_html(body_html),
    }


# ============================================================
# Dataset export: TWO-STAGE LOGIC
# ============================================================

def build_rollout_instruction() -> str:
    return "Generate the next structural skeleton block."

def build_refine_instruction() -> str:
    return "Refine the skeleton block by generating its complete internal HTML structure and content."

def build_rollout_input(manifest: Dict[str, Any], target_idx: int) -> str:
    target = manifest["rollout_blocks"][target_idx]
    prev = manifest["rollout_blocks"][:target_idx]

    prev_text = "\n\n".join(
        f"[BLOCK {b['block_index']} | {b['block_type']}]\n{b['skeleton_markup']}"
        for b in prev
    ) if prev else "(none)"

    style_parts = []
    if manifest["global_style"]:
        style_parts.append("Global style:\n" + manifest["global_style"])
    if target["local_style"]:
        style_parts.append("Target block style hint:\n" + target["local_style"])
    style_text = "\n\n".join(style_parts) if style_parts else "Style hints:\n(none)"

    return normalize_whitespace(
        f"""Page type: {manifest['page_type']}
Layout summary: {manifest['layout_summary']}
Block sequence:
{' | '.join(manifest['sections'])}
Current step: {target_idx + 1}/{manifest['num_blocks']}

{style_text}

Previous skeleton blocks:
{prev_text}

Next block hint:
{target['block_type']}"""
    )

def build_refine_input(manifest: Dict[str, Any], block: Dict[str, Any]) -> str:
    style_parts = []
    if manifest["global_style"]:
        style_parts.append("Global style:\n" + manifest["global_style"])
    if block["local_style"]:
        style_parts.append("Local style:\n" + block["local_style"])
    style_text = "\n\n".join(style_parts) if style_parts else "Style hints:\n(none)"

    return normalize_whitespace(
        f"""Page type: {manifest['page_type']}
Layout summary: {manifest['layout_summary']}
Block type: {block['block_type']}

{style_text}

Skeleton to refine:
{block['skeleton_markup']}"""
    )

def build_rollout_examples(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for idx, block in enumerate(manifest["rollout_blocks"]):
        rows.append({
            "id": f"{manifest['page_id']}_rollout_{idx}",
            "instruction": build_rollout_instruction(),
            "input": build_rollout_input(manifest, idx),
            "output": block["skeleton_markup"],
            "meta": {
                "page_id": manifest["page_id"],
                "task": "rollout_skeleton",
                "page_type": manifest["page_type"],
                "block_index": idx,
                "num_blocks": manifest["num_blocks"],
                "block_type": block["block_type"],
            },
        })
    return rows

def build_refine_examples(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for block in manifest["refine_blocks"]:
        rows.append({
            "id": f"{manifest['page_id']}_refine_{block['block_index']}",
            "instruction": build_refine_instruction(),
            "input": build_refine_input(manifest, block),
            "output": block["full_markup"],
            "meta": {
                "page_id": manifest["page_id"],
                "task": "refine_container",
                "page_type": manifest["page_type"],
                "block_index": block["block_index"],
                "num_blocks": manifest["num_blocks"],
                "block_type": block["block_type"],
            },
        })
    return rows


# ============================================================
# I/O & CLI
# ============================================================

def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

def process_local_websight(local_dir: str, out_dir: str, max_samples: Optional[int] = None) -> None:
    os.makedirs(out_dir, exist_ok=True)

    pattern1 = os.path.join(local_dir, "data", "*.parquet")
    pattern2 = os.path.join(local_dir, "*.parquet")
    data_files = pattern1 if os.path.exists(os.path.join(local_dir, "data")) else pattern2

    ds = load_dataset("parquet", data_files=data_files, split="train")

    total = len(ds) if max_samples is None else min(len(ds), max_samples)
    manifests: List[Dict[str, Any]] = []
    rollout_rows: List[Dict[str, Any]] = []
    refine_rows: List[Dict[str, Any]] = []

    for i in tqdm(range(total), desc="Building progressive datasets"):
        item = ds[i]
        raw_html = item.get("text", "")
        if not raw_html or "<html" not in raw_html.lower():
            continue

        manifest = build_page_manifest(f"websight_{i:08d}", raw_html)
        if manifest is None:
            continue

        manifests.append(manifest)
        rollout_rows.extend(build_rollout_examples(manifest))
        refine_rows.extend(build_refine_examples(manifest))

    save_jsonl(os.path.join(out_dir, "page_manifest.jsonl"), manifests)
    save_jsonl(os.path.join(out_dir, "skeleton_rollout_train.jsonl"), rollout_rows)
    save_jsonl(os.path.join(out_dir, "container_refine_train.jsonl"), refine_rows)

    print(f"Saved {len(manifests)} manifests")
    print(f"Saved {len(rollout_rows)} skeleton rollout samples")
    print(f"Saved {len(refine_rows)} container refine samples")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", type=str, required=True, help="Local WebSight directory")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--max_samples", type=int, default=200, help="How many pages to process")
    args = parser.parse_args()

    process_local_websight(
        local_dir=args.local_dir,
        out_dir=args.out_dir,
        max_samples=args.max_samples,
    )

if __name__ == "__main__":
    main()