import argparse
import json
import re
from collections import Counter
from typing import Dict, List, Tuple, Optional

from bs4 import BeautifulSoup, Tag
from tqdm import tqdm


# ============================================================
# Basic helpers
# ============================================================

def normalize_whitespace(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ============================================================
# HTML cleanup helpers
# ============================================================

def unwrap_html_body(fragment: str) -> str:
    """
    把 <html><body>...</body></html> 包裹去掉，只保留 body 内部内容。
    如果本来就是 block fragment，则原样返回。
    """
    fragment = fragment.strip()
    if "<html" not in fragment.lower() and "<body" not in fragment.lower():
        return fragment

    soup = BeautifulSoup(fragment, "lxml")
    if soup.body is not None:
        inner = "".join(str(x) for x in soup.body.contents).strip()
        return normalize_whitespace(inner)

    return normalize_whitespace(fragment)


def clean_fragment(fragment: str) -> str:
    fragment = unwrap_html_body(fragment)
    fragment = re.sub(r">\s+<", "><", fragment)
    return normalize_whitespace(fragment)


def get_root_tag(fragment: str) -> Optional[Tag]:
    soup = BeautifulSoup(fragment, "lxml")
    body = soup.body
    if body is not None:
        for child in body.children:
            if isinstance(child, Tag):
                return child
    for child in soup.children:
        if isinstance(child, Tag):
            return child
    return soup.find(True)


def count_tags(fragment: str) -> int:
    soup = BeautifulSoup(fragment, "lxml")
    return len(soup.find_all(True))


def max_dom_depth(tag: Optional[Tag], depth: int = 0) -> int:
    if tag is None:
        return 0
    children = [c for c in tag.children if isinstance(c, Tag)]
    if not children:
        return depth + 1
    return max(max_dom_depth(c, depth + 1) for c in children)


def extract_text(fragment: str) -> str:
    soup = BeautifulSoup(fragment, "lxml")
    return normalize_whitespace(soup.get_text(" ", strip=True))


def count_inline_style_attrs(fragment: str) -> int:
    soup = BeautifulSoup(fragment, "lxml")
    return sum(1 for t in soup.find_all(True) if t.has_attr("style"))


def count_class_attrs(fragment: str) -> int:
    soup = BeautifulSoup(fragment, "lxml")
    return sum(1 for t in soup.find_all(True) if t.has_attr("class"))


def count_id_attrs(fragment: str) -> int:
    soup = BeautifulSoup(fragment, "lxml")
    return sum(1 for t in soup.find_all(True) if t.has_attr("id"))


# ============================================================
# Style hint parsing
# ============================================================

CSS_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}", re.S)


def parse_selectors(style_text: str) -> List[str]:
    selectors = []
    for m in CSS_RULE_RE.finditer(style_text):
        selector = normalize_whitespace(m.group(1))
        if selector:
            selectors.extend(
                [normalize_whitespace(x) for x in selector.split(",") if normalize_whitespace(x)]
            )
    return selectors


def selector_tokens(selector: str) -> List[str]:
    toks = []
    class_matches = re.findall(r"\.([A-Za-z0-9_-]+)", selector)
    id_matches = re.findall(r"#([A-Za-z0-9_-]+)", selector)
    toks.extend(class_matches)
    toks.extend(id_matches)
    return toks


def collect_style_hint_tokens(input_text: str) -> List[str]:
    m = re.search(
        r"Target block style hint:\n(.*?)(?:\n\nPrevious blocks:|\n\nNext block hint:|$)",
        input_text,
        flags=re.S,
    )
    if not m:
        return []

    hint = m.group(1).strip()
    selectors = parse_selectors(hint)

    tokens = []
    for s in selectors:
        tokens.extend(selector_tokens(s))
    return list(dict.fromkeys(tokens))


# ============================================================
# Structural signatures and generalized block-type refinement
# ============================================================

SEMANTIC_WORD_HINTS = {
    "hero": ["hero", "banner", "welcome", "headline", "intro", "masthead"],
    "gallery": ["gallery", "image", "photo", "preview", "thumbnail", "carousel", "slide"],
    "cards": ["card", "product", "service", "listing", "feature", "plan", "portfolio"],
    "list": ["list", "items", "steps", "menu", "directory", "jobs", "job"],
    "form": ["form", "signup", "login", "register", "contact", "search", "input"],
    "testimonial": ["testimonial", "review", "reviews", "feedback"],
    "footer": ["copyright", "all rights reserved", "contact us", "address"],
    "navbar": ["home", "about", "services", "contact", "menu", "navigation"],
}

PLACEHOLDER_PATTERNS = [
    r"\.\.\.",
    r"…",
    r"\[your[^\]]*\]",
    r"\[placeholder[^\]]*\]",
    r"\bplaceholder\b",
    r"\blorem ipsum\b",
    r"\bcoming soon\b",
    r"\btbd\b",
    r"\bto be added\b",
    r"\byour content here\b",
    r"\binsert here\b",
]


def tag_counter(tag: Tag) -> Counter:
    c = Counter()
    for t in tag.find_all(True):
        c[t.name] += 1
    return c


def direct_child_tags(tag: Tag) -> List[Tag]:
    return [c for c in tag.children if isinstance(c, Tag)]


def direct_child_tag_names(tag: Tag) -> List[str]:
    return [c.name for c in direct_child_tags(tag)]


def root_classes(tag: Tag) -> List[str]:
    return tag.get("class", []) if tag and tag.has_attr("class") else []


def root_id(tag: Tag) -> str:
    return tag.get("id", "") if tag and tag.has_attr("id") else ""


def count_repeated_direct_children(tag: Tag) -> Tuple[Optional[str], int]:
    child_names = direct_child_tag_names(tag)
    if not child_names:
        return None, 0
    c = Counter(child_names)
    name, n = c.most_common(1)[0]
    return name, n


def repeated_child_class_pattern(tag: Tag) -> Tuple[Optional[str], int]:
    counter = Counter()
    for child in direct_child_tags(tag):
        for cls in child.get("class", []):
            counter[cls] += 1
    if not counter:
        return None, 0
    return counter.most_common(1)[0]


def structure_signature(fragment: str) -> str:
    root = get_root_tag(fragment)
    if root is None:
        return "empty"

    tc = tag_counter(root)
    common_tags = ",".join(f"{k}:{v}" for k, v in sorted(tc.items()))
    child_names = direct_child_tag_names(root)
    child_pattern = ",".join(child_names[:8])
    rep_child_name, rep_child_count = count_repeated_direct_children(root)
    rep_class, rep_class_count = repeated_child_class_pattern(root)
    text_len_bucket = min(len(extract_text(fragment)) // 40, 10)
    depth = max_dom_depth(root)

    parts = [
        f"root={root.name}",
        f"classes={'|'.join(sorted(root_classes(root))[:4])}",
        f"id={root_id(root)}",
        f"children={child_pattern}",
        f"repchild={rep_child_name}:{rep_child_count}",
        f"repclass={rep_class}:{rep_class_count}",
        f"depth={depth}",
        f"textbucket={text_len_bucket}",
        f"tags={common_tags}",
    ]
    return " || ".join(parts)


def child_complexity_score(tag: Tag) -> int:
    score = 0
    tc = tag_counter(tag)

    if tc["img"] > 0:
        score += 2
    if tc["h1"] + tc["h2"] + tc["h3"] + tc["h4"] > 0:
        score += 2
    if tc["p"] > 0:
        score += 1
    if tc["button"] > 0 or tc["a"] > 1:
        score += 1
    if count_tags(str(tag)) >= 4:
        score += 1
    if max_dom_depth(tag) >= 3:
        score += 1

    cls_text = " ".join(tag.get("class", [])).lower()
    if any(x in cls_text for x in ["card", "item", "product", "service", "listing", "feature", "plan"]):
        score += 1

    return score


def average_child_complexity(children: List[Tag]) -> float:
    if not children:
        return 0.0
    scores = [child_complexity_score(c) for c in children]
    return sum(scores) / len(scores)


def find_primary_list_container(root: Tag) -> Tuple[Optional[Tag], List[Tag]]:
    if root.name in {"ul", "ol"}:
        li_children = [c for c in root.children if isinstance(c, Tag) and c.name == "li"]
        return root, li_children

    lists = root.find_all(["ul", "ol"])
    best = None
    best_children = []
    best_count = 0
    for lst in lists:
        li_children = [c for c in lst.children if isinstance(c, Tag) and c.name == "li"]
        if len(li_children) > best_count:
            best = lst
            best_children = li_children
            best_count = len(li_children)

    return best, best_children


def find_repeated_item_children(root: Tag) -> List[Tag]:
    children = direct_child_tags(root)
    if len(children) < 2:
        return []

    groups: Dict[str, List[Tag]] = {}
    for c in children:
        groups.setdefault(c.name, []).append(c)

    best_name, best_group = max(groups.items(), key=lambda x: len(x[1]))
    if len(best_group) < 2:
        return []

    return best_group


def guess_refined_block_type(
    fragment: str,
    old_block_type: str,
    input_text: str,
) -> str:
    if old_block_type not in {"content", "features"}:
        return old_block_type

    root = get_root_tag(fragment)
    if root is None:
        return old_block_type

    html = str(root).lower()
    text = extract_text(fragment).lower()
    tags = count_tags(fragment)
    depth = max_dom_depth(root)
    tc = tag_counter(root)

    # 1. 明显表单
    has_form_controls = root.find("form") or root.find(["input", "textarea", "select"])
    if has_form_controls:
        return "form"

    # 2. 明显导航
    if root.name == "nav":
        return "navbar"
    if tc["a"] >= 3 and depth <= 4:
        if any(w in text for w in SEMANTIC_WORD_HINTS["navbar"]):
            return "navbar"

    # 3. 列表结构：先判断 list，再判断是否升级为 cards
    list_root, li_children = find_primary_list_container(root)
    if list_root is not None and len(li_children) >= 2:
        avg_complexity = average_child_complexity(li_children)
        li_html = "".join(str(li) for li in li_children).lower()

        if avg_complexity >= 3.0:
            return "cards"

        if any(kw in li_html for kw in ["card", "product", "service", "listing", "job", "feature", "plan"]):
            if avg_complexity >= 2.0:
                return "cards"

        return "list"

    # 4. article 阵列
    direct_articles = root.find_all("article", recursive=False)
    if tc["article"] >= 2 or len(direct_articles) >= 2:
        avg_article_complexity = average_child_complexity(direct_articles if direct_articles else root.find_all("article"))
        if avg_article_complexity >= 2.5:
            return "cards"
        return "articles"

    # 5. 平级重复子块
    rep_children = find_repeated_item_children(root)
    if len(rep_children) >= 2:
        avg_complexity = average_child_complexity(rep_children)
        rep_class, rep_class_count = repeated_child_class_pattern(root)
        rep_class_lower = (rep_class or "").lower()

        img_like_count = 0
        for child in rep_children:
            child_html = str(child).lower()
            if child.find("img") or any(x in child_html for x in ["image", "photo", "preview", "thumbnail", "gallery"]):
                img_like_count += 1

        if img_like_count >= max(2, len(rep_children) // 2):
            return "gallery"

        if avg_complexity >= 2.5:
            return "cards"

        if any(x in rep_class_lower for x in ["card", "product", "service", "feature", "item", "listing", "plan"]):
            return "cards"

        return "list"

    # 6. gallery-like
    image_like = tc["img"] + len(re.findall(r"(image|photo|preview|thumbnail|gallery|carousel|slide)", html))
    if image_like >= 2:
        return "gallery"

    # 7. hero-like
    if depth <= 4 and tc["h1"] >= 1:
        if any(x in html or x in text for x in SEMANTIC_WORD_HINTS["hero"]):
            return "hero"

    # 8. testimonial-like
    if any(x in html or x in text for x in SEMANTIC_WORD_HINTS["testimonial"]):
        return "testimonial"

    # 9. footer-like
    if root.name == "footer" or any(x in text for x in SEMANTIC_WORD_HINTS["footer"]):
        return "footer"

    # 10. cards-like: 单个 section 里有典型 item
    if any(x in html for x in ["card", "product", "service", "listing", "feature-item", "portfolio-item"]):
        return "cards"

    return old_block_type


# ============================================================
# Quality rules
# ============================================================

def contains_placeholder_content(fragment: str) -> bool:
    text = extract_text(fragment).lower()
    html = fragment.lower()

    for pat in PLACEHOLDER_PATTERNS:
        if re.search(pat, text) or re.search(pat, html):
            return True
    return False


def is_low_information_item_block(fragment: str, block_type: str) -> bool:
    """
    过滤明显只是 section 内单个 item 的 block：
    - 结构极简
    - 文本很短
    - class/id 明显像 item/product/card/listing
    - 不是完整 section 级语义块
    """
    root = get_root_tag(fragment)
    if root is None:
        return False

    html = str(root).lower()
    text = extract_text(fragment)
    tags = count_tags(fragment)
    depth = max_dom_depth(root)

    cls_text = " ".join(root.get("class", [])).lower()
    rid = root.get("id", "").lower()
    root_attr = f"{root.name} {cls_text} {rid}"

    itemish = any(
        x in root_attr or x in html
        for x in ["product", "card", "item", "listing", "service", "preview", "thumb"]
    )

    # 完整 section/form/footer/header/nav 这类先不在这里误杀
    if root.name in {"section", "form", "footer", "header", "nav", "aside"}:
        return False

    # cards/gallery/list 本身也可能有 item-like 名称，但如果结构太简单，还是应该过滤
    if itemish and tags <= 2 and depth <= 2 and len(text) <= 40:
        return True

    if itemish and tags <= 3 and len(text) <= 25:
        return True

    # 单个 div.product + 极短文本 这类很危险
    if root.name == "div" and itemish and tags <= 2 and len(text.split()) <= 4:
        return True

    return False


def output_uses_hint_tokens(fragment: str, tokens: List[str]) -> bool:
    if not tokens:
        return True

    root = get_root_tag(fragment)
    if root is None:
        return False

    html = str(root).lower()
    for tok in tokens:
        if tok.lower() in html:
            return True
    return False


def is_weak_text_container(fragment: str) -> bool:
    """
    过滤“一个大div包一坨文本”的样本
    """
    root = get_root_tag(fragment)
    if root is None:
        return True

    tags = count_tags(fragment)
    text = extract_text(fragment)
    text_len = len(text)
    depth = max_dom_depth(root)

    if tags <= 2 and text_len > 120 and depth <= 2:
        return True

    if root.name == "div" and text_len > 150 and tags <= 3:
        return True

    return False


def is_inline_style_heavy(fragment: str, style_hint_tokens: List[str]) -> bool:
    inline_count = count_inline_style_attrs(fragment)
    class_count = count_class_attrs(fragment)
    id_count = count_id_attrs(fragment)

    if not style_hint_tokens:
        return False

    if inline_count >= 1 and class_count == 0 and id_count == 0:
        return True

    if inline_count >= 2 and class_count == 0:
        return True

    return False


def contains_html_body_wrapper(fragment: str) -> bool:
    low = fragment.lower()
    return "<html" in low or "<body" in low


def root_tag_matches_block_type(fragment: str, block_type: str) -> bool:
    root = get_root_tag(fragment)
    if root is None:
        return False

    root_html = str(root).lower()

    if block_type == "navbar":
        return root.name == "nav" or "nav" in root_html or "menu" in root_html
    if block_type == "footer":
        return root.name == "footer" or "footer" in root_html
    if block_type == "header":
        return root.name == "header" or "header" in root_html
    if block_type == "cta":
        return "cta" in root_html or "button" in root_html or "reserve" in root_html or "book" in root_html
    if block_type == "hero":
        return "hero" in root_html or "banner" in root_html or root.name in {"header", "section", "div"}
    if block_type == "form":
        return "<form" in root_html or any(x in root_html for x in ["input", "textarea", "select"])
    if block_type == "gallery":
        return any(x in root_html for x in ["image", "gallery", "photo", "preview", "img", "carousel", "slide"])
    if block_type == "cards":
        return any(x in root_html for x in ["card", "product", "service", "item", "listing", "article", "portfolio"])
    if block_type == "list":
        return "<li" in root_html or root.name in {"ul", "ol"}
    if block_type == "articles":
        return "<article" in root_html
    return True


def quality_check(row: Dict) -> Tuple[bool, str]:
    output = row["output"]
    block_type = row.get("meta", {}).get("block_type", "")
    input_text = row["input"]

    if contains_html_body_wrapper(output):
        return False, "has_html_body_wrapper"

    if contains_placeholder_content(output):
        return False, "placeholder_content"

    if is_low_information_item_block(output, block_type):
        return False, "low_information_item_block"

    if not root_tag_matches_block_type(output, block_type):
        return False, "root_tag_mismatch"

    hint_tokens = collect_style_hint_tokens(input_text)
    if hint_tokens and not output_uses_hint_tokens(output, hint_tokens):
        if block_type not in {"content", "features"}:
            return False, "style_hint_not_used"

    if is_inline_style_heavy(output, hint_tokens):
        return False, "inline_style_heavy"

    if is_weak_text_container(output):
        return False, "weak_text_container"

    return True, "ok"


# ============================================================
# Row rewrite
# ============================================================

PREV_BLOCK_RE = re.compile(
    r"(\[BLOCK\s+\d+\s+\|\s+[^\]]+\]\n)(.*?)(?=\n\n\[BLOCK\s+\d+\s+\||\n\nNext block hint:|$)",
    re.S,
)


def rewrite_previous_blocks(input_text: str) -> str:
    def repl(match):
        prefix = match.group(1)
        block_html = match.group(2).strip()
        cleaned = clean_fragment(block_html)
        return prefix + cleaned

    return PREV_BLOCK_RE.sub(repl, input_text)


def rewrite_row(row: Dict) -> Dict:
    new_row = dict(row)
    new_row["output"] = clean_fragment(row["output"])
    new_row["input"] = rewrite_previous_blocks(row["input"])
    return new_row


# ============================================================
# Block-type rewriting inside input/meta
# ============================================================

def rewrite_next_block_hint(input_text: str, new_block_type: str) -> str:
    return re.sub(
        r"(Next block hint:\n)([^\n]+)",
        lambda m: m.group(1) + new_block_type,
        input_text,
    )


def rewrite_prev_block_labels(input_text: str, prev_types: List[str]) -> str:
    matches = list(re.finditer(r"\[BLOCK\s+(\d+)\s+\|\s+([^\]]+)\]", input_text))
    if not matches:
        return input_text

    new_text = input_text
    offset = 0
    for m in matches:
        idx = int(m.group(1))
        if idx < len(prev_types):
            old_span = m.span(2)
            start = old_span[0] + offset
            end = old_span[1] + offset
            new_type = prev_types[idx]
            new_text = new_text[:start] + new_type + new_text[end:]
            offset += len(new_type) - (old_span[1] - old_span[0])

    return new_text


# ============================================================
# Repeated-item page filtering
# ============================================================

def is_repeated_item_rollout_page(page_rows: List[Dict]) -> bool:
    """
    过滤“同页中充斥高度相似 item 连续 rollout”的页面。
    """
    if len(page_rows) < 2:
        return False

    outputs = [r["output"] for r in page_rows]
    sigs = [structure_signature(x) for x in outputs]

    sig_counter = Counter(sigs)
    _, most_sig_count = sig_counter.most_common(1)[0]

    if most_sig_count < 2:
        return False

    item_like_count = 0
    low_info_count = 0
    for row, out in zip(page_rows, outputs):
        root = get_root_tag(out)
        if root is None:
            continue
        html = str(root).lower()
        tags = count_tags(out)
        depth = max_dom_depth(root)

        if tags <= 8 and depth <= 5:
            if any(x in html for x in ["image", "card", "item", "listing", "product", "service", "preview"]):
                item_like_count += 1
            elif root.name in ["li", "article", "img"]:
                item_like_count += 1

        if is_low_information_item_block(out, row["meta"]["block_type"]):
            low_info_count += 1

    # 更严格：只要明显有重复结构，且 item-like / low-info 占比高，就过滤
    if (item_like_count >= 2 or low_info_count >= 2) and most_sig_count >= 2:
        if max(item_like_count, low_info_count) >= len(page_rows) / 2.0:
            return True

    return False


# ============================================================
# Main
# ============================================================

def group_by_page(rows: List[Dict]) -> Dict[str, List[Dict]]:
    groups = {}
    for row in rows:
        page_id = row["meta"]["page_id"]
        groups.setdefault(page_id, []).append(row)

    for page_id in groups:
        groups[page_id] = sorted(groups[page_id], key=lambda x: x["meta"]["block_index"])
    return groups


def get_layout_summary(seq: List[str]) -> str:
    if not seq:
        return "empty layout"
    if len(seq) == 1:
        return f"single-block layout with {seq[0]}"
    return "ordered page layout with blocks: " + " | ".join(seq)


def rewrite_global_layout_in_input(input_text: str, new_types: List[str]) -> str:
    summary = get_layout_summary(new_types)
    seq_str = " | ".join(new_types)

    input_text = re.sub(
        r"(Layout summary: )[^\n]+",
        r"\g<1>" + summary.replace("\\", "\\\\"),
        input_text
    )
    input_text = re.sub(
        r"(Block sequence:\n)[^\n]+",
        r"\g<1>" + seq_str.replace("\\", "\\\\"),
        input_text
    )
    return input_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--rejected_path", type=str, default=None)
    args = parser.parse_args()

    rows = load_jsonl(args.input_path)

    # Step 1: 基础清洗
    rows = [rewrite_row(r) for r in rows]

    # Step 2: 按页面分组，做 block_type 后处理与全局信息同步
    page_groups = group_by_page(rows)

    rewritten_rows = []
    for page_id, page_rows in tqdm(page_groups.items(), desc="Refining block types by page"):
        all_refined_types = []
        for row in page_rows:
            old_type = row["meta"]["block_type"]
            r_type = guess_refined_block_type(row["output"], old_type, row["input"])
            all_refined_types.append(r_type)

        final_page_rows = []
        for idx, row in enumerate(page_rows):
            new_row = dict(row)
            new_row["meta"] = dict(row["meta"])
            new_row["meta"]["block_type"] = all_refined_types[idx]

            new_input = row["input"]
            new_input = rewrite_global_layout_in_input(new_input, all_refined_types)
            new_input = rewrite_next_block_hint(new_input, all_refined_types[idx])
            new_input = rewrite_prev_block_labels(new_input, all_refined_types[:idx])

            new_row["input"] = new_input
            final_page_rows.append(new_row)

        page_groups[page_id] = final_page_rows
        rewritten_rows.extend(final_page_rows)

    # Step 3: 页面级过滤 + 行级过滤
    kept = []
    rejected = []

    for page_id, page_rows in tqdm(page_groups.items(), desc="Filtering rollout dataset by page"):
        if is_repeated_item_rollout_page(page_rows):
            for row in page_rows:
                rej = dict(row)
                rej["reject_reason"] = "repeated_item_rollout_page"
                rejected.append(rej)
            continue

        for row in page_rows:
            ok, reason = quality_check(row)
            if ok:
                kept.append(row)
            else:
                rej = dict(row)
                rej["reject_reason"] = reason
                rejected.append(rej)

    save_jsonl(args.output_path, kept)

    if args.rejected_path:
        save_jsonl(args.rejected_path, rejected)

    print(f"Input rows: {len(rows)}")
    print(f"Kept rows: {len(kept)}")
    print(f"Rejected rows: {len(rejected)}")


if __name__ == "__main__":
    main()