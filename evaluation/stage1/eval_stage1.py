import json
import re
import math
from collections import Counter
from pathlib import Path
from typing import Optional, List, Dict, Any

import pandas as pd
from bs4 import BeautifulSoup, Tag
from zss import Node, simple_distance


# =========================
# 1. 基础工具
# =========================
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_scaffold_html(text: str) -> str:
    """
    兼容三种情况：
    1. Scaffold HTML:\n<html>...</html>
    2. ### Scaffold HTML + ```html ... ```
    3. 直接包含 <html>...</html>
    """
    if not text:
        return ""

    # 1) 标准格式：Scaffold HTML: <html>...</html>
    pattern1 = r"Scaffold HTML:\s*(<html[\s\S]*?</html>)"
    m1 = re.search(pattern1, text, re.IGNORECASE)
    if m1:
        return m1.group(1).strip()

    # 2) markdown code block
    pattern2 = r"```html\s*(<html[\s\S]*?</html>)\s*```"
    m2 = re.search(pattern2, text, re.IGNORECASE)
    if m2:
        return m2.group(1).strip()

    # 3) fallback: first <html>...</html>
    pattern3 = r"(<html[\s\S]*?</html>)"
    m3 = re.search(pattern3, text, re.IGNORECASE)
    if m3:
        return m3.group(1).strip()

    return ""


# =========================
# 2. DOM Tree Similarity
#    粗粒度布局 DOM
# =========================

# 只保留布局相关标签
LAYOUT_TAGS = {
    "body", "header", "nav", "main", "footer",
    "section", "aside", "div"
}

# 完全忽略的标签
IGNORE_TAGS = {
    "html", "head", "meta", "title", "style",
    "script", "link", "noscript"
}


def parse_body_root(html: str) -> Optional[Tag]:
    """
    从 body 开始，而不是从 html 开始。
    这样可以避免 head/style/meta 等无关结构影响评分。
    """
    if not html:
        return None
    try:
        soup = BeautifulSoup(html, "lxml")

        body = soup.find("body")
        if body is not None:
            return body

        # 没有 body 的兜底：找第一个布局标签
        for tag in soup.find_all(True):
            if tag.name in LAYOUT_TAGS:
                return tag
    except Exception:
        return None
    return None


def get_direct_layout_children(tag: Tag) -> List[Tag]:
    """
    只取直接子节点中的布局标签。
    忽略文本、图片、按钮、列表等内容标签。
    """
    children = []
    for child in tag.children:
        if isinstance(child, Tag):
            if child.name in IGNORE_TAGS:
                continue
            if child.name in LAYOUT_TAGS:
                children.append(child)
    return children


def bs_tag_to_layout_tree(tag: Tag, max_depth: int = 3, cur_depth: int = 0) -> Node:
    """
    构造粗粒度布局树：
    - 只保留布局标签
    - 忽略 class/style/id
    - 限制深度，避免深层内容节点影响过大
    """
    node = Node(tag.name)

    if cur_depth >= max_depth:
        return node

    for child in get_direct_layout_children(tag):
        node.addkid(bs_tag_to_layout_tree(child, max_depth=max_depth, cur_depth=cur_depth + 1))
    return node


def count_zss_nodes(node: Node) -> int:
    total = 1
    for child in node.children:
        total += count_zss_nodes(child)
    return total


def compute_dom_tree_similarity(gt_html: str, pred_html: str, max_depth: int = 3) -> float:
    """
    DOM Tree Similarity =
        1 - normalized tree edit distance
    在“粗粒度布局树”上计算。
    """
    gt_root = parse_body_root(gt_html)
    pred_root = parse_body_root(pred_html)

    if gt_root is None and pred_root is None:
        return 1.0
    if gt_root is None or pred_root is None:
        return 0.0

    gt_tree = bs_tag_to_layout_tree(gt_root, max_depth=max_depth)
    pred_tree = bs_tag_to_layout_tree(pred_root, max_depth=max_depth)

    def label_dist(a: str, b: str) -> int:
        return 0 if a == b else 1

    dist = simple_distance(gt_tree, pred_tree, label_dist=label_dist)
    denom = max(count_zss_nodes(gt_tree), count_zss_nodes(pred_tree), 1)

    sim = 1.0 - dist / denom
    return max(0.0, sim)


# =========================
# 3. CodeBLEU (HTML版简化实现)
# =========================
def tokenize_html(html: str) -> List[str]:
    """
    将 HTML 拆成 token：
    - 标签
    - 属性片段
    - 文本片段（非空白）
    """
    html = html or ""
    tokens = re.findall(r"</?[^>]+>|[^<>\s]+", html)
    return tokens


def get_ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(
        tuple(tokens[i:i+n])
        for i in range(len(tokens) - n + 1)
    )


def bleu_score(reference_tokens: List[str], prediction_tokens: List[str], max_n: int = 4) -> float:
    """
    简化 BLEU
    """
    if not prediction_tokens:
        return 0.0

    weights = [1 / max_n] * max_n
    precisions = []

    for n in range(1, max_n + 1):
        ref_ngrams = get_ngrams(reference_tokens, n)
        pred_ngrams = get_ngrams(prediction_tokens, n)

        if len(pred_ngrams) == 0:
            precisions.append(0.0)
            continue

        overlap = 0
        for gram, pred_count in pred_ngrams.items():
            overlap += min(pred_count, ref_ngrams.get(gram, 0))

        total = sum(pred_ngrams.values())
        precisions.append(overlap / total if total > 0 else 0.0)

    if min(precisions) == 0:
        geo_mean = 0.0
    else:
        geo_mean = math.exp(sum(w * math.log(p) for w, p in zip(weights, precisions)))

    ref_len = len(reference_tokens)
    pred_len = len(prediction_tokens)

    if pred_len == 0:
        return 0.0

    bp = 1.0 if pred_len > ref_len else math.exp(1 - ref_len / pred_len)
    return bp * geo_mean


def weighted_bleu(reference_tokens: List[str], prediction_tokens: List[str], max_n: int = 4) -> float:
    """
    HTML token 加权 BLEU：
    - 标签 token 权重大
    - class= 相关 token 次之
    - 普通文本较低
    """
    if not prediction_tokens:
        return 0.0

    def token_weight(token: str) -> float:
        if token.startswith("<"):
            return 2.0
        if "class=" in token:
            return 1.5
        return 1.0

    score_sum = 0.0
    valid_orders = 0

    for n in range(1, max_n + 1):
        ref_ngrams = get_ngrams(reference_tokens, n)
        pred_ngrams = get_ngrams(prediction_tokens, n)

        if len(pred_ngrams) == 0:
            continue

        overlap = 0.0
        total = 0.0

        for gram, pred_count in pred_ngrams.items():
            weight = sum(token_weight(t) for t in gram) / n
            overlap += min(pred_count, ref_ngrams.get(gram, 0)) * weight
            total += pred_count * weight

        if total > 0:
            score_sum += overlap / total
            valid_orders += 1

    if valid_orders == 0:
        return 0.0
    return score_sum / valid_orders


def compute_codebleu_html(gt_html: str, pred_html: str) -> float:
    """
    HTML 版简化 CodeBLEU：
        0.5 * BLEU + 0.5 * weighted BLEU
    """
    ref_tokens = tokenize_html(gt_html)
    pred_tokens = tokenize_html(pred_html)

    bleu = bleu_score(ref_tokens, pred_tokens)
    w_bleu = weighted_bleu(ref_tokens, pred_tokens)

    return 0.5 * bleu + 0.5 * w_bleu


# =========================
# 4. 单条样本评估
# =========================
def evaluate_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    gt_text = rec.get("output", "")
    pred_text = rec.get("pred", "")

    gt_html = extract_scaffold_html(gt_text)
    pred_html = extract_scaffold_html(pred_text)

    dom_sim = compute_dom_tree_similarity(gt_html, pred_html, max_depth=3)
    codebleu = compute_codebleu_html(gt_html, pred_html)

    return {
        "id": rec.get("id"),
        "input": rec.get("input", ""),
        "gt_html": gt_html,
        "pred_html": pred_html,
        "dom_tree_similarity": dom_sim,
        "codebleu": codebleu,
    }


# =========================
# 5. 整体评估
# =========================
def main(
    input_path: str = "../sft_data/v2/stage1_scaffold_pred.jsonl",
    save_detail_csv: str = "./stage1_eval_detail.csv",
    save_summary_json: str = "./stage1_eval_summary.json",
):
    records = load_jsonl(input_path)
    print(f"Loaded {len(records)} records from {input_path}")

    rows = [evaluate_record(rec) for rec in records]
    df = pd.DataFrame(rows)

    summary = {
        "num_samples": int(len(df)),
        "dom_tree_similarity_mean": float(df["dom_tree_similarity"].mean()),
        "codebleu_mean": float(df["codebleu"].mean()),
    }

    print("\n===== Stage1 Evaluation Summary =====")
    for k, v in summary.items():
        print(f"{k}: {v}")

    df.to_csv(save_detail_csv, index=False, encoding="utf-8-sig")
    with open(save_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved detail csv to: {save_detail_csv}")
    print(f"Saved summary json to: {save_summary_json}")


if __name__ == "__main__":
    main()