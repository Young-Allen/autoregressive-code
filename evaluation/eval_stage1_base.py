import json
import re
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
from collections import Counter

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
# 2. 骨架定义
# =========================
# 只保留布局相关标签
LAYOUT_TAGS = {
    "body", "header", "nav", "main", "footer",
    "section", "aside", "div"
}

# 这些标签完全忽略
IGNORE_TAGS = {
    "html", "head", "meta", "title", "style",
    "script", "link", "noscript"
}


def parse_body_root(html: str) -> Optional[Tag]:
    if not html:
        return None
    try:
        soup = BeautifulSoup(html, "lxml")
        body = soup.find("body")
        if body is not None:
            return body

        # 没有 body 时，找第一个布局节点
        for tag in soup.find_all(True):
            if tag.name in LAYOUT_TAGS:
                return tag
    except Exception:
        return None
    return None


def normalize_tag_name(tag_name: str) -> str:
    """
    可以在这里做更粗粒度归一化。
    当前版本保留原 tag。
    """
    return tag_name


def is_layout_tag(tag: Tag) -> bool:
    return tag.name in LAYOUT_TAGS


def get_direct_layout_children(tag: Tag) -> List[Tag]:
    """
    只取直接子节点中的布局节点
    """
    children = []
    for child in tag.children:
        if isinstance(child, Tag):
            if child.name in IGNORE_TAGS:
                continue
            if is_layout_tag(child):
                children.append(child)
    return children


# =========================
# 3. 构造简化骨架树
# =========================
def bs_tag_to_skeleton_node(tag: Tag, max_depth: int = 3, cur_depth: int = 0) -> Node:
    """
    构造简化骨架树：
    - 忽略 class
    - 只保留布局 tag
    - 限制最大深度，避免深层内容展开影响过大
    """
    label = normalize_tag_name(tag.name)
    node = Node(label)

    if cur_depth >= max_depth:
        return node

    for child in get_direct_layout_children(tag):
        node.addkid(bs_tag_to_skeleton_node(child, max_depth=max_depth, cur_depth=cur_depth + 1))
    return node


def count_zss_nodes(node: Node) -> int:
    total = 1
    for child in node.children:
        total += count_zss_nodes(child)
    return total


def skeleton_tree_similarity(gt_html: str, pred_html: str, max_depth: int = 3) -> float:
    gt_root = parse_body_root(gt_html)
    pred_root = parse_body_root(pred_html)

    if gt_root is None and pred_root is None:
        return 1.0
    if gt_root is None or pred_root is None:
        return 0.0

    gt_tree = bs_tag_to_skeleton_node(gt_root, max_depth=max_depth)
    pred_tree = bs_tag_to_skeleton_node(pred_root, max_depth=max_depth)

    def label_dist(a: str, b: str) -> int:
        return 0 if a == b else 1

    dist = simple_distance(gt_tree, pred_tree, label_dist=label_dist)
    denom = max(count_zss_nodes(gt_tree), count_zss_nodes(pred_tree), 1)

    sim = 1.0 - dist / denom
    return max(0.0, sim)


# =========================
# 4. Top-level sequence
# =========================
def get_top_level_layout_sequence(html: str) -> List[str]:
    root = parse_body_root(html)
    if root is None:
        return []
    return [normalize_tag_name(child.name) for child in get_direct_layout_children(root)]


def top_level_sequence_accuracy(gt_html: str, pred_html: str) -> float:
    gt_seq = get_top_level_layout_sequence(gt_html)
    pred_seq = get_top_level_layout_sequence(pred_html)
    return float(gt_seq == pred_seq)


def top_level_sequence_f1(gt_html: str, pred_html: str) -> Dict[str, float]:
    gt_seq = get_top_level_layout_sequence(gt_html)
    pred_seq = get_top_level_layout_sequence(pred_html)

    gt_counter = Counter(gt_seq)
    pred_counter = Counter(pred_seq)
    overlap = sum((gt_counter & pred_counter).values())

    pred_total = sum(pred_counter.values())
    gt_total = sum(gt_counter.values())

    precision = overlap / pred_total if pred_total > 0 else 0.0
    recall = overlap / gt_total if gt_total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# =========================
# 5. Macro block F1
# =========================
def collect_macro_blocks(html: str, max_depth: int = 2) -> List[Tuple[str, int]]:
    """
    收集宏观块：(tag, depth)
    深度限制较浅，只看整体结构
    """
    root = parse_body_root(html)
    if root is None:
        return []

    results = []

    def dfs(tag: Tag, depth: int):
        if depth > max_depth:
            return
        if tag.name in LAYOUT_TAGS:
            results.append((normalize_tag_name(tag.name), depth))
        for child in get_direct_layout_children(tag):
            dfs(child, depth + 1)

    dfs(root, 0)
    return results


def macro_block_f1(gt_html: str, pred_html: str, max_depth: int = 2) -> Dict[str, float]:
    gt_blocks = collect_macro_blocks(gt_html, max_depth=max_depth)
    pred_blocks = collect_macro_blocks(pred_html, max_depth=max_depth)

    gt_counter = Counter(gt_blocks)
    pred_counter = Counter(pred_blocks)

    overlap = sum((gt_counter & pred_counter).values())
    pred_total = sum(pred_counter.values())
    gt_total = sum(gt_counter.values())

    precision = overlap / pred_total if pred_total > 0 else 0.0
    recall = overlap / gt_total if gt_total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# =========================
# 6. 单条评估
# =========================
def evaluate_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    gt_text = rec.get("output", "")
    pred_text = rec.get("pred", "")

    gt_html = extract_scaffold_html(gt_text)
    pred_html = extract_scaffold_html(pred_text)

    seq_acc = top_level_sequence_accuracy(gt_html, pred_html)
    seq_f1 = top_level_sequence_f1(gt_html, pred_html)
    tree_sim = skeleton_tree_similarity(gt_html, pred_html, max_depth=3)
    block_f1 = macro_block_f1(gt_html, pred_html, max_depth=2)

    return {
        "id": rec.get("id"),
        "input": rec.get("input", ""),
        "gt_html": gt_html,
        "pred_html": pred_html,
        "gt_top_seq": " > ".join(get_top_level_layout_sequence(gt_html)),
        "pred_top_seq": " > ".join(get_top_level_layout_sequence(pred_html)),
        "top_level_sequence_accuracy": seq_acc,
        "top_level_precision": seq_f1["precision"],
        "top_level_recall": seq_f1["recall"],
        "top_level_f1": seq_f1["f1"],
        "skeleton_tree_similarity": tree_sim,
        "macro_block_precision": block_f1["precision"],
        "macro_block_recall": block_f1["recall"],
        "macro_block_f1": block_f1["f1"],
    }


# =========================
# 7. 整体评估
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
        "top_level_sequence_accuracy_mean": float(df["top_level_sequence_accuracy"].mean()),
        "top_level_f1_mean": float(df["top_level_f1"].mean()),
        "skeleton_tree_similarity_mean": float(df["skeleton_tree_similarity"].mean()),
        "macro_block_f1_mean": float(df["macro_block_f1"].mean()),
    }

    print("\n===== Stage1 Skeleton Evaluation Summary =====")
    for k, v in summary.items():
        print(f"{k}: {v}")

    df.to_csv(save_detail_csv, index=False, encoding="utf-8-sig")
    with open(save_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved detail csv to: {save_detail_csv}")
    print(f"Saved summary json to: {save_summary_json}")


if __name__ == "__main__":
    main()