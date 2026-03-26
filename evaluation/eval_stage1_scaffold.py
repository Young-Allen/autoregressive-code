import json
import re
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

from collections import Counter
import math
import re
import pandas as pd
from bs4 import BeautifulSoup, Tag
from zss import Node, simple_distance

# CodeBLEU
try:
    from codebleu import calc_codebleu
except ImportError:
    calc_codebleu = None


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


def normalize_whitespace(text: str) -> str:
    if text is None:
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_scaffold_html(text: str) -> str:
    if not text:
        return ""

    # 1. Scaffold HTML: <html>...</html>
    pattern1 = r"Scaffold HTML:\s*(<html[\s\S]*?</html>)"
    m1 = re.search(pattern1, text, re.IGNORECASE)
    if m1:
        return m1.group(1).strip()

    # 2. ```html code block
    pattern2 = r"```html\s*(<html[\s\S]*?</html>)\s*```"
    m2 = re.search(pattern2, text, re.IGNORECASE)
    if m2:
        return m2.group(1).strip()

    # 3. fallback: first <html>...</html>
    pattern3 = r"(<html[\s\S]*?</html>)"
    m3 = re.search(pattern3, text, re.IGNORECASE)
    if m3:
        return m3.group(1).strip()

    return ""


def extract_scaffold_nodes_text(text: str) -> str:
    """
    可选：提取 Scaffold nodes 部分，当前脚本不强依赖。
    """
    if not text:
        return ""
    pattern = r"Scaffold nodes:\s*(\[[\s\S]*?\])\s*Scaffold HTML:"
    m = re.search(pattern, text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return ""


# =========================
# 2. DOM Tree Similarity
# =========================
def get_label(tag: Tag) -> str:
    """
    DOM 节点标签：
    tag_name + sorted(class tokens)
    """
    tag_name = tag.name if tag.name else "unknown"
    cls = tag.get("class", [])
    if isinstance(cls, str):
        cls = cls.split()
    cls = sorted(cls) if cls else []
    cls_str = ".".join(cls)
    return f"{tag_name}|{cls_str}"


def bs_tag_to_zss_node(tag: Tag) -> Node:
    node = Node(get_label(tag))
    for child in tag.children:
        if isinstance(child, Tag):
            node.addkid(bs_tag_to_zss_node(child))
    return node


def count_zss_nodes(node: Node) -> int:
    total = 1
    for child in node.children:
        total += count_zss_nodes(child)
    return total


def parse_html_root(html: str) -> Optional[Tag]:
    """
    解析 scaffold html，并尽量取 html 节点作为根。
    """
    if not html:
        return None
    try:
        soup = BeautifulSoup(html, "lxml")
        root = soup.find("html")
        if root is not None:
            return root
        # 兜底：如果没有 html 根，就取 body，再不行取第一个 tag
        root = soup.find("body")
        if root is not None:
            return root
        for child in soup.contents:
            if isinstance(child, Tag):
                return child
    except Exception:
        return None
    return None


def dom_tree_similarity(gt_html: str, pred_html: str) -> float:
    """
    DOM Tree Similarity = 1 - normalized_tree_edit_distance
    距离基于 zss tree edit distance。
    """
    gt_root = parse_html_root(gt_html)
    pred_root = parse_html_root(pred_html)

    if gt_root is None and pred_root is None:
        return 1.0
    if gt_root is None or pred_root is None:
        return 0.0

    gt_tree = bs_tag_to_zss_node(gt_root)
    pred_tree = bs_tag_to_zss_node(pred_root)

    def label_dist(a: str, b: str) -> int:
        return 0 if a == b else 1

    dist = simple_distance(
        gt_tree,
        pred_tree,
        label_dist=label_dist
    )

    gt_n = count_zss_nodes(gt_tree)
    pred_n = count_zss_nodes(pred_tree)
    denom = max(gt_n, pred_n, 1)

    sim = 1.0 - dist / denom
    return max(0.0, sim)


# =========================
# 3. CodeBLEU
# =========================
def tokenize_html(html: str):
    """
    将 HTML 拆成 token：
    标签 + 属性 + 文本
    """
    html = html or ""
    
    # 拆 tag
    tokens = re.findall(r"</?[^>]+>|[^<>\s]+", html)
    
    return tokens


def get_ngrams(tokens, n):
    return Counter(
        tuple(tokens[i:i+n])
        for i in range(len(tokens)-n+1)
    )


def bleu_score(reference_tokens, prediction_tokens, max_n=4):
    """
    简化 BLEU
    """
    weights = [1/max_n] * max_n
    
    precisions = []
    
    for n in range(1, max_n+1):
        ref_ngrams = get_ngrams(reference_tokens, n)
        pred_ngrams = get_ngrams(prediction_tokens, n)
        
        overlap = sum(
            min(count, pred_ngrams[gram])
            for gram, count in ref_ngrams.items()
        )
        
        total = sum(pred_ngrams.values())
        
        if total == 0:
            precisions.append(0)
        else:
            precisions.append(overlap / total)
    
    if min(precisions) == 0:
        geo_mean = 0
    else:
        geo_mean = math.exp(
            sum(w * math.log(p) for w, p in zip(weights, precisions))
        )
    
    # brevity penalty
    ref_len = len(reference_tokens)
    pred_len = len(prediction_tokens)
    
    if pred_len == 0:
        return 0
    
    bp = 1 if pred_len > ref_len else math.exp(1 - ref_len / pred_len)
    
    return bp * geo_mean


def weighted_bleu(reference_tokens, prediction_tokens):
    """
    HTML token 加权 BLEU
    tag 权重大于文本
    """
    
    def token_weight(token):
        
        if token.startswith("<"):
            return 2.0
        
        if "class=" in token:
            return 1.5
        
        return 1.0
    
    score = 0
    
    for n in range(1, 5):
        
        ref_ngrams = get_ngrams(reference_tokens, n)
        pred_ngrams = get_ngrams(prediction_tokens, n)
        
        overlap = 0
        total = 0
        
        for gram, count in pred_ngrams.items():
            
            weight = sum(token_weight(t) for t in gram) / n
            
            overlap += min(count, ref_ngrams.get(gram, 0)) * weight
            total += count * weight
        
        if total > 0:
            score += overlap / total
    
    return score / 4


def compute_codebleu_html(gt_html, pred_html):
    
    ref_tokens = tokenize_html(gt_html)
    pred_tokens = tokenize_html(pred_html)
    
    bleu = bleu_score(ref_tokens, pred_tokens)
    
    w_bleu = weighted_bleu(ref_tokens, pred_tokens)
    
    codebleu = 0.5 * bleu + 0.5 * w_bleu
    
    return codebleu


# =========================
# 4. 单条样本评估
# =========================
def evaluate_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    gt_text = rec.get("output", "")
    pred_text = rec.get("pred", "")

    gt_html = extract_scaffold_html(gt_text)
    pred_html = extract_scaffold_html(pred_text)

    dom_sim = dom_tree_similarity(gt_html, pred_html)

    try:
        codebleu_score = compute_codebleu_html(gt_html, pred_html)
    except Exception as e:
        codebleu_score = None
        print(f"[Warning] id={rec.get('id')} CodeBLEU failed: {e}")

    return {
        "id": rec.get("id"),
        "input": rec.get("input", ""),
        "gt_html": gt_html,
        "pred_html": pred_html,
        "dom_tree_similarity": dom_sim,
        "codebleu": codebleu_score,
    }


# =========================
# 5. 整体评估
# =========================
def main(
    input_path: str = "../sft_data/v2/stage1_scaffold_pred_base.jsonl",
    save_detail_csv: str = "./stage1_eval_detail_base.csv",
    save_summary_json: str = "./stage1_eval_summary_base.json",
):
    records = load_jsonl(input_path)
    print(f"Loaded {len(records)} records from {input_path}")

    rows = []
    for rec in records:
        rows.append(evaluate_record(rec))

    df = pd.DataFrame(rows)

    # 统计均值
    summary = {
        "num_samples": int(len(df)),
        "dom_tree_similarity_mean": float(df["dom_tree_similarity"].mean()),
        "codebleu_mean": float(df["codebleu"].dropna().mean()) if df["codebleu"].notna().any() else None,
        "codebleu_valid_count": int(df["codebleu"].notna().sum()),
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